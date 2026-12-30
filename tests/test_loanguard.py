import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.config import FEATURES
from src.data import build_features, generate_synthetic

GOOD = {"utilization": 0.85, "age": 34, "late_30_59": 1, "debt_ratio": 0.6,
        "monthly_income": 3200, "open_credit_lines": 6, "late_90": 1,
        "real_estate_loans": 0, "late_60_89": 0, "dependents": 2}


def test_synthetic_data_shape_and_imbalance():
    df = generate_synthetic(n=5000)
    assert 0.04 < df["default"].mean() < 0.10          # imbalanced, like the real data
    assert df["monthly_income"].isna().mean() > 0.1


def test_build_features_cleans_bad_values():
    raw = pd.DataFrame([{**GOOD, "late_90": 98, "late_30_59": 96, "age": 0,
                         "utilization": 5000, "monthly_income": None}])
    X = build_features(raw)
    assert list(X.columns) == FEATURES
    assert np.isnan(X.loc[0, "late_90"]) and np.isnan(X.loc[0, "late_30_59"])  # 96/98 codes removed
    assert np.isnan(X.loc[0, "age"])                                          # age 0 treated as missing
    assert X.loc[0, "utilization"] == 2                                       # capped
    assert X.loc[0, "income_missing"] == 1


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_probability_and_reasons(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"}
    assert len(body["top_factors"]) == 3


def test_risky_applicant_scores_higher_than_safe_one(client):
    safe = {**GOOD, "utilization": 0.05, "late_30_59": 0, "late_90": 0, "late_60_89": 0, "age": 60}
    risky = {**GOOD, "utilization": 1.2, "late_30_59": 4, "late_90": 3, "late_60_89": 2, "age": 24}
    p_safe = client.post("/predict", json=safe).json()["default_probability"]
    p_risky = client.post("/predict", json=risky).json()["default_probability"]
    assert p_risky > p_safe


def test_missing_income_is_allowed(client):
    r = client.post("/predict", json={**GOOD, "monthly_income": None, "dependents": None})
    assert r.status_code == 200


def test_invalid_input_rejected(client):
    assert client.post("/predict", json={**GOOD, "age": 12}).status_code == 422
    bad = dict(GOOD); bad.pop("debt_ratio")
    assert client.post("/predict", json=bad).status_code == 422
