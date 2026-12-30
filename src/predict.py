"""Load the trained artifacts and score applicants (with SHAP explanations)."""
import json

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from .config import (CALIBRATOR_PATH, FEATURE_LABELS, FEATURES, METADATA_PATH,
                     MODEL_PATH)
from .data import build_features


class Scorer:
    def __init__(self):
        if not (MODEL_PATH.exists() and CALIBRATOR_PATH.exists() and METADATA_PATH.exists()):
            raise FileNotFoundError("Model files not found. Run:  python -m src.train")
        self.model = xgb.XGBClassifier()
        self.model.load_model(MODEL_PATH)
        self.calibrator = joblib.load(CALIBRATOR_PATH)
        self.metadata = json.loads(METADATA_PATH.read_text())
        self.threshold = self.metadata["threshold"]
        self.explainer = shap.TreeExplainer(self.model)

    def risk_band(self, p: float) -> str:
        if p >= self.threshold:
            return "high"
        if p >= self.threshold / 2:
            return "medium"
        return "low"

    def score(self, applicants: list[dict], top_k: int = 3) -> list[dict]:
        X = build_features(pd.DataFrame(applicants))
        margin = self.model.predict(X, output_margin=True)
        proba = self.calibrator.predict_proba(margin.reshape(-1, 1))[:, 1]
        shap_vals = self.explainer.shap_values(X)

        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(shap_vals[i]))[:top_k]
            factors = []
            for j in order:
                value = X.iloc[i, j]
                factors.append({
                    "feature": FEATURE_LABELS[FEATURES[j]],
                    "value": None if pd.isna(value) else round(float(value), 3),
                    "contribution": round(float(shap_vals[i][j]), 3),
                    "effect": "increases risk" if shap_vals[i][j] > 0 else "reduces risk",
                })
            p = float(proba[i])
            out.append({
                "default_probability": round(p, 4),
                "risk_band": self.risk_band(p),
                "flagged_high_risk": p >= self.threshold,
                "threshold": self.threshold,
                "top_factors": factors,
            })
        return out
