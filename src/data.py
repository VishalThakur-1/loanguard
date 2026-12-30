"""Data loading, synthetic data generation and feature building.

build_features() is used by BOTH training and the API, which prevents
train/serve skew (the model always sees identically-prepared inputs).
"""
import numpy as np
import pandas as pd

from .config import (FEATURES, LATE_COLS, RAW_CSV, RAW_FEATURES, RENAME_MAP,
                     RANDOM_STATE, TARGET)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_data():
    """Return (dataframe, source_name).

    Uses the real Kaggle file if it is in data/, otherwise falls back to a
    synthetic dataset with the same schema so the project always runs.
    """
    if RAW_CSV.exists():
        df = pd.read_csv(RAW_CSV)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        df = df.rename(columns=RENAME_MAP)
        return df[RAW_FEATURES + [TARGET]], "give-me-some-credit (Kaggle)"
    return generate_synthetic(), "synthetic (demo data)"


def generate_synthetic(n=30000, default_rate=0.067, seed=RANDOM_STATE):
    """Create fake applicants with the same columns/quirks as the Kaggle data.

    A hidden 'risk' variable drives both the features and the default flag, so
    the model has real signal to learn. The intercept is tuned so ~6.7% default
    (the same class imbalance as the real dataset).
    """
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)

    age = np.clip(rng.normal(52, 14, n) - 2 * risk, 21, 95).round()
    utilization = np.clip(rng.beta(1.2, 4, n) + 0.18 * risk, 0, 3)
    late_30_59 = rng.poisson(0.25 * np.exp(0.8 * risk))
    late_60_89 = rng.poisson(0.12 * np.exp(0.8 * risk))
    late_90 = rng.poisson(0.10 * np.exp(0.9 * risk))
    income = np.exp(rng.normal(8.7, 0.6, n) - 0.08 * risk)
    debt_ratio = np.clip(rng.lognormal(-1.0, 0.9, n) + 0.05 * risk, 0, 50)
    open_lines = np.clip(rng.poisson(8, n), 0, 40)
    real_estate = np.clip(rng.poisson(1, n), 0, 10)
    dependents = np.clip(rng.poisson(0.8, n), 0, 8).astype(float)

    logit = (0.9 * risk + 1.0 * (late_90 > 0) + 0.5 * (late_60_89 > 0)
             + 0.6 * utilization - 0.015 * (age - 50))
    lo, hi = -15.0, 5.0
    for _ in range(60):                        # bisection on the intercept
        mid = (lo + hi) / 2
        rate = (1 / (1 + np.exp(-(logit + mid)))).mean()
        lo, hi = (mid, hi) if rate < default_rate else (lo, mid)
    p = 1 / (1 + np.exp(-(logit + mid)))
    default = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "utilization": utilization, "age": age, "late_30_59": late_30_59,
        "debt_ratio": debt_ratio, "monthly_income": income.round(),
        "open_credit_lines": open_lines, "late_90": late_90,
        "real_estate_loans": real_estate, "late_60_89": late_60_89,
        "dependents": dependents, TARGET: default,
    })
    # Real data has ~20% missing income and ~2.6% missing dependents
    df.loc[rng.random(n) < 0.20, "monthly_income"] = np.nan
    df.loc[rng.random(n) < 0.026, "dependents"] = np.nan
    return df


# --------------------------------------------------------------------------
# Cleaning + feature engineering
# --------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw applicant columns and add engineered features."""
    d = df[RAW_FEATURES].copy().astype(float)

    # 96 / 98 in the late-payment columns are placeholder codes, not real counts
    for c in LATE_COLS:
        d[c] = d[c].where(~d[c].isin([96, 98]), np.nan)
    d[LATE_COLS] = d[LATE_COLS].clip(upper=20)

    d["age"] = d["age"].where(d["age"] >= 18, np.nan).clip(upper=100)   # age 0 = bad record
    d["utilization"] = d["utilization"].clip(0, 2)        # >2 is a data error / extreme outlier
    d["debt_ratio"] = d["debt_ratio"].clip(0, 10)
    d["monthly_income"] = d["monthly_income"].clip(0, 50000)

    d["income_missing"] = d["monthly_income"].isna().astype(float)
    d["total_late"] = d[LATE_COLS].fillna(0).sum(axis=1)
    return d[FEATURES]
