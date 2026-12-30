"""Train LoanGuard: baseline (logistic regression) vs XGBoost, then calibrate,
pick a decision threshold, evaluate on a held-out test set and save artifacts.

Run:  python -m src.train
"""
import json
import platform
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (CALIBRATOR_PATH, FEATURES, METADATA_PATH, MODEL_DIR,
                     MODEL_PATH, RANDOM_STATE, REPORT_DIR, TARGET)
from .data import build_features, load_data


def metrics_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def ranking_metrics(y_true, proba):
    return {
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
    }


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    # ---------------------------------------------------------------- data
    raw, source = load_data()
    print(f"Data source: {source} | rows: {len(raw):,} | default rate: {raw[TARGET].mean():.2%}")
    X, y = build_features(raw), raw[TARGET].values

    # 60% train / 20% validation / 20% test, all stratified (keep the same default rate)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE)

    # ------------------------------------------------------------ baseline
    baseline = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000))
    baseline.fit(X_train, y_train)
    base_val = baseline.predict_proba(X_val)[:, 1]
    base_test = baseline.predict_proba(X_test)[:, 1]
    base_threshold = best_f1_threshold(y_val, base_val)     # same fair treatment as XGBoost

    # ------------------------------------------------------------- XGBoost
    # scale_pos_weight = (#negatives / #positives) makes mistakes on the rare
    # "default" class cost more -> the main fix for class imbalance.
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=spw, eval_metric="auc", early_stopping_rounds=50,
        random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"XGBoost stopped at {model.best_iteration + 1} trees (scale_pos_weight={spw:.1f})")

    # -------------------------------------------------- probability calibration
    # scale_pos_weight inflates predicted probabilities, so we fit a 1-D logistic
    # regression (Platt scaling) on the validation margins to turn scores back
    # into honest probabilities.
    val_margin = model.predict(X_val, output_margin=True).reshape(-1, 1)
    calibrator = LogisticRegression().fit(val_margin, y_val)

    def calibrated(Xd):
        m = model.predict(Xd, output_margin=True).reshape(-1, 1)
        return calibrator.predict_proba(m)[:, 1]

    val_proba, test_proba = calibrated(X_val), calibrated(X_test)
    raw_test_proba = model.predict_proba(X_test)[:, 1]

    # Decision threshold chosen on VALIDATION data (never on test) to maximise F1
    threshold = best_f1_threshold(y_val, val_proba)

    results = {
        "logistic_regression_baseline": {**ranking_metrics(y_test, base_test),
                                         **metrics_at(y_test, base_test, base_threshold)},
        "xgboost_uncalibrated": ranking_metrics(y_test, raw_test_proba),
        "xgboost_calibrated": {**ranking_metrics(y_test, test_proba),
                               **metrics_at(y_test, test_proba, threshold)},
    }
    print(json.dumps(results, indent=2))

    # --------------------------------------------------------------- plots
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    bfpr, btpr, _ = roc_curve(y_test, base_test)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"XGBoost (AUC {results['xgboost_calibrated']['roc_auc']})")
    plt.plot(bfpr, btpr, label=f"LogReg (AUC {results['logistic_regression_baseline']['roc_auc']})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve (test set)"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curve.png", dpi=130); plt.close()

    p, r, _ = precision_recall_curve(y_test, test_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(r, p)
    plt.axhline(y_test.mean(), color="k", ls="--", lw=0.8, label="random baseline")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall curve (test set)"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORT_DIR / "pr_curve.png", dpi=130); plt.close()

    # ---------------------------------------------------------------- SHAP
    explainer = shap.TreeExplainer(model)
    sample = X_test.sample(min(2000, len(X_test)), random_state=RANDOM_STATE)
    shap_values = explainer.shap_values(sample)
    shap.summary_plot(shap_values, sample, show=False)
    plt.tight_layout(); plt.savefig(REPORT_DIR / "shap_summary.png", dpi=130); plt.close()
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = sorted(zip(FEATURES, mean_abs.round(4).tolist()), key=lambda t: -t[1])

    # ------------------------------------------------------------- persist
    model.save_model(MODEL_PATH)
    joblib.dump(calibrator, CALIBRATOR_PATH)
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "n_rows": int(len(raw)),
        "default_rate": round(float(y.mean()), 4),
        "features": FEATURES,
        "threshold": round(threshold, 4),
        "best_iteration": int(model.best_iteration + 1),
        "scale_pos_weight": round(spw, 2),
        "metrics": results,
        "shap_mean_abs_importance": importance,
        "versions": {"python": platform.python_version(), "xgboost": xgb.__version__},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved model, calibrator, metadata -> {MODEL_DIR}\nSaved plots -> {REPORT_DIR}")


if __name__ == "__main__":
    main()
