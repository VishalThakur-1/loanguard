# LoanGuard: Loan Default Risk Scoring API

Predicts the probability that a borrower will become seriously delinquent (90+ days past due) within
two years, **explains each prediction with SHAP**, and serves it through a **FastAPI** endpoint with a
small web form and a **Docker** image.

> **Data:** trained on the public "Give Me Some Credit" dataset (150,000 borrowers, 6.7% defaults); download
> `cs-training.csv` into `data/` (see `data/README.md`). If it is missing, the project falls back to synthetic demo data and the web
> page shows a banner saying so.

## Results (held-out test set, 30,000 borrowers)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|-------|---------|--------|-----------|--------|----|
| Logistic Regression baseline | 0.859 | 0.381 | 0.371 | 0.521 | 0.433 |
| XGBoost (calibrated) | **0.869** | **0.405** | 0.387 | 0.521 | 0.444 |

Thresholds were tuned on a separate validation set. Calibration cut the Brier score from 0.142 to 0.049.
Strongest SHAP drivers: credit-line utilization, total late payments, age.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # trains, evaluates, writes models/ and reports/
uvicorn app.main:app --reload        # open http://127.0.0.1:8000  (API docs at /docs)
pytest -q                            # 7 tests
```

## Project layout

```
src/config.py     paths, column names, feature list (single source of truth)
src/data.py       load data (real CSV or synthetic), clean + engineer features
src/train.py      baseline vs XGBoost, calibration, threshold, metrics, SHAP plots, save artifacts
src/predict.py    Scorer: loads artifacts, returns probability + top risk factors
app/main.py       FastAPI app (/health, /predict, web form at /)
app/static/       index.html form for live demos
models/           xgb_model.json, calibrator.joblib, metadata.json (written by train.py)
reports/          roc_curve.png, pr_curve.png, shap_summary.png
tests/            data-cleaning and API tests
Dockerfile        container image for the API
```

## How it works

1. **Clean + features** (`build_features`): 96/98 placeholder codes become missing, impossible ages and
   extreme ratios are capped, and two features are added: `income_missing` and `total_late`.
2. **Split**: 60% train / 20% validation / 20% test, all stratified so each keeps the same ~7% default rate.
3. **Models**: Logistic Regression baseline vs XGBoost with `scale_pos_weight` for the class imbalance and
   early stopping on the validation set.
4. **Calibration**: class weighting distorts probabilities, so a Platt-scaling step on the validation set
   turns scores back into real probabilities.
5. **Threshold**: chosen on the validation set to maximise F1, then reported on the untouched test set.
6. **Explain**: SHAP `TreeExplainer` gives per-applicant top-3 reasons plus a global summary plot.
7. **Serve**: model loads once at startup; inputs are validated by Pydantic; responses include probability,
   risk band and reasons.

## API example

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "utilization": 0.85, "age": 34, "late_30_59": 1, "debt_ratio": 0.6,
  "monthly_income": 3200, "open_credit_lines": 6, "late_90": 1,
  "real_estate_loans": 0, "late_60_89": 0, "dependents": 2 }'
```

Returns `default_probability`, `risk_band` (low / medium / high), `flagged_high_risk`, `threshold`
and `top_factors` (feature, value, SHAP contribution, direction).

## Docker

```bash
docker build -t loanguard .
docker run -p 8000:8000 loanguard      # then open http://localhost:8000
```

(Train first so `models/` exists; the image copies it in.)

## Limitations

- Public Kaggle data is a decade old and not a real lender's portfolio; no fairness/bias audit was done.
- A real credit decision would need regulatory review, monitoring for drift and human oversight.
- Threshold choice is a business trade-off (cost of a missed default vs. a wrongly rejected good borrower).

## Author

Vishal Thakur, B.Tech CSE, Delhi Technical Campus, Greater Noida


**Interactive dashboard:** live risk gauge, explanation of each score, what-if graph, model comparison and CSV export of history.

## Dashboard

![LoanGuard dashboard](Img/dashboard.png)