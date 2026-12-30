"""Central place for paths, column names and constants.

Keeping these in one file means train.py, predict.py and the API
can never disagree about feature names or order.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "cs-training.csv"      # Kaggle "Give Me Some Credit" training file
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_PATH = MODEL_DIR / "xgb_model.json"
CALIBRATOR_PATH = MODEL_DIR / "calibrator.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

RANDOM_STATE = 42
TARGET = "default"

# Kaggle column name -> our readable snake_case name
RENAME_MAP = {
    "SeriousDlqin2yrs": "default",
    "RevolvingUtilizationOfUnsecuredLines": "utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

RAW_FEATURES = [
    "utilization", "age", "late_30_59", "debt_ratio", "monthly_income",
    "open_credit_lines", "late_90", "real_estate_loans", "late_60_89", "dependents",
]
LATE_COLS = ["late_30_59", "late_60_89", "late_90"]

# Engineered columns are added by build_features()
FEATURES = RAW_FEATURES + ["income_missing", "total_late"]

# Human-friendly names used in API explanations
FEATURE_LABELS = {
    "utilization": "Credit-line utilization",
    "age": "Age",
    "late_30_59": "Times 30-59 days late",
    "debt_ratio": "Debt ratio",
    "monthly_income": "Monthly income",
    "open_credit_lines": "Open credit lines/loans",
    "late_90": "Times 90+ days late",
    "real_estate_loans": "Real-estate loans",
    "late_60_89": "Times 60-89 days late",
    "dependents": "Dependents",
    "income_missing": "Income not reported",
    "total_late": "Total late payments",
}
