# Data

This project trains on `cs-training.csv`, the public "Give Me Some Credit" training file. It is not stored in
the repository. If the file is missing, a **synthetic demo dataset** (`src/data.py`) is used instead. To get it:

1. Download **"Give Me Some Credit"** from Kaggle:
   https://www.kaggle.com/c/GiveMeSomeCredit/data  (free Kaggle account needed)
2. Put `cs-training.csv` in this folder (`data/cs-training.csv`).
3. Run `python -m src.train` again. It detects the file automatically and prints
   `Data source: give-me-some-credit (Kaggle)`.

Columns in the file: `SeriousDlqin2yrs` (target), `RevolvingUtilizationOfUnsecuredLines`, `age`,
`NumberOfTime30-59DaysPastDueNotWorse`, `DebtRatio`, `MonthlyIncome`, `NumberOfOpenCreditLinesAndLoans`,
`NumberOfTimes90DaysLate`, `NumberRealEstateLoansOrLines`, `NumberOfTime60-89DaysPastDueNotWorse`,
`NumberOfDependents`. About 150,000 rows, ~6.7% defaults.
