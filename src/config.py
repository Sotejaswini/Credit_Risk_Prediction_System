from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "credit_risk_dataset.csv"

MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "credit_risk_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

PLOTS_DIR = ROOT_DIR / "reports" / "figures"

TARGET = "loan_status"

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_cred_hist_length"
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "person_default_on_file"
]

ENGINEERED_FEATURES = [
    "loan_to_income",
    "income_per_month",
    "loan_to_monthly_income"
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + ENGINEERED_FEATURES
)
