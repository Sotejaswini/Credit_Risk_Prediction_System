# Credit Risk Prediction System

End-to-end educational credit-risk project: data validation, exploratory analysis, feature engineering, Logistic Regression / Random Forest / XGBoost comparison, evaluation, FastAPI inference API, and Streamlit UI.

## Dataset

Download `credit_risk_dataset.csv` from Kaggle:
https://www.kaggle.com/datasets/laotse/credit-risk-dataset

Place it at `data/raw/credit_risk_dataset.csv`. Expected columns:
`person_age, person_income, person_home_ownership, person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status, person_default_on_file, cb_person_cred_hist_length`

`loan_status` is the target (1 = default, 0 = non-default). The dataset is for learning, not actual lending decisions.

## Setup (Ubuntu / WSL)

```bash
cd ~/ai-projects/Credit-Risk-Prediction-System
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy/download the CSV to `data/raw/credit_risk_dataset.csv`.

## Run

```bash
# 1. Inspect data and create EDA plots
python -m src.eda

# 2. Train, compare models, save best model + metrics
python -m src.train

# 3. Start API in terminal 1
uvicorn api.main:app --reload
# API docs: http://127.0.0.1:8000/docs

# 4. Start UI in terminal 2 (activate venv and cd to project first)
streamlit run frontend/app.py
```

Train before starting API/UI. The model artifact is created at `models/credit_risk_model.joblib`.

## Tests

```bash
pytest -q
```

## Example API request

POST `http://127.0.0.1:8000/predict`

```json
{
  "person_age": 28,
  "person_income": 65000,
  "person_home_ownership": "RENT",
  "person_emp_length": 4,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "person_default_on_file": "N",
  "cb_person_cred_hist_length": 5
}
```

## Important notes

- The training script uses a stratified train/test split and a preprocessing pipeline fitted only on training data.
- The default classification threshold is 0.50. This is a demonstration threshold, not a validated bank policy. Tune it using validation data and business costs before making claims.
- Metrics are calculated on the held-out test set. No performance numbers are promised in advance.
- Do not use this project for real credit decisions. It is a portfolio/learning demonstration and does not include regulatory validation, fairness review, model monitoring, or production security.
