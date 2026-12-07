# 💳 Credit Risk Prediction System

An end-to-end machine learning project that predicts the probability that a loan applicant will **default**, explains *why* the model made each decision, and serves predictions through a **REST API** and an interactive **web dashboard**.

> **Stack:** Python · pandas · scikit-learn · XGBoost · SHAP · FastAPI · Streamlit · pytest

---

## 📑 Table of Contents

1. [Why this project](#-why-this-project)
2. [Results at a glance](#-results-at-a-glance)
3. [System architecture](#-system-architecture)
4. [Project structure](#-project-structure)
5. [Dataset](#-dataset)
6. [How it works (deep dive)](#-how-it-works-deep-dive)
7. [Evaluation metrics explained](#-evaluation-metrics-explained)
8. [Model explainability with SHAP](#-model-explainability-with-shap)
9. [Getting started (commands I ran)](#-getting-started-commands-i-ran)
10. [Using the API](#-using-the-api)
11. [Using the Streamlit app](#-using-the-streamlit-app)
12. [Testing](#-testing)
13. [Troubleshooting (real issues I hit)](#-troubleshooting-real-issues-i-hit)
14. [Limitations and future work](#-limitations-and-future-work)

---

## 🎯 Why this project

Lenders must decide whether to approve a loan without knowing the future. A good credit-risk system must do three things:

1. **Rank risk well**: separate likely defaulters from safe borrowers (measured by ROC-AUC, Gini, KS).
2. **Be explainable**: regulators and credit officers need to know *which factors* drove a decision (SHAP).
3. **Be usable**: expose the model as a service (FastAPI) and a UI (Streamlit) instead of leaving it in a notebook.

This repo covers the full lifecycle: **data → EDA → feature engineering → model selection → evaluation → explainability → API → UI → tests**.

---

## 📊 Results at a glance

Three models were trained and compared on a **validation set**; the best one (by ROC-AUC) was refitted on train + validation and scored once on a held-out **test set**.

### Validation comparison

| Model | ROC-AUC | Gini | KS | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8804 | 0.7607 | 0.6257 | 0.8141 | 0.5520 | 0.7969 | 0.6522 |
| Random Forest | 0.9342 | 0.8683 | 0.7361 | 0.9300 | 0.9250 | 0.7398 | 0.8221 |
| **XGBoost (selected)** | **0.9447** | **0.8894** | **0.7422** | 0.9073 | 0.7827 | 0.7976 | 0.7901 |

### Final test performance (XGBoost, threshold = 0.5)

| Metric | Value |
|---|---|
| ROC-AUC | **0.9421** |
| Gini | **0.8842** |
| KS | **0.7384** |
| Accuracy | 0.9130 |
| Precision (defaulters) | 0.8121 |
| Recall (defaulters) | 0.7835 |
| F1 (defaulters) | 0.7976 |

**Confusion matrix (test set, 6,484 loans):**

|  | Predicted: Non-default | Predicted: Default |
|---|---|---|
| **Actual: Non-default** | 4,809 (TN) | 257 (FP) |
| **Actual: Default** | 307 (FN) | 1,111 (TP) |

**How to read this:** the model correctly catches about **78%** of real defaulters (recall) and, when it flags someone as a defaulter, it is right about **81%** of the time (precision). Validation and test scores are very close (0.9447 vs 0.9421 AUC), which suggests the model is **not badly overfitted**.

---

## 🏗 System architecture

```mermaid
flowchart LR
    A[credit_risk_dataset.csv] --> B[data.py<br/>load + validate + clean]
    B --> C[feature_engineering.py<br/>ratio features]
    C --> D[preprocessing.py<br/>impute + scale + encode]
    D --> E[train.py<br/>LogReg / RF / XGBoost]
    E --> F[(models/credit_risk_model.joblib<br/>models/metrics.json)]
    F --> G[explain.py<br/>SHAP]
    F --> H[api/main.py<br/>FastAPI]
    H --> I[frontend/app.py<br/>Streamlit UI]
    B --> J[eda.py<br/>plots]
    G --> K[reports/figures/*.png]
    J --> K
```

Training is **offline** (`src/train.py` saves a model artifact). Serving is **online** (`api/main.py` loads that artifact and answers requests; Streamlit calls the API).

---

## 📁 Project structure

```
Credit-Risk-Prediction-System/
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI app (prediction endpoint, Swagger docs at /docs)
├── frontend/
│   └── app.py                  # Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── config.py               # paths, feature lists, target name, constants
│   ├── data.py                 # load_data(): read CSV, validate columns, clean, add features
│   ├── feature_engineering.py  # add_features(): engineered ratio features
│   ├── preprocessing.py        # sklearn ColumnTransformer (impute / scale / one-hot)
│   ├── eda.py                  # exploratory plots
│   ├── train.py                # train, compare, select, refit, evaluate, save
│   └── explain.py              # SHAP summary + feature importance plots
├── tests/
│   ├── test_api.py
│   └── test_feature_engineering.py
├── data/
│   ├── raw/                    # put credit_risk_dataset.csv here
│   └── processed/
├── models/                     # credit_risk_model.joblib, metrics.json (generated)
├── reports/figures/            # EDA + SHAP plots (generated)
├── docs/PROJECT_NOTES.md
├── requirements.txt
└── README.md
```

---

## 🗂 Dataset

File: `data/raw/credit_risk_dataset.csv` (the public *Credit Risk Dataset*: https://www.kaggle.com/datasets/laotse/credit-risk-dataset, one row per loan application).

| Column | Type | Meaning |
|---|---|---|
| `person_age` | numeric | Applicant age |
| `person_income` | numeric | Annual income |
| `person_emp_length` | numeric | Years employed (**887 missing**) |
| `loan_amnt` | numeric | Loan amount requested |
| `loan_int_rate` | numeric | Interest rate (**3,095 missing**) |
| `cb_person_cred_hist_length` | numeric | Length of credit history (years) |
| `person_home_ownership` | categorical | RENT / OWN / MORTGAGE / OTHER |
| `loan_intent` | categorical | Purpose (education, medical, venture, ...) |
| `loan_grade` | categorical | Lender-assigned grade (A to G) |
| `person_default_on_file` | categorical | Prior default on record (Y/N) |
| **`loan_status`** | **target** | **1 = default, 0 = repaid** |

After loading and cleaning: **32,416 rows × 14 columns** (11 original + 3 engineered).

**Class balance:** 78.1% non-default vs **21.9% default**. This is moderately imbalanced, which is why accuracy alone is a misleading metric here. A model that always predicts "no default" would already score about 78% accuracy.

**Split:** 19,449 train / 6,483 validation / 6,484 test (about 60 / 20 / 20, stratified).

---

## 🔬 How it works (deep dive)

### 1. Data loading and validation: `src/data.py`
`load_data()` reads the CSV from `DATA_PATH`, **checks that every required column exists** (it raises `ValueError: Dataset is missing required columns: [...]` otherwise), applies cleaning, and calls `add_features()`.

### 2. Feature engineering: `src/feature_engineering.py`
Raw income and loan amount say little on their own. **Ratios capture affordability**:

| Feature | Idea |
|---|---|
| `loan_to_income` | Loan amount relative to annual income, i.e. how big the loan is for this person |
| `income_per_month` | Annual income divided by 12 |
| `loan_to_monthly_income` | Loan amount relative to monthly income, i.e. a stricter burden measure |

### 3. Preprocessing: `src/preprocessing.py`
A scikit-learn `ColumnTransformer` inside a `Pipeline`, so **exactly the same transformations are applied at training and inference time**:

- **Numeric features:** missing-value imputation (`person_emp_length`, `loan_int_rate` have gaps), plus scaling where needed
- **Categorical features:** one-hot encoding

Keeping preprocessing *inside* the saved pipeline prevents **training/serving skew**, one of the most common production ML bugs.

### 4. Model training and selection: `src/train.py`
1. Load data, split into train / validation / test.
2. Train **Logistic Regression** (interpretable baseline), **Random Forest**, and **XGBoost**.
3. Score each on the validation set (ROC-AUC, Gini, KS, ...).
4. **Select the best model by validation ROC-AUC** (XGBoost).
5. **Refit** the winner on train + validation (more data → better final model).
6. Evaluate **once** on the untouched test set → unbiased estimate.
7. Save `models/credit_risk_model.joblib` and `models/metrics.json`.

> **Why the test set is touched only once:** if you tune against the test set, the reported score becomes optimistic. Model selection happens on validation only.

### 5. Explainability: `src/explain.py`
Loads the saved model, transforms the test data, computes **SHAP values**, and saves two plots (see [below](#-model-explainability-with-shap)).

### 6. Serving: `api/main.py` and `frontend/app.py`
The API loads the joblib artifact once at startup and exposes a prediction route. The Streamlit app collects applicant details and displays the result.

---

## 📐 Evaluation metrics explained

| Metric | Plain-English meaning | Why it matters in credit risk |
|---|---|---|
| **ROC-AUC** | Probability that a random defaulter is ranked riskier than a random non-defaulter (0.5 = coin flip, 1.0 = perfect) | Threshold-independent ranking quality |
| **Gini** | `2 × AUC − 1`, rescaled so 0 = random and 1 = perfect | Standard KPI in banking scorecards |
| **KS statistic** | Max gap between cumulative distributions of defaulters and non-defaulters | Shows the best single score cutoff for separation; widely used by risk teams |
| **Precision** | Of those flagged as defaults, how many truly default | Controls wrongly rejected good customers |
| **Recall** | Of all real defaulters, how many were caught | Controls missed defaults (financial loss) |
| **F1** | Harmonic mean of precision and recall | Single balanced number |

**Threshold trade-off:** results above use a probability threshold of **0.5**. A bank that fears losses more than lost business should **lower** the threshold (higher recall, lower precision); a lender focused on growth does the opposite. The threshold is a **business decision**, not a modeling constant.

**Interesting observation:** Random Forest actually had higher *precision* (0.925) than XGBoost (0.783) but lower recall (0.740 vs 0.798). XGBoost was chosen because it ranks risk best overall (highest AUC/Gini/KS), and its recall is better, so it misses fewer defaulters.

---

## 🔍 Model explainability with SHAP

Generated by `python -m src.explain`:

| File | What it shows |
|---|---|
| `reports/figures/shap_summary.png` | Beeswarm plot: each dot is one loan; position = how much that feature pushed the prediction toward default (right) or away (left); color = feature value |
| `reports/figures/shap_feature_importance.png` | Mean absolute SHAP value per feature, i.e. which features matter most overall |

EDA plots (from `python -m src.eda`):
`reports/figures/target_distribution.png` and `reports/figures/income_by_default.png`.

<!-- Optional: embed the images once they are committed
![SHAP summary](reports/figures/shap_summary.png)
![Feature importance](reports/figures/shap_feature_importance.png)
-->

---

## 🚀 Getting started (commands I ran)

These are the exact steps used on my laptop (**Windows + WSL Ubuntu, Python 3.10**).

### 0. Prerequisites
- Python 3.10+
- `git`, `unzip` (optional if you clone instead)
- The dataset file `credit_risk_dataset.csv`

### 1. Get the code
```bash
# Option A: clone
git clone https://github.com/Sotejaswini/Credit_Risk_Prediction_System.git
cd Credit_Risk_Prediction_System

# Option B: from a zip, as I did
unzip Credit-Risk-Prediction-System.zip
cd Credit-Risk-Prediction-System/
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the dataset
```bash
# from inside data/ (adjust the source path to wherever your CSV is)
mv ../../credit_risk_dataset.csv raw/
# final location must be: data/raw/credit_risk_dataset.csv
```

### 5. (Optional) Syntax-check the source
```bash
python -m compileall src
```

### 6. Exploratory data analysis
```bash
python -m src.eda
```
Prints shape, target distribution and missing values, and saves plots to `reports/figures/`.

### 7. Train and evaluate models
```bash
python -m src.train
```
Creates `models/credit_risk_model.joblib` and `models/metrics.json`.

```bash
ls -lh models/
cat models/metrics.json
```

### 8. Generate SHAP explanations
```bash
pip install shap          # not in requirements.txt by default
python -m src.explain
```

### 9. Start the API
```bash
uvicorn api.main:app --reload
```
- API: http://127.0.0.1:8000
- Interactive docs (Swagger UI): http://127.0.0.1:8000/docs

### 10. Start the Streamlit dashboard (in a second terminal)
```bash
source venv/bin/activate
streamlit run frontend/app.py
```
Open http://localhost:8501. **Keep the API from step 9 running**, since the UI calls it.

### 11. Run the tests
```bash
pytest -v
```

### 12. Leave the environment
```bash
deactivate
```

> **Run commands from the project root with `python -m ...`** (not `python src/train.py`). The code uses package imports like `from src.config import ...`, which only resolve this way.

---

## 🌐 Using the API

FastAPI auto-generates documentation at **`/docs`**. Open it to see every route, the expected request schema, and a "Try it out" button.

Example request (check `/docs` for the exact route name and fields in `api/main.py`):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "person_age": 29,
        "person_income": 48000,
        "person_emp_length": 4,
        "loan_amnt": 12000,
        "loan_int_rate": 11.5,
        "cb_person_cred_hist_length": 5,
        "person_home_ownership": "RENT",
        "loan_intent": "EDUCATION",
        "loan_grade": "C",
        "person_default_on_file": "N"
      }'
```

Typical response shape: a default probability and a risk decision/label.

---

## 🖥 Using the Streamlit app

`frontend/app.py` provides a form for the applicant fields above. Submitting it sends a request to the FastAPI service and displays the predicted default risk.

---

## ✅ Testing

```bash
pytest -v
```

| Test file | What it covers |
|---|---|
| `tests/test_feature_engineering.py` | Engineered ratio features are computed correctly |
| `tests/test_api.py` | API endpoints respond correctly (uses `httpx`/FastAPI test client) |

---

## 🛠 Troubleshooting (real issues I hit)

| Symptom | Cause | Fix |
|---|---|---|
| `SyntaxError: unexpected character after line continuation character` pointing at `\n` inside `src/data.py` / `src/config.py` | File was written with **literal `\n` characters** instead of real newlines (typically from pasting escaped text) | Recreate the file with real line breaks (`rm src/file.py && vim src/file.py`), then `python -m compileall src` to verify |
| `ValueError: Dataset is missing required columns: ['person_default_on_file']` | Column list in `data.py`/`config.py` didn't match the CSV headers | Make `config.py` feature names match the CSV exactly (case-sensitive) |
| `ValueError: could not convert string to float: '[5.0001884E-1]'` from `shap.TreeExplainer` | Compatibility problem between **XGBoost 3.x** (new `base_score` format) and the installed **SHAP 0.49** | Update `explain.py` to work around it (the fix that worked for me), or pin an XGBoost/SHAP pair known to work together (e.g. `xgboost<3`), or use XGBoost's native contributions (`booster.predict(..., pred_contribs=True)`) |
| `cd: Credit-Risk-: No such file or directory` | Typo / partial folder name | Use tab-completion |
| Streamlit "Stopping..." needs two `Ctrl+C` | Normal on WSL | Press `Ctrl+C` twice |
| UI loads but predictions fail | API isn't running | Start `uvicorn api.main:app --reload` first |

---

## ⚠️ Limitations and future work

**Limitations**
- **Public, static dataset**: real lenders have far richer data (bureau scores, repayment behavior, macro conditions).
- **No probability calibration** yet, so predicted probabilities may not equal true default rates.
- **Fixed 0.5 threshold** is not tuned to business cost.
- **Fairness is not evaluated**: age, home ownership, etc. need a bias/fairness review before any real-world use. This is a learning/portfolio project, **not** production lending software.
- Features like `loan_grade` and `loan_int_rate` are produced *by the lender's own risk assessment*, which can make the task easier than predicting from raw applicant data alone.

**Ideas for improvement**
- [ ] Hyper-parameter tuning (Optuna / `RandomizedSearchCV`) with cross-validation
- [ ] Probability calibration (Platt scaling / isotonic) and reliability curves
- [ ] Cost-sensitive threshold selection (expected-loss optimization)
- [ ] Handle imbalance explicitly (`scale_pos_weight`, class weights)
- [ ] Per-prediction SHAP explanation (waterfall) in the Streamlit UI
- [ ] Fairness audit across demographic groups
- [ ] Dockerfile + `docker-compose` for API + UI
- [ ] CI with GitHub Actions (`pytest` on every push)
- [ ] Model monitoring and drift detection (PSI)

## License

This project is licensed under the MIT License.
---
