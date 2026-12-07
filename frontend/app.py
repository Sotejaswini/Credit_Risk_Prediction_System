import json
from pathlib import Path
import requests
import streamlit as st

st.set_page_config(page_title="Credit Risk Predictor", page_icon="📊", layout="centered")
st.title("Credit Risk Prediction System")
st.caption("Educational ML demonstration — not a real lending decision tool.")

with st.sidebar:
    st.header("API settings")
    api_url = st.text_input("API base URL", "https://credit-risk-prediction-system-yajl.onrender.com/").rstrip("/")
    st.caption("Start the FastAPI server before making predictions.")

st.subheader("Loan applicant details")
with st.form("applicant_form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 100, 28)
    income = c2.number_input("Annual income", min_value=1, value=65000, step=1000)
    home = c1.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    employment = c2.number_input("Employment length (years)", 0.0, 80.0, 4.0)
    intent = c1.selectbox("Loan intent", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    grade = c2.selectbox("Loan grade", ["A", "B", "C", "D", "E", "F", "G"])
    amount = c1.number_input("Loan amount", min_value=1, value=10000, step=500)
    rate = c2.number_input("Interest rate (%)", min_value=0.0, max_value=100.0, value=11.5)
    default_file = c1.selectbox("Previous default on file", ["N", "Y"])
    history = c2.number_input("Credit history length (years)", 0.0, 100.0, 5.0)
    submitted = st.form_submit_button("Predict risk", type="primary")

if submitted:
    payload = {
        "person_age": age, "person_income": income,
        "person_home_ownership": home, "person_emp_length": employment,
        "loan_intent": intent, "loan_grade": grade, "loan_amnt": amount,
        "loan_int_rate": rate, "person_default_on_file": default_file,
        "cb_person_cred_hist_length": history
    }
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        if result["risk_category"] == "High Risk":
            st.error(f"Prediction: {result['risk_category']}")
        else:
            st.success(f"Prediction: {result['risk_category']}")
        st.metric("Estimated probability of default", f"{result['probability_of_default']:.1%}")
        st.write("Model:", result["model"])
        st.info(result["disclaimer"])
    except requests.RequestException as exc:
        st.error(f"Could not reach API: {exc}. Is FastAPI running?")
