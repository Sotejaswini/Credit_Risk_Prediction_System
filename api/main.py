from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.config import MODEL_PATH
from src.feature_engineering import add_features

app = FastAPI(title="Credit Risk Prediction API", version="1.0.0",
              description="Educational loan default risk prediction demo.")

class Applicant(BaseModel):
    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: str
    person_emp_length: float = Field(ge=0, le=80)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float = Field(ge=0, le=100)
    person_default_on_file: str
    cb_person_cred_hist_length: float = Field(ge=0, le=100)

def get_artifact():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not trained. Run: python -m src.train")
    return joblib.load(MODEL_PATH)

@app.get("/")
def root():
    return {"message": "Credit Risk Prediction API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}

@app.post("/predict")
def predict(applicant: Applicant):
    artifact = get_artifact()
    row = pd.DataFrame([applicant.model_dump()])
    row = add_features(row)
    probability = float(artifact["pipeline"].predict_proba(row[artifact["features"]])[:, 1][0])
    threshold = float(artifact.get("threshold", 0.5))
    risk = "High Risk" if probability >= threshold else "Low Risk"
    return {
        "risk_category": risk,
        "probability_of_default": round(probability, 4),
        "threshold": threshold,
        "model": artifact["model_name"],
        "disclaimer": "Educational estimate only; not a lending or approval decision."
    }
