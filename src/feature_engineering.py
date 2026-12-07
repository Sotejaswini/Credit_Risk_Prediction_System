import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple affordability indicators; avoid dividing by zero."""
    out = df.copy()
    income = out["person_income"].replace(0, pd.NA)
    out["loan_to_income"] = out["loan_amnt"] / income
    out["loan_to_income"] = out["loan_to_income"].fillna(0).clip(0, 100)
    out["income_per_month"] = (out["person_income"] / 12).clip(lower=0)
    out["loan_to_monthly_income"] = (
        out["loan_amnt"] / out["income_per_month"].replace(0, pd.NA)
    ).fillna(0).clip(0, 100)
    return out
