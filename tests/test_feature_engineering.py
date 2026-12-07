import pandas as pd
from src.feature_engineering import add_features

def test_add_features():
    df = pd.DataFrame({"person_income": [60000], "loan_amnt": [12000]})
    result = add_features(df)
    assert result.loc[0, "loan_to_income"] == 0.2
    assert result.loc[0, "income_per_month"] == 5000
