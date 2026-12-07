import pandas as pd

from src.config import (
    DATA_PATH,
    TARGET,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from src.feature_engineering import add_features


def load_data(path=DATA_PATH):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    # Standardize the default history column name
    if (
        "cb_person_default_on_file" in df.columns
        and "person_default_on_file" not in df.columns
    ):
        df = df.rename(
            columns={
                "cb_person_default_on_file":
                "person_default_on_file"
            }
        )

    raw_features = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    required = raw_features + [TARGET]

    missing = sorted(
        set(required) - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    df = df[required].copy()

    # Remove duplicates
    df = df.drop_duplicates()

    # Convert target to numeric
    df[TARGET] = pd.to_numeric(
        df[TARGET], errors="coerce"
    )

    # Keep valid binary target values
    df = df[df[TARGET].isin([0, 1])].copy()

    if df.empty:
        raise ValueError("No valid records found.")

    # Feature engineering
    df = add_features(df)

    return df
