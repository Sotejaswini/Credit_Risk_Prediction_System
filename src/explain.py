
import matplotlib
matplotlib.use("Agg")

import joblib
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from src.data import load_data
from src.config import (
    FEATURES,
    TARGET,
    MODEL_PATH,
    PLOTS_DIR
)


def main():

    print("\nLoading trained model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run: python -m src.train"
        )

    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]

    # Load dataset
    print("Loading dataset...")

    df = load_data()

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # Recreate the held-out test split
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Select a sample for SHAP analysis
    X_sample = X_test.sample(
        n=min(500, len(X_test)),
        random_state=42
    )

    # Transform data using the trained preprocessing pipeline
    print("Transforming test data...")

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    transformed = preprocessor.transform(X_sample)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    # Calculate SHAP contributions using XGBoost native API
    print("Calculating SHAP values...")

    booster = model.get_booster()

    dmatrix = xgb.DMatrix(
        transformed,
        feature_names=list(feature_names)
    )

    contributions = booster.predict(
        dmatrix,
        pred_contribs=True
    )

    # Remove the final bias column
    shap_values = contributions[:, :-1]

    print("SHAP values calculated successfully!")

    # Create output directory
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # SHAP summary plot
    print("Generating SHAP summary plot...")

    shap.summary_plot(
        shap_values,
        transformed,
        feature_names=feature_names,
        max_display=15,
        show=False
    )

    plt.title("SHAP Feature Impact - Credit Risk Model")
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "shap_summary.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP feature importance bar plot
    print("Generating feature importance plot...")

    shap.summary_plot(
        shap_values,
        transformed,
        feature_names=feature_names,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.title("Global Feature Importance")
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "shap_feature_importance.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP analysis completed successfully!")

    print("\nGenerated files:")

    print(PLOTS_DIR / "shap_summary.png")
    print(PLOTS_DIR / "shap_feature_importance.png")


if __name__ == "__main__":
    main()

