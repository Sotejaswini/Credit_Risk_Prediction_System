import json
import joblib
import numpy as np

from scipy.stats import ks_2samp

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from xgboost import XGBClassifier

from src.data import load_data
from src.preprocessing import build_preprocessor

from src.config import (
    FEATURES,
    TARGET,
    MODEL_DIR,
    MODEL_PATH,
    METRICS_PATH
)


def calculate_ks(y_true, probabilities):

    y_true = np.asarray(y_true)

    default_scores = probabilities[y_true == 1]
    non_default_scores = probabilities[y_true == 0]

    if len(default_scores) == 0 or len(non_default_scores) == 0:
        return None

    return float(
        ks_2samp(default_scores, non_default_scores).statistic
    )


def create_models(scale_pos_weight):

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=15,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=4
        )
    }


def evaluate_model(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    # Demonstration threshold
    predictions = (probabilities >= 0.50).astype(int)

    auc = roc_auc_score(y, probabilities)

    results = {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": calculate_ks(y, probabilities),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions
        ).tolist()
    }

    return results, predictions, probabilities


def main():

    print("\nLoading dataset...")

    df = load_data()

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # 80% development data, 20% final test data
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Split development data into 60% train and 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=42,
        stratify=y_dev
    )

    print("\nDataset split:")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)

    scale_pos_weight = negatives / max(positives, 1)

    models = create_models(scale_pos_weight)

    validation_results = {}

    best_model_name = None
    best_auc = -1

    print("\n========== MODEL TRAINING ==========")

    # Train and compare on validation data
    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        metrics, _, _ = evaluate_model(
            pipeline,
            X_val,
            y_val
        )

        validation_results[name] = metrics

        print("Validation ROC-AUC:", round(metrics["roc_auc"], 4))
        print("Validation Gini:", round(metrics["gini"], 4))
        print("Validation KS:", round(metrics["ks"], 4))

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_model_name = name

    print("\n========== BEST MODEL ==========")
    print("Selected model:", best_model_name)
    print("Validation ROC-AUC:", round(best_auc, 4))

    # Refit selected model using training + validation records
    final_estimator = create_models(scale_pos_weight)[best_model_name]

    final_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", final_estimator)
    ])

    X_train_val = __import__("pandas").concat(
        [X_train, X_val]
    )

    y_train_val = __import__("pandas").concat(
        [y_train, y_val]
    )

    print("\nRefitting selected model on training + validation data...")

    final_pipeline.fit(X_train_val, y_train_val)

    # Final evaluation on untouched test set
    test_metrics, predictions, probabilities = evaluate_model(
        final_pipeline,
        X_test,
        y_test
    )

    print("\n========== FINAL TEST RESULTS ==========")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": final_pipeline,
            "features": FEATURES,
            "model_name": best_model_name,
            "threshold": 0.50
        },
        MODEL_PATH
    )

    # Save evaluation results
    output = {
        "best_model": best_model_name,
        "selection_metric": "Validation ROC-AUC",
        "validation_results": validation_results,
        "test_results": test_metrics,
        "test_threshold": 0.50
    }

    METRICS_PATH.write_text(
        json.dumps(output, indent=4)
    )

    print("\nModel saved:", MODEL_PATH)
    print("Metrics saved:", METRICS_PATH)

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
