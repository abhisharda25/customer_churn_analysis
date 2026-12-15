"""
Customer Churn Prediction
Trains Logistic Regression and Random Forest models on the IBM Telco
Customer Churn dataset and saves test predictions and model comparison.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET = "Churn"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def main():
    data_path = Path(DATA_FILE)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Place the CSV file in the same folder as train.py."
        )

    df = pd.read_csv(data_path)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found in the dataset.")

    # customerID is an identifier, not a useful prediction feature.
    df = df.drop(columns=["customerID"], errors="ignore")

    # TotalCharges is stored as text in the original dataset; convert it to numeric.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(str).str.strip().map({"No": 0, "Yes": 1})

    if y.isna().any():
        raise ValueError("Unexpected values found in the Churn target column.")

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    comparison_rows = []

    for model_name, classifier in models.items():
        model = Pipeline(
            steps=[
                ("preprocessing", preprocessing),
                ("classifier", classifier),
            ]
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
        }
        comparison_rows.append(metrics)

        output_name = (
            "logistic_regression_test_predictions.csv"
            if model_name == "Logistic Regression"
            else "random_forest_test_predictions.csv"
        )
        pd.DataFrame(
            {
                "actual_churn": y_test.to_numpy(),
                "predicted_churn": predictions,
                "churn_probability": probabilities,
            }
        ).to_csv(output_name, index=False)

        model_file = (
            "logistic_regression_model.joblib"
            if model_name == "Logistic Regression"
            else "random_forest_model.joblib"
        )
        joblib.dump(model, model_file)

        print(f"\n{model_name}")
        for metric_name, value in metrics.items():
            if metric_name != "model":
                print(f"{metric_name}: {value:.4f}")

    pd.DataFrame(comparison_rows).to_csv("model_comparison.csv", index=False)
    print("\nTraining complete.")
    print("Saved prediction CSV files, model_comparison.csv, and trained model files.")


if __name__ == "__main__":
    main()

