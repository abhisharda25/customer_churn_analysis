"""
Customer Churn Prediction
Train Logistic Regression and Random Forest models.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
accuracy_score,
precision_score,
recall_score,
f1_score,
roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET = "Churn"
TEST_SIZE = 0.20
RANDOM_STATE = 42

def main():

project_dir = Path(__file__).resolve().parent
data_path = project_dir / DATA_FILE

if not data_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}. "
        "Place the CSV file in the project folder."
    )

df = pd.read_csv(data_path)

if df.empty:
    raise ValueError("Dataset is empty.")

if TARGET not in df.columns:
    raise ValueError("Churn target column is missing.")

customer_ids = df["customerID"] if "customerID" in df.columns else None

df = df.drop(columns=["customerID"], errors="ignore")

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

y = (
    df[TARGET]
    .astype(str)
    .str.strip()
    .map({"No": 0, "Yes": 1})
)

if y.isna().any():
    raise ValueError("Invalid values in Churn column.")

X = df.drop(columns=[TARGET])

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessing = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )
}

comparison_rows = []

for model_name, classifier in models.items():

    model = Pipeline([
        ("preprocessing", clone(preprocessing)),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    comparison_rows.append(metrics)

    predictions_df = X_test.copy()

    if customer_ids is not None:
        predictions_df.insert(
            0,
            "customerID",
            customer_ids.loc[X_test.index]
        )

    predictions_df["actual_churn"] = y_test.to_numpy()
    predictions_df["predicted_churn"] = predictions
    predictions_df["churn_probability"] = probabilities

    safe_name = model_name.lower().replace(" ", "_")

    predictions_df.to_csv(
        project_dir / f"{safe_name}_test_predictions.csv",
        index=False
    )

    joblib.dump(
        model,
        project_dir / f"{safe_name}_model.joblib"
    )

    print(f"\n{model_name}")

    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

results = pd.DataFrame(comparison_rows)

results.to_csv(
    project_dir / "model_comparison.csv",
    index=False
)

print("\nTraining completed successfully!")
print("Prediction files saved.")
print("Model comparison saved.")
print("Trained models saved.")
if __name__ == "__main__":
    main()
