"""
Churn model training with MLflow experiment tracking.

Trains 3 models, each wrapped in a single sklearn Pipeline (preprocessing + classifier),
logs params/metrics/model to MLflow for every run, and saves the best pipeline to disk.

Run:
    python src/train.py
    mlflow ui        # then open http://127.0.0.1:5000
"""
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = "models"
EXPERIMENT_NAME = "churn-prediction"
# Explicit + relative on purpose: avoids MLflow auto-encoding the space in the folder path
# into a broken "%20" absolute path. SQLite backend (vs deprecated file store) enables the registry.
TRACKING_URI = "sqlite:///mlflow.db"


def load_data(path):
    df = pd.read_csv(path)
    # TotalCharges is stored as text and has 11 blank rows -> coerce to numeric, drop them.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()
    df = df.drop(columns=["customerID"])          # an identifier, not a predictive feature
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def make_pipeline(model, numeric_cols, categorical_cols):
    """Bundle preprocessing + model so training and serving use the EXACT same transforms.

    handle_unknown='ignore' means a category never seen in training won't crash inference.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return Pipeline(steps=[("prep", preprocessor), ("clf", model)])


def train_one(name, model, numeric_cols, categorical_cols, X_train, X_test, y_train, y_test):
    pipe = make_pipeline(model, numeric_cols, categorical_cols)

    # Each `with mlflow.start_run(...)` block is ONE tracked run in the experiment.
    with mlflow.start_run(run_name=name):
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        # --- MLflow tracking ---
        mlflow.set_tag("model_type", name)            # free-form label for filtering in the UI
        mlflow.log_params(model.get_params())         # the inputs you chose (hyperparameters)
        mlflow.log_metric("accuracy", acc)            # the results you measured
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("auc", auc)

        # Log the fitted pipeline as a versioned model artifact, with its input/output schema.
        signature = infer_signature(X_test, preds)
        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",                             # mlflow 3.x keyword (replaces artifact_path)
            input_example=X_test.head(3),
            signature=signature,
        )

        print(f"{name:20s} | acc={acc:.4f}  f1={f1:.4f}  auc={auc:.4f}")
        return auc, pipe


if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(include="object").columns.tolist()
    # Cast int features to float so the logged schema uses doubles (ints can't carry NaN at inference).
    X[numeric_cols] = X[numeric_cols].astype("float64")

    # stratify=y keeps the 26.5% churn rate identical in train and test (matters when imbalanced).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }

    best_auc, best_pipe, best_name = 0.0, None, None
    for name, model in models.items():
        auc, pipe = train_one(
            name, model, numeric_cols, categorical_cols,
            X_train, X_test, y_train, y_test,
        )
        if auc > best_auc:
            best_auc, best_pipe, best_name = auc, pipe, name

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "best_model.pkl"))
    print(f"\nBest model: {best_name} (AUC={best_auc:.4f}) -> {MODEL_DIR}/best_model.pkl")
