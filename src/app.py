"""
FastAPI service that serves the trained churn Pipeline.

The artifact saved in Step 1 is the FULL sklearn Pipeline (preprocessing + classifier),
so serving is simple: build a 1-row DataFrame of RAW features and call the pipeline.
There is deliberately NO manual scaling/encoding here -> no train/serve skew.

Run:
    uvicorn src.app:app --reload
    # interactive docs at http://127.0.0.1:8000/docs
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

# Resolve the model path relative to THIS file (not the working directory) so it
# behaves identically when run locally or copied into a Docker image.
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"
THRESHOLD = 0.5  # probability >= this -> predict churn

app = FastAPI(
    title="Churn Prediction API",
    description="Serves the best churn model (a full sklearn Pipeline) trained in Step 1.",
    version="1.0.0",
)

# Load the pipeline once at import time. The model is tiny, so this is instant and
# avoids re-loading on every request. `None` if it hasn't been trained yet.
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class CustomerFeatures(BaseModel):
    """The 19 raw Telco features, named exactly as the model was trained on."""

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    # A real customer row -> makes the /docs "Try it out" button work immediately.
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 53.85,
                "TotalCharges": 108.15,
            }
        }
    )


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    threshold: float


@app.get("/health")
def health():
    """Liveness + model metadata. CI/CD and load balancers hit this to confirm the service is up."""
    return {
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "model_type": type(model.named_steps["clf"]).__name__ if model is not None else None,
        "n_features_expected": len(CustomerFeatures.model_fields),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """Predict churn probability for one customer."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first (src/train.py).")

    # One raw row -> DataFrame with the right column names. The pipeline handles the rest.
    X = pd.DataFrame([customer.model_dump()])
    proba = float(model.predict_proba(X)[0, 1])  # column 1 = P(churn)

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=proba >= THRESHOLD,
        threshold=THRESHOLD,
    )
