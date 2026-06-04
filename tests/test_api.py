"""
API tests for the churn service.

Uses FastAPI's TestClient (built on httpx) to call the app IN-PROCESS — no running
server required, which is exactly what you want in CI.

Run:
    pytest -v

NOTE: these tests require a trained model at models/best_model.pkl. In CI, run
`python src/train.py` before pytest (the .pkl is git-ignored, so it won't be in the repo).
"""
from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

# A new, month-to-month customer on electronic check with no add-ons = classic high churn risk.
HIGH_RISK = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 85.0,
}

# A long-tenured customer on a two-year contract with add-ons = classic low churn risk.
LOW_RISK = {
    **HIGH_RISK,
    "tenure": 72,
    "OnlineSecurity": "Yes",
    "TechSupport": "Yes",
    "Contract": "Two year",
    "PaymentMethod": "Bank transfer (automatic)",
    "TotalCharges": 6100.0,
}


def test_health_ok():
    """Service is up and the model loaded."""
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_features_expected"] == 19


def test_predict_valid_returns_probability():
    """A valid request returns 200 and a probability in [0, 1]."""
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_prediction"], bool)


def test_predict_missing_fields_returns_422():
    """Missing required fields -> Pydantic rejects with 422 (no manual validation needed)."""
    r = client.post("/predict", json={"gender": "Male"})
    assert r.status_code == 422


def test_predict_wrong_type_returns_422():
    """Wrong type (tenure as text) -> 422."""
    bad = {**HIGH_RISK, "tenure": "two"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_ranks_risk_sensibly():
    """Behavioral check: the high-risk profile must score higher than the low-risk one.

    This tests the MODEL'S LOGIC, not just the HTTP layer. A swapped pipeline or a broken
    preprocessing step would still return 200 — but it would fail this.
    """
    high = client.post("/predict", json=HIGH_RISK).json()["churn_probability"]
    low = client.post("/predict", json=LOW_RISK).json()["churn_probability"]
    assert high > low
