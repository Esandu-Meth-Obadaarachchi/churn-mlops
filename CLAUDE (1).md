# CLAUDE.md - Churn MLOps Project Context

## Who I Am

My name is Esandu. I am a final-year BSc AI and Data Science student at IIT (affiliated with Robert Gordon University, Aberdeen). I also work as a Freelance AI Engineer and Team Lead at SLT Telecom PLC. I am actively applying for AI/ML Engineer and Data Scientist roles in Sri Lanka.

I am building this project to close my MLOps skill gap. Every job I am applying to asks for MLflow, Docker, GitHub Actions and cloud deployment. I have zero of this on my CV right now. After this project I will have all of it with a working GitHub repo to show.

---

## What This Project Is

An end-to-end MLOps pipeline for customer churn prediction.

This is NOT about building the best ML model. It is about everything around the model: experiment tracking, model serving, containerisation, CI/CD and cloud deployment. That is what real ML teams do and what junior candidates are missing.

---

## Tech Stack

- Python 3.10+
- scikit-learn (Logistic Regression, Random Forest)
- XGBoost
- MLflow (experiment tracking)
- FastAPI + Pydantic (model serving API)
- Docker (containerisation)
- GitHub Actions (CI/CD pipeline)
- Azure Virtual Machine (cloud deployment, replacing AWS EC2)
- Docker Hub (container registry)
- Dataset: Telco Customer Churn from Kaggle

---

## Project Folder Structure

```
churn-mlops/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── train.py
│   ├── predict.py
│   └── app.py
├── models/
│   ├── best_model.pkl
│   └── scaler.pkl
├── tests/
│   └── test_api.py
├── Dockerfile
├── requirements.txt
├── .github/
│   └── workflows/
│       └── ci-cd.yml
└── README.md
```

---

## Step-by-Step Build Plan

### Step 1: Project Setup and Training Script (DONE in planning session)

Set up virtual environment, install dependencies and write the training script.

#### Environment Setup

```bash
mkdir churn-mlops && cd churn-mlops
mkdir data notebooks src models tests .github .github/workflows
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
git init
```

#### requirements.txt

```
pandas==2.1.0
numpy==1.24.3
scikit-learn==1.3.0
xgboost==1.7.6
mlflow==2.8.0
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.4.2
python-multipart==0.0.6
pytest==7.4.3
httpx==0.25.1
joblib==1.3.2
```

#### .gitignore

```
venv/
__pycache__/
*.pyc
.env
mlruns/
models/*.pkl
data/
*.csv
```

#### src/train.py (full working code)

```python
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
import joblib
import os

def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    df.drop("customerID", axis=1, inplace=True)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df

def preprocess(df):
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    return X_scaled, y

def train_model(model, model_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("auc", auc)
        mlflow.sklearn.log_model(model, "model")
        print(f"{model_name} | Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        return auc, model

if __name__ == "__main__":
    mlflow.set_experiment("churn-prediction")
    df = load_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    }
    best_auc = 0
    best_model = None
    for name, model in models.items():
        auc, trained_model = train_model(model, name, X_train, X_test, y_train, y_test)
        if auc > best_auc:
            best_auc = auc
            best_model = trained_model
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nBest model saved with AUC: {best_auc:.4f}")
```

#### To run training and view MLflow UI

```bash
python src/train.py
mlflow ui
# Open http://127.0.0.1:5000 in browser
```

---

### Step 2: FastAPI Model Serving (TODO)

Create src/app.py that loads models/best_model.pkl and models/scaler.pkl and exposes two endpoints:

- POST /predict: accepts customer data as JSON, returns churn probability
- GET /health: returns model metadata and status

Use Pydantic for input validation. All 19 feature columns from the Telco dataset must be defined in the Pydantic schema.

Run locally with:
```bash
uvicorn src.app:app --reload
```

Test with curl or the FastAPI docs at http://127.0.0.1:8000/docs

---

### Step 3: Unit Tests (TODO)

Create tests/test_api.py using pytest and httpx.

Write at least:
- Test for valid prediction input returning 200 and a probability between 0 and 1
- Test for invalid input returning 422

Run with:
```bash
pytest tests/
```

---

### Step 4: Docker (TODO)

Create a Dockerfile at the root of the project.

It must:
- Use python:3.10-slim as base image
- Copy requirements.txt and install dependencies
- Copy src/ and models/ into the container
- Expose port 8000
- Start the FastAPI app with uvicorn

Build and run locally:
```bash
docker build -t churn-mlops .
docker run -p 8000:8000 churn-mlops
```

Test the same endpoints to confirm the container behaves identically to local.

Create a Docker Hub account if not already done. Push the image:
```bash
docker tag churn-mlops yourdockerhubusername/churn-mlops:latest
docker push yourdockerhubusername/churn-mlops:latest
```

---

### Step 5: GitHub Actions CI/CD (TODO)

Create .github/workflows/ci-cd.yml

The workflow must trigger on every push to main and do these steps in order:
1. Checkout the code
2. Set up Python 3.10
3. Install dependencies
4. Run pytest
5. Build the Docker image
6. Log in to Docker Hub using GitHub Secrets
7. Push the image to Docker Hub

GitHub Secrets needed (set these in the repo settings under Settings > Secrets > Actions):
- DOCKER_USERNAME
- DOCKER_PASSWORD

---

### Step 6: Azure VM Deployment (TODO)

Using Azure instead of AWS EC2 because Azure is more common in Sri Lanka enterprise and adds a second cloud platform to the CV alongside AWS (which is already on CV from ESAI).

Steps:
1. Create a Standard B1s VM (1 vCPU, 1GB RAM) on Azure. Free tier eligible within the $200 credit.
2. Choose Ubuntu 22.04 LTS as the OS.
3. Open port 8000 in the Azure Network Security Group (inbound rule).
4. SSH into the VM and install Docker.
5. Pull the Docker image from Docker Hub.
6. Run the container.
7. Add a simple HTML frontend (index.html) served by the FastAPI app or a separate static server so the demo is visual.

IMPORTANT: Always stop (deallocate) the VM when not in use. Do not delete it, just stop it. This prevents credit burn while idle.

---

## CV Line to Add After Completion

"Built and deployed an end-to-end MLOps pipeline for customer churn prediction. Tracked experiments using MLflow across 3 model architectures, containerised the serving API with Docker and deployed to Azure via GitHub Actions CI/CD. Model served through a FastAPI endpoint with live inference."

---

## Skills This Project Closes on CV

- MLflow (experiment tracking, model registry)
- Docker (containerisation, image building)
- GitHub Actions (CI/CD for ML)
- FastAPI for ML serving
- Azure Virtual Machine deployment
- Model versioning
- Unit testing for ML APIs

---

## My Background Context for Claude Code

- I use an M1 MacBook Air (8GB RAM). Docker runs natively on Apple Silicon.
- I prefer Gemini API (free tier) over local LLMs due to RAM constraints. Not relevant for this project but good to know.
- I already have AWS EC2 experience from deploying ESAI (my personal RAG AI system). Azure is new for me.
- I have strong FastAPI experience from SLT PowerProx and SLT PowerZenith. The API work in Step 2 should feel familiar.
- I have Docker installed and a Docker Hub account set up.
- I have an Azure account with $200 free credit (first month, new account).
- I prefer to understand WHY a decision is made, not just copy-paste code. Always explain the reasoning briefly.
- Keep explanations concise. I am not a beginner in Python or ML, only in MLOps tooling.

---

## What To Do If Something Breaks

- MLflow not starting: check if port 5000 is already in use. Run `lsof -i :5000` and kill the process.
- XGBoost warning about use_label_encoder: safe to ignore in this version, it is deprecated but not breaking.
- Docker build failing on M1: make sure to specify `--platform linux/amd64` if deploying to Azure Linux VM. Example: `docker buildx build --platform linux/amd64 -t churn-mlops .`
- Azure VM connection refused on port 8000: check the Network Security Group inbound rules. Port 8000 must be open.
- GitHub Actions failing: check that DOCKER_USERNAME and DOCKER_PASSWORD secrets are set correctly in the repo.
