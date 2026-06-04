# Project Memory — Churn MLOps

A running log of **what** we built, **why** we did it that way, and **how** we did it.
Updated step by step. The goal of this project is to learn MLOps tooling (MLflow, Docker,
CI/CD, Azure) — not to build the perfect model.

**Build plan:** 6 steps, defined in `CLAUDE (1).md`.

**Stack locked at build time (Python 3.13):**
pandas 2.3 · numpy 2.4 · scikit-learn 1.9 · xgboost 3.2 · mlflow 3.13 · fastapi 0.136 · pydantic 2.13

---

## Step 1 — Setup, Training & MLflow Tracking ✅ (2026-06-04)

### 1.1 Environment: Python 3.13 (not 3.14)

- **What:** Recreated the `venv` on Python **3.13** (from Homebrew), replacing the system Python 3.14.
- **Why:** The ML ecosystem lags behind the newest Python. numpy/pandas/xgboost don't ship
  prebuilt **wheels** for 3.14 yet, so pip would try to *compile from source* on the M1 and mostly
  fail. 3.13 is ~a year old → every package has wheels → clean installs. Bonus: we'll match this
  to `python:3.13-slim` in Docker later, so laptop and container run the same Python (that parity
  is core to MLOps).
- **How:**
  ```bash
  rm -rf venv
  /opt/homebrew/bin/python3.13 -m venv venv
  ./venv/bin/python -m pip install --upgrade pip
  ```

### 1.2 Dependencies: reproducible "resolve loose → freeze exact"

- **What:** Rewrote `requirements.txt`. First with loose lower bounds (`pandas>=2.2` …), installed,
  then pinned the **exact** resolved versions.
- **Why:** The original pins were 2023-era (numpy 1.24.3, mlflow 2.8.0) and dead on Python 3.13.
  Loose bounds let pip's resolver find a mutually-compatible set instead of us guessing patch
  numbers; freezing exact versions afterward makes the install **reproducible** across laptop, CI,
  and Docker. This is exactly how lockfiles / `pip-compile` work in industry.
- **How:**
  ```bash
  ./venv/bin/pip install -r requirements.txt   # with loose bounds
  ./venv/bin/pip check                          # confirm no dependency conflicts
  # then pinned direct deps to exact versions in requirements.txt
  ```
- **Version-drift gotchas this exposed (important):**
  - xgboost 1.x → 3.x **removed** `use_label_encoder`. Passing it now *errors* (not just warns).
  - mlflow 2.x → 3.x: `log_model(...)` uses `name=` instead of the deprecated `artifact_path=`.

### 1.3 Git foundation

- **What:** `git init` on branch `main`, plus a `.gitignore`.
- **Why:** The whole project is about CI/CD, which runs *on git pushes* — so git is the backbone.
  The `.gitignore` choices teach an MLOps rule: **artifacts and data are not source code.**
  - `mlruns/`, `mlflow.db`, `mlartifacts/` → MLflow's local stores, regenerated locally
  - `models/*.pkl` → trained binaries are *build outputs*, tracked by MLflow / shipped in Docker
  - `data/`, `*.csv` → public Kaggle dataset; data versioning belongs in tools like DVC, not git
- **How:**
  ```bash
  git init -b main
  git status --ignored --short   # verify venv/, data/, mlflow.db show as ignored
  ```

### 1.4 Dataset sanity check

- **What:** Inspected the Telco CSV before training.
- **Why:** "Know your data before you log experiments." Two things matter here:
  - `TotalCharges` is stored as **text** with 11 blank rows → must coerce to numeric, drop NaN
    (7043 → 7032 rows).
  - Churn is **26.5%** — imbalanced. So **accuracy is a trap** (predict "No" for everyone = 73.5%
    accuracy but a useless model). **AUC / F1** are the honest metrics.

### 1.5 Training script + MLflow tracking (`src/train.py`)

- **What:** Trains 3 models (LogisticRegression, RandomForest, XGBoost), each wrapped in a single
  sklearn **Pipeline** (preprocessing + classifier), logs every run to MLflow, saves the best
  pipeline to `models/best_model.pkl`.
- **Why two deliberate upgrades over the original draft:**
  1. **One Pipeline instead of separate scaler + per-column LabelEncoders.** The draft saved only
     `scaler.pkl` and threw the encoders away → **train/serve skew**: at serving time the API
     wouldn't know how training encoded `"Contract": "Two year"`. Bundling *all* preprocessing +
     the model into one Pipeline and saving that one object guarantees identical transforms in
     training and production. (Also means Step 2 loads one file, no `scaler.pkl` needed.)
     We use `OneHotEncoder(handle_unknown="ignore")` so unseen categories don't crash inference.
  2. **Log a model signature + input example** so the saved model documents its own input schema.
- **The MLflow mental model (the new part):**

  | Concept | What it is | In our code |
  |---|---|---|
  | Experiment | named bucket of runs | `"churn-prediction"` |
  | Run | one training attempt | one per model |
  | Params | inputs you chose (hyperparams) | `log_params(model.get_params())` |
  | Metrics | numbers you measured | accuracy, f1, auc |
  | Model/Artifacts | files produced (the pipeline) | `log_model(...)` |
  | Backend store | where structured data is saved | `sqlite:///mlflow.db` |
  | Artifact store | where files are saved | `mlruns/` |

- **How:**
  ```bash
  ./venv/bin/python src/train.py
  ```
- **Results (logged to MLflow):**

  | Model | Accuracy | F1 | AUC |
  |---|---|---|---|
  | **LogisticRegression** | 0.804 | 0.608 | **0.836** ← best |
  | RandomForest | 0.783 | 0.540 | 0.813 |
  | XGBoost | 0.767 | 0.547 | 0.809 |

  (LR wins because proper scaling + one-hot suits it, while the trees slightly overfit at defaults.)

### 1.6 Bugs we hit — and the lessons (the most valuable part)

1. **MLflow 3.x deprecated the plain-file store.** It now *requires* a database backend. Querying
   `file:./mlruns` raised "filesystem tracking backend is in maintenance mode."
   → **Lesson:** MLflow splits storage into a **backend store** (sqlite DB: experiments, runs,
     params, metrics) and an **artifact store** (`mlruns/`: the model files). A real DB backend is
     also what unlocks the **Model Registry**.

2. **Space in the folder path broke MLflow.** Our path is `Freelance projects/…` (has a space).
   MLflow's auto-generated *absolute* tracking URI URL-encoded the space to `%20`, then SQLite
   treated `%20` literally → it created a junk directory `Freelance%20projects/…/mlflow.db`.
   → **Lesson:** spaces in project paths break tooling constantly. Fix = set an **explicit relative**
     tracking URI (`sqlite:///mlflow.db`) instead of trusting auto-defaults. (We deleted the junk dir.)

3. **Integer-column schema warning.** `SeniorCitizen`/`tenure` are ints; MLflow warned that int
   columns can't carry missing values at inference.
   → **Fix:** cast numeric features to `float64` before logging, so the saved schema uses doubles.

### 1.7 Viewing experiments — the MLflow UI

- **How:**
  ```bash
  ./venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
  # open http://127.0.0.1:5001
  ```
- **Why port 5001:** port **5000 is taken by macOS AirPlay Receiver**.
- **What to do in it:** open the `churn-prediction` experiment → tick all 3 runs → **Compare** →
  sort by `auc`. This is the core MLflow workflow: evidence-based model selection.

### Step 1 outcome

Empty folder → tracked, reproducible 3-model experiment with a saved, serving-ready Pipeline.
Files created: `src/train.py`, `requirements.txt` (pinned), `.gitignore`, `models/best_model.pkl`,
`mlflow.db`, `mlruns/`.

---

## Step 2 — FastAPI Model Serving ✅ (2026-06-04)

`src/app.py` serves the trained Pipeline over HTTP.

### 2.1 Why serving is trivial here

Because Step 1 saved the **whole Pipeline** (preprocessing + classifier) as one object, the API
just builds a 1-row DataFrame of **raw** features and calls `predict_proba`. No scaling/encoding in
the API → no train/serve skew. This is the concrete payoff of the Pipeline decision.

### 2.2 Endpoints

- `GET /health` — liveness + model metadata (status, model_loaded, model_type, n_features).
  Load balancers and the Step-5 CI/CD smoke test will hit this.
- `POST /predict` — takes the 19 raw features as JSON, returns
  `{churn_probability, churn_prediction, threshold}`.

### 2.3 Design choices (the why)

- **Load the model once at import**, not per request — the model is tiny; reloading each call wastes time.
- **Path resolved relative to the file** (`Path(__file__).parent.parent / "models" / ...`), not the
  working directory — so it behaves identically locally and inside Docker (where cwd differs).
- **Pydantic schema = the contract.** 19 fields named exactly as the training columns; categoricals
  `str`, numerics `int`/`float`. Invalid/missing input → automatic **422** with a precise error list.
  Free input validation, no manual checks.
- **Real example payload** embedded in the schema so `/docs` "Try it out" works instantly.
- `model = None` guard → returns **503** if the model file is missing instead of crashing.

### 2.4 Verified working

- `/health` → `{"status":"ok","model_loaded":true,"model_type":"LogisticRegression",...}`
- `/predict` (valid) → returns a probability. Our example customer *actually churned* but the model
  gives ~0.29 → a **false negative**. Honest reminder that an 80%-accurate model misses cases — which
  is why we track F1/AUC, not just accuracy.
- `/predict` (bad input) → **422** with field-by-field errors.

### How to run

```bash
uvicorn src.app:app --reload     # docs at http://127.0.0.1:8000/docs
```

---

## Step 3 — API Tests (pytest) ✅ (2026-06-04)

`tests/test_api.py` — 5 tests, all green.

### 3.1 How

- FastAPI **TestClient** (built on httpx) calls the app **in-process** — no running server needed,
  which is exactly what CI wants.
- `pyproject.toml` sets `pythonpath = ["."]` so `from src.app import app` resolves. By default
  pytest does **not** put the project root on `sys.path` → classic `ModuleNotFoundError: No module
  named 'src'`. This one line fixes it.

### 3.2 What we test (and why each matters)

1. `test_health_ok` — service up, model loaded, 19 features (liveness check).
2. `test_predict_valid_returns_probability` — 200 + probability in [0, 1] (happy path).
3. `test_predict_missing_fields_returns_422` — Pydantic rejects incomplete input.
4. `test_predict_wrong_type_returns_422` — wrong type (`tenure:"two"`) rejected.
5. `test_predict_ranks_risk_sensibly` — **behavioral**: a high-risk profile must score higher than a
   low-risk one. Tests the *model's logic*, not just plumbing — a swapped or broken pipeline would
   still return 200 but fail this.

### 3.3 CI gotcha to remember (Step 5)

The model `.pkl` is git-ignored, so it won't exist in a fresh CI checkout. **The CI job must run
`python src/train.py` BEFORE `pytest`**, or every test fails on a missing model.

### 3.4 Known harmless warning

`StarletteDeprecationWarning: ... install httpx2 instead` — fresh Starlette prefers the newer httpx.
Not breaking; a future cleanup.

### How to run

```bash
pytest -v
```

---

## Quick command cheat-sheet

```bash
# activate the env (or just prefix ./venv/bin/)
source venv/bin/activate

# train + log to MLflow
python src/train.py

# view experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # http://127.0.0.1:5001

# serve the model API
uvicorn src.app:app --reload                                    # http://127.0.0.1:8000/docs

# run tests
pytest -v

# quick API checks
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"Yes","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Mailed check","MonthlyCharges":53.85,"TotalCharges":108.15}'
```

---

## Next up

- **Step 4 — Docker** (`python:3.13-slim`, `--platform linux/amd64` for Azure) — *Esandu solo,
  with Claude giving step-by-step instructions.*
- **Step 5 — GitHub Actions CI/CD** — must `python src/train.py` before `pytest`, then build + push
  the image. *Esandu solo, Claude guiding.*
- **Step 6 — Azure VM deploy** — *Esandu solo, Claude guiding.*
