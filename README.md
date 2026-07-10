# Credit Approval DataOps Pipeline (Assignment 1.2 to 1.5)

This project implements the required workflow using the `credit_approval.csv` dataset.

## 1.2 Data Ingestion

- Dataset used: UCI Credit Approval dataset (local file: `../credit_approval.csv`).
- Public source reference: https://archive.ics.uci.edu/dataset/27/credit+approval
- Record count is captured per run in `outputs/runs/<run_id>/manifest.json`.
- Deployment-safe dataset path:
  - default: `data/credit_approval.csv`
  - optional override: `DATASET_PATH` environment variable

## 1.3 Data Pre-processing

The pipeline performs:
- Summary statistics for numeric columns.
- Missing value checks (`?` treated as missing).
- Median imputation for numeric columns.
- Data type inspection.
- Min-Max normalization for numeric features.

Generated artifacts:
- `summary_stats.csv`
- `missing_values.csv`
- `dtypes.csv`
- `preprocessed_preview.csv`

## 1.4 EDA

The pipeline performs:
- Correlation coefficients for numeric features (`numeric_correlation.csv`).
- Categorical association with target using Cramer's V (`categorical_target_association.csv`).
- Feature binning on age (`binned_preview.csv`).
- One-hot encoding for categorical features.
- Feature importance using RandomForest (`feature_importance.csv`).
- Univariate and bivariate charts:
  - target distribution
  - age histogram
  - numeric correlation heatmap
  - age vs target boxplot

Additional ML metrics logged:
- accuracy
- precision
- recall
- f1

## 1.5 DataOps Automation (Every 2 Minutes)

- Prefect scheduler runs the full preprocessing + EDA pipeline every 2 minutes.
- All run artifacts are versioned in `outputs/runs/<run_id>/`.
- Activity logs are written to `logs/pipeline.log`.

## Sub-Objective 2: Machine Learning Pipeline

### 2.1 Model Preparation

- Business problem: predict credit approval (`approved`) as binary classification.
- Two algorithms selected:
  - Logistic Regression
  - Random Forest Classifier

### 2.2 Model Training

- Dataset split is fixed at 70% train and 30% test.
- Stratified split is used to preserve class balance.

### 2.3 Model Evaluation

- Both models are evaluated on the test split.
- Comparison output is saved to:
  - `outputs/ml_runs/<run_id>/model_comparison.csv`
  - `outputs/ml_runs/<run_id>/best_model_metrics.csv`

### 2.4 MLOps Monitoring

- Metrics monitored and logged for each model run:
  - accuracy
  - precision
  - recall
  - f1
  - roc_auc
- Monitoring history is appended to:
  - `outputs/ml_monitoring_history.csv`
- Model artifacts are versioned in:
  - `outputs/models/<run_id>_<model>.joblib`
- ML pipeline logs are written to:
  - `logs/ml_pipeline.log`

## Cloud Dashboard

- Streamlit dashboard in `dashboard/app.py` displays:
  - latest run metadata
  - preprocessing outputs
  - EDA tables
  - charts
  - pipeline logs

You can deploy this Streamlit app to Streamlit Community Cloud or any VM/container for cloud hosting.

## Setup

From project root (`credit_approval_dataops`):

```bash
/usr/bin/python3 -m pip install -r requirements.txt
```

Ensure dataset is present at:

```bash
credit_approval_dataops/data/credit_approval.csv
```

## Run Once

```bash
/usr/bin/python3 src/run_once.py
```

## Start 2-Minute Scheduler

```bash
/usr/bin/python3 src/scheduler.py
```

This uses Prefect flow deployment with a 2-minute interval.

## Run Scheduler Once (No Recurring Schedule)

```bash
/usr/bin/python3 src/scheduler.py --once
```

## Start Dashboard

```bash
/usr/bin/python3 -m streamlit run dashboard/app.py
```

## Run ML Pipeline Once (Sub-Objective 2)

```bash
/usr/bin/python3 src/run_ml_once.py
```

## Sub-Objective 3: API Access

### 3.1 Retrieve Key Application Details via Built-in APIs

- API framework: FastAPI (with built-in OpenAPI + Swagger docs).
- Service file: `api/app.py`
- Built-in docs:
  - Swagger UI: `http://127.0.0.1:8001/docs`
  - OpenAPI schema: `http://127.0.0.1:8001/openapi.json`

### 3.2 Display At Least Four Details Retrieved Through APIs

- Use endpoint `GET /application/details` to retrieve and display details such as:
  - latest data run id
  - latest ml run id
  - dataset records
  - best model
  - accuracy / precision / recall / f1 / roc_auc

### API Endpoints

- `GET /` service metadata
- `GET /health` health check
- `GET /flow` project flow information
- `GET /deployment` deployment details
- `GET /runs/data/latest` latest DataOps run info
- `GET /runs/ml/latest` latest ML run + model comparison
- `GET /application/details` consolidated key application details

### Run API Service

```bash
/usr/bin/python3 -m uvicorn api.app:app --host 0.0.0.0 --port 8001
```

### Fetch and Print API Details (for screenshot/report)

```bash
/usr/bin/python3 src/fetch_api_details.py
```

The script prints 7 API-derived details, which satisfies the requirement of at least four.

## Submission Support (Guideline a)

For your `<groupid>.docx` or `<groupid>.pdf`, include screenshots of:

- Data pipeline outputs from dashboard
- ML pipeline comparison and best model metrics
- FastAPI docs page (`/docs`)
- API response from `/application/details` or output of `src/fetch_api_details.py`

Also include each member's qualitative and percentage contribution.

## Cloud Hosting (Website + APIs + Scheduler)

This project includes `render.yaml` for one-click Render deployment.

Services defined:

- API service (FastAPI)
- Dashboard service (Streamlit)
- Background worker (Prefect scheduler every 2 minutes)

### Deploy on Render

1. Push this repository to GitHub.
2. In Render, choose **New +** -> **Blueprint**.
3. Connect your repo; Render reads `render.yaml` and creates all services.
4. After deployment:
  - API docs URL: `https://<api-service>.onrender.com/docs`
  - Dashboard URL: `https://<dashboard-service>.onrender.com`

### Environment Variables (Optional)

- `DATASET_PATH`: custom dataset path if not using `data/credit_approval.csv`.

## Expected Folder Outputs

- `outputs/latest_run.txt`
- `outputs/runs/<run_id>/manifest.json`
- `outputs/runs/<run_id>/*.csv`
- `outputs/runs/<run_id>/charts/*.png`
- `logs/pipeline.log`
