from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, HTTPException

APP_NAME = "Credit Approval Cloud Native API"
APP_VERSION = "1.0.0"

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"
ML_RUNS_DIR = OUTPUTS_DIR / "ml_runs"

app = FastAPI(title=APP_NAME, version=APP_VERSION, description="Built-in APIs for assignment Sub-Objective 3")


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_latest_id(pointer_name: str) -> str:
    pointer = OUTPUTS_DIR / pointer_name
    if not pointer.exists():
        raise HTTPException(status_code=404, detail=f"Missing pointer file: {pointer_name}")
    value = pointer.read_text(encoding="utf-8").strip()
    if not value:
        raise HTTPException(status_code=404, detail=f"Pointer file is empty: {pointer_name}")
    return value


def _read_model_comparison(run_id: str) -> pd.DataFrame:
    path = ML_RUNS_DIR / run_id / "model_comparison.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Missing model comparison: {path}")
    return pd.read_csv(path)


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "docs": "/docs",
        "openapi": "/openapi.json",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "timestamp_utc": datetime.now(timezone.utc).isoformat()}


@app.get("/flow")
def flow() -> Dict[str, Any]:
    return {
        "business_problem": "Binary classification for credit approval",
        "data_pipeline": [
            "ingestion",
            "preprocessing",
            "eda",
            "dataops_scheduler_every_2_minutes",
        ],
        "ml_pipeline": [
            "model_preparation",
            "train_test_split_70_30",
            "training_two_models",
            "evaluation",
            "mlops_monitoring",
        ],
    }


@app.get("/deployment")
def deployment() -> Dict[str, Any]:
    return {
        "service": APP_NAME,
        "framework": "FastAPI",
        "host": "0.0.0.0",
        "port": 8001,
        "docs_url": "/docs",
        "openapi_url": "/openapi.json",
    }


@app.get("/runs/data/latest")
def latest_data_run() -> Dict[str, Any]:
    run_id = _read_latest_id("latest_run.txt")
    manifest = _read_json(RUNS_DIR / run_id / "manifest.json")
    return {"latest_data_run": manifest}


@app.get("/runs/ml/latest")
def latest_ml_run() -> Dict[str, Any]:
    run_id = _read_latest_id("latest_ml_run.txt")
    manifest = _read_json(ML_RUNS_DIR / run_id / "manifest.json")
    comparison_df = _read_model_comparison(run_id)
    models = comparison_df.to_dict(orient="records")
    return {"latest_ml_run": manifest, "model_comparison": models}


@app.get("/application/details")
def application_details() -> Dict[str, Any]:
    data_run_id = _read_latest_id("latest_run.txt")
    ml_run_id = _read_latest_id("latest_ml_run.txt")

    data_manifest = _read_json(RUNS_DIR / data_run_id / "manifest.json")
    ml_manifest = _read_json(ML_RUNS_DIR / ml_run_id / "manifest.json")
    comparison_df = _read_model_comparison(ml_run_id)

    best_row = comparison_df.sort_values(by="f1", ascending=False).iloc[0].to_dict()

    details = {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "latest_data_run_id": data_manifest.get("run_id"),
        "latest_ml_run_id": ml_manifest.get("run_id"),
        "dataset_records": data_manifest.get("records"),
        "train_records": ml_manifest.get("train_records"),
        "test_records": ml_manifest.get("test_records"),
        "best_model": best_row.get("model"),
        "best_model_accuracy": best_row.get("accuracy"),
        "best_model_precision": best_row.get("precision"),
        "best_model_recall": best_row.get("recall"),
        "best_model_f1": best_row.get("f1"),
        "best_model_roc_auc": best_row.get("roc_auc"),
        "docs_url": "/docs",
        "openapi_url": "/openapi.json",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    return {"application_details": details}
