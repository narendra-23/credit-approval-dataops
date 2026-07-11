from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from pipeline import NUMERIC_COLUMNS, TARGET_COLUMN, load_dataset, preprocess_data, resolve_dataset_path


def setup_ml_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("credit_mlops")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    return logger


def build_models(categorical_columns: List[str]) -> Dict[str, Pipeline]:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
        ]
    )

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced"),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
                ),
            ]
        ),
    }
    return models


def compute_metrics(y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def split_dataset(processed_df: pd.DataFrame):
    X = processed_df.drop(columns=[TARGET_COLUMN])
    y = processed_df[TARGET_COLUMN]
    categorical_columns = [c for c in X.columns if c not in NUMERIC_COLUMNS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, categorical_columns


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    categorical_columns: List[str],
    logger: logging.Logger,
):
    logger.info(
        "Train/test split complete | train_shape=%s test_shape=%s",
        X_train.shape,
        X_test.shape,
    )

    models = build_models(categorical_columns)
    rows = []

    for model_name, model in models.items():
        logger.info("Training model=%s", model_name)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)
        rows.append({"model": model_name, **metrics})

    comparison_df = pd.DataFrame(rows).sort_values(by="f1", ascending=False).reset_index(drop=True)
    return models, comparison_df


def persist_ml_run_artifacts(
    root: Path,
    run_id: str,
    csv_path: Path,
    raw_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    models: Dict[str, Pipeline],
    comparison_df: pd.DataFrame,
    logger: logging.Logger,
) -> Dict[str, str]:
    outputs_dir = root / "outputs"
    runs_dir = outputs_dir / "ml_runs"
    models_dir = outputs_dir / "models"
    run_dir = runs_dir / run_id

    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        model_path = models_dir / f"{run_id}_{model_name}.joblib"
        joblib.dump(model, model_path)
        logger.info("Saved model=%s at %s", model_name, model_path)

    comparison_df.to_csv(run_dir / "model_comparison.csv", index=False)

    best_model_row = comparison_df.iloc[0]
    best_model_df = pd.DataFrame([best_model_row])
    best_model_df.to_csv(run_dir / "best_model_metrics.csv", index=False)

    monitoring_history_path = outputs_dir / "ml_monitoring_history.csv"
    monitoring_records = comparison_df.copy()
    monitoring_records.insert(0, "run_id", run_id)
    monitoring_records.insert(1, "timestamp_utc", datetime.utcnow().isoformat())

    if monitoring_history_path.exists():
        old_history = pd.read_csv(monitoring_history_path)
        monitoring_records = pd.concat([old_history, monitoring_records], ignore_index=True)

    monitoring_records.to_csv(monitoring_history_path, index=False)

    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.utcnow().isoformat(),
        "dataset_path": str(csv_path),
        "records": str(len(raw_df)),
        "train_records": str(len(X_train)),
        "test_records": str(len(X_test)),
        "best_model": str(best_model_row["model"]),
    }

    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    (outputs_dir / "latest_ml_run.txt").write_text(run_id, encoding="utf-8")

    logger.info("ML run completed | run_id=%s | best_model=%s", run_id, best_model_row["model"])

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "best_model": str(best_model_row["model"]),
    }


def run_ml_pipeline(project_root: Path | None = None) -> Dict[str, str]:
    root = project_root or Path(__file__).resolve().parents[1]
    csv_path = resolve_dataset_path(root)

    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_ml_logger(logs_dir / "ml_pipeline.log")

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    logger.info("ML run started | run_id=%s", run_id)

    raw_df = load_dataset(csv_path, logger)
    processed_df, _ = preprocess_data(raw_df, logger)

    X_train, X_test, y_train, y_test, categorical_columns = split_dataset(processed_df)
    models, comparison_df = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, categorical_columns, logger
    )

    return persist_ml_run_artifacts(
        root, run_id, csv_path, raw_df, X_train, X_test, models, comparison_df, logger
    )


if __name__ == "__main__":
    result = run_ml_pipeline()
    print(result)
