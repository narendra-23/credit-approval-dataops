import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# See scheduler.py for why this defaults to a project-local Prefect home.
os.environ.setdefault("PREFECT_HOME", str(ROOT / ".prefect"))

import mlflow
import mlflow.sklearn
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact

from ml_pipeline import (
    persist_ml_run_artifacts,
    setup_ml_logger,
    split_dataset,
    train_and_evaluate_models,
)
from pipeline import load_dataset, preprocess_data, resolve_dataset_path


FILE_LOGGER = setup_ml_logger(ROOT / "logs" / "ml_pipeline.log")

MLFLOW_DB_PATH = ROOT / "outputs" / "mlflow.db"
MLFLOW_ARTIFACT_DIR = ROOT / "outputs" / "mlflow_artifacts"
MLFLOW_EXPERIMENT_NAME = "credit-approval-mlops"
MLFLOW_REGISTERED_MODEL_NAME = "credit-approval-model"


def configure_mlflow() -> None:
    MLFLOW_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH}")

    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        client.create_experiment(MLFLOW_EXPERIMENT_NAME, artifact_location=MLFLOW_ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


@task(name="load-dataset")
def load_dataset_task():
    csv_path = resolve_dataset_path(ROOT)
    raw_df = load_dataset(csv_path, FILE_LOGGER)
    return raw_df, csv_path


@task(name="clean-dataset")
def clean_dataset_task(raw_df):
    processed_df, _ = preprocess_data(raw_df, FILE_LOGGER)
    return processed_df


@task(name="train-model")
def train_model_task(processed_df):
    X_train, X_test, y_train, y_test, categorical_columns = split_dataset(processed_df)
    models, comparison_df = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, categorical_columns, FILE_LOGGER
    )
    return models, comparison_df, X_train, X_test


@task(name="log-to-mlflow")
def log_to_mlflow_task(models, comparison_df):
    configure_mlflow()

    logger = get_run_logger()
    mlflow_run_ids = {}

    for _, row in comparison_df.iterrows():
        model_name = row["model"]
        model = models[model_name]

        with mlflow.start_run(run_name=model_name) as run:
            clf_params = model.named_steps["clf"].get_params()
            loggable_params = {
                key: value
                for key, value in clf_params.items()
                if value is None or isinstance(value, (str, int, float, bool))
            }
            mlflow.log_params(loggable_params)
            mlflow.log_metrics(
                {metric: float(row[metric]) for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
            )
            mlflow.sklearn.log_model(model, artifact_path="model")

            mlflow_run_ids[model_name] = run.info.run_id
            logger.info("Logged model=%s to MLflow run_id=%s", model_name, run.info.run_id)

    return mlflow_run_ids


@task(name="register-best-model")
def register_best_model_task(comparison_df, mlflow_run_ids):
    best_row = comparison_df.iloc[0]
    best_model_name = best_row["model"]
    best_run_id = mlflow_run_ids[best_model_name]
    model_uri = f"runs:/{best_run_id}/model"

    result = mlflow.register_model(model_uri=model_uri, name=MLFLOW_REGISTERED_MODEL_NAME)

    logger = get_run_logger()
    logger.info(
        "Registered best model=%s as %s version=%s",
        best_model_name,
        MLFLOW_REGISTERED_MODEL_NAME,
        result.version,
    )
    return {"name": MLFLOW_REGISTERED_MODEL_NAME, "version": result.version, "model": best_model_name}


@flow(name="credit-mlops-flow", log_prints=True, retries=1, retry_delay_seconds=30)
def run_mlops_flow() -> dict:
    raw_df, csv_path = load_dataset_task()
    processed_df = clean_dataset_task(raw_df)
    models, comparison_df, X_train, X_test = train_model_task(processed_df)

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    persist_result = persist_ml_run_artifacts(
        ROOT, run_id, csv_path, raw_df, X_train, X_test, models, comparison_df, FILE_LOGGER
    )

    mlflow_run_ids = log_to_mlflow_task(models, comparison_df)
    registration = register_best_model_task(comparison_df, mlflow_run_ids)

    result = {**persist_result, "mlflow_registered_model": registration}
    FILE_LOGGER.info("Prefect ML run success: %s", result)

    comparison_table = "\n".join(
        f"| {row['model']} | {row['accuracy']:.4f} | {row['precision']:.4f} | "
        f"{row['recall']:.4f} | {row['f1']:.4f} | {row['roc_auc']:.4f} |"
        for _, row in comparison_df.iterrows()
    )
    create_markdown_artifact(
        key="mlops-run-summary",
        markdown=(
            f"## MLOps Run Summary\n\n"
            f"- **Run ID:** `{result['run_id']}`\n"
            f"- **Best model:** {result['best_model']}\n"
            f"- **Registered as:** `{registration['name']}` version {registration['version']}\n"
            f"- **Output directory:** `{result['run_dir']}`\n\n"
            f"| model | accuracy | precision | recall | f1 | roc_auc |\n"
            f"| --- | --- | --- | --- | --- | --- |\n"
            f"{comparison_table}\n"
        ),
        description="Latest ML pipeline run (training, evaluation, MLflow logging + registration).",
    )

    prefect_logger = get_run_logger()
    prefect_logger.info(
        "Prefect ML flow completed with run_id=%s best_model=%s registered_version=%s",
        result.get("run_id"),
        result.get("best_model"),
        registration["version"],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefect scheduler for credit approval ML pipeline")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run flow once immediately without starting the recurring Prefect schedule.",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=10,
        help="Recurring schedule interval in minutes (default: 10).",
    )
    args = parser.parse_args()

    if args.once:
        run_mlops_flow()
        return

    FILE_LOGGER.info(
        "Starting Prefect deployment. ML flow will run every %s minutes.", args.interval_minutes
    )

    run_mlops_flow.serve(
        name=f"credit-mlops-every-{args.interval_minutes}-min",
        interval=timedelta(minutes=args.interval_minutes),
        tags=["credit-approval", "mlops"],
    )


if __name__ == "__main__":
    main()
