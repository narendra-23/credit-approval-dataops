import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Default to a project-local Prefect home so this doesn't collide with (or crash against)
# whatever Prefect version/database lives in the user's global ~/.prefect. Respects an
# explicitly-exported PREFECT_HOME if the user wants to point at a shared server instead.
os.environ.setdefault("PREFECT_HOME", str(ROOT / ".prefect"))

from prefect import flow, get_run_logger
from prefect.artifacts import create_markdown_artifact

from pipeline import run_pipeline, setup_logger


FILE_LOGGER = setup_logger(ROOT / "logs" / "pipeline.log")


@flow(name="credit-dataops-flow", log_prints=True, retries=1, retry_delay_seconds=30)
def run_dataops_flow() -> dict:
    result = run_pipeline(project_root=ROOT)
    FILE_LOGGER.info("Prefect run success: %s", result)

    manifest = json.loads((Path(result["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    create_markdown_artifact(
        key="dataops-run-summary",
        markdown=(
            f"## DataOps Run Summary\n\n"
            f"- **Run ID:** `{manifest['run_id']}`\n"
            f"- **Timestamp (UTC):** {manifest['timestamp_utc']}\n"
            f"- **Records:** {manifest['records']}\n"
            f"- **Features:** {manifest['features']}\n"
            f"- **Dataset path:** `{manifest['dataset_path']}`\n"
            f"- **Output directory:** `{result['run_dir']}`\n"
        ),
        description="Latest DataOps pipeline run (ingestion, preprocessing, EDA).",
    )

    # Prefect logger improves observability in Prefect UI/Cloud.
    prefect_logger = get_run_logger()
    prefect_logger.info("Prefect flow completed with run_id=%s", result.get("run_id"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefect scheduler for credit approval DataOps pipeline")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run flow once immediately without starting the recurring Prefect schedule.",
    )
    args = parser.parse_args()

    if args.once:
        run_dataops_flow()
        return

    FILE_LOGGER.info("Starting Prefect deployment. Flow will run every 2 minutes.")

    # Serve a deployment locally with a fixed 2-minute interval.
    run_dataops_flow.serve(
        name="credit-dataops-every-2-min",
        interval=timedelta(minutes=2),
        tags=["credit-approval", "dataops"],
    )


if __name__ == "__main__":
    main()
