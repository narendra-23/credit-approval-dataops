import argparse
from datetime import timedelta
from pathlib import Path

from prefect import flow, get_run_logger

from pipeline import run_pipeline, setup_logger


ROOT = Path(__file__).resolve().parents[1]
FILE_LOGGER = setup_logger(ROOT / "logs" / "pipeline.log")


@flow(name="credit-dataops-flow", log_prints=True, retries=1, retry_delay_seconds=30)
def run_dataops_flow() -> dict:
    result = run_pipeline(project_root=ROOT)
    FILE_LOGGER.info("Prefect run success: %s", result)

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
