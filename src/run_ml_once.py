from pathlib import Path

from ml_pipeline import run_ml_pipeline


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = run_ml_pipeline(project_root=root)
    print(f"ML pipeline run completed: {result}")
