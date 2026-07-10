from pathlib import Path

from pipeline import run_pipeline


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = run_pipeline(project_root=root)
    print(f"Pipeline run completed: {result}")
