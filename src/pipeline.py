from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# UCI Credit Approval dataset columns (A1..A16) with readable aliases.
COLUMN_NAMES = [
    "gender",
    "age",
    "debt",
    "married",
    "bank_customer",
    "education_level",
    "ethnicity",
    "years_employed",
    "prior_default",
    "employed",
    "credit_score",
    "drivers_license",
    "citizen",
    "zip_code",
    "income",
    "approved",
]

NUMERIC_COLUMNS = ["age", "debt", "years_employed", "credit_score", "zip_code", "income"]
TARGET_COLUMN = "approved"


def resolve_dataset_path(project_root: Path) -> Path:
    env_path = os.getenv("DATASET_PATH")
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if candidate.exists():
            return candidate

    # Preferred cloud-friendly location inside the repository.
    local_data = project_root / "data" / "credit_approval.csv"
    if local_data.exists():
        return local_data

    # Backward-compatible fallback for previous local setup.
    legacy = project_root.parent / "credit_approval.csv"
    if legacy.exists():
        return legacy

    raise FileNotFoundError(
        "credit_approval.csv not found. Set DATASET_PATH or place file at data/credit_approval.csv"
    )


def setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("credit_dataops")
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


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    confusion_matrix = pd.crosstab(x, y)
    if confusion_matrix.empty:
        return np.nan

    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    if n == 0:
        return np.nan

    r, k = confusion_matrix.shape
    return np.sqrt(chi2 / (n * (min(k - 1, r - 1) if min(k - 1, r - 1) > 0 else 1)))


def load_dataset(csv_path: Path, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Data Ingestion: reading dataset from %s", csv_path)

    # Some copies of this dataset store each row as a quoted comma-separated string.
    raw = pd.read_csv(csv_path, header=None, dtype=str, na_values=["?"])
    if raw.shape[1] == 1:
        parsed = raw.iloc[:, 0].astype(str).str.strip().str.strip('"').str.split(",", expand=True)
        if parsed.shape[1] != len(COLUMN_NAMES):
            raise ValueError(
                f"Expected {len(COLUMN_NAMES)} columns after parsing, got {parsed.shape[1]}"
            )
        parsed.columns = COLUMN_NAMES
        df = parsed
    else:
        raw.columns = COLUMN_NAMES
        df = raw

    df = df.replace("?", np.nan)
    logger.info("Data Ingestion: dataset shape=%s", df.shape)
    return df


def preprocess_data(df: pd.DataFrame, logger: logging.Logger) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    logger.info("Data Pre-processing: starting")

    data = df.copy()

    data[TARGET_COLUMN] = data[TARGET_COLUMN].map({"+": 1, "-": 0})

    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    summary_stats = data[NUMERIC_COLUMNS].describe().T
    missing_values = data.isnull().sum().to_frame("missing_count")
    dtypes_df = pd.DataFrame(data.dtypes, columns=["dtype"])  # noqa: PD901

    num_imputer = SimpleImputer(strategy="median")
    data[NUMERIC_COLUMNS] = num_imputer.fit_transform(data[NUMERIC_COLUMNS])

    cat_columns = [c for c in data.columns if c not in NUMERIC_COLUMNS + [TARGET_COLUMN]]
    for col in cat_columns:
        mode_val = data[col].mode(dropna=True)
        fill_value = mode_val.iloc[0] if not mode_val.empty else "missing"
        data[col] = data[col].fillna(fill_value)

    scaler = MinMaxScaler()
    data[NUMERIC_COLUMNS] = scaler.fit_transform(data[NUMERIC_COLUMNS])

    logger.info("Data Pre-processing: completed")

    artifacts = {
        "summary_stats": summary_stats,
        "missing_values": missing_values,
        "dtypes": dtypes_df,
        "preprocessed_preview": data.head(20),
    }
    return data, artifacts


def eda_analysis(data: pd.DataFrame, run_dir: Path, logger: logging.Logger) -> Dict[str, pd.DataFrame]:
    logger.info("EDA: starting")

    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    numeric_corr = data[NUMERIC_COLUMNS + [TARGET_COLUMN]].corr(numeric_only=True)

    cat_columns = [c for c in data.columns if c not in NUMERIC_COLUMNS + [TARGET_COLUMN]]
    cat_target_assoc = []
    for col in cat_columns:
        cat_target_assoc.append(
            {
                "feature": col,
                "cramers_v_with_target": cramers_v(data[col], data[TARGET_COLUMN]),
            }
        )
    cat_target_assoc_df = pd.DataFrame(cat_target_assoc).sort_values(
        by="cramers_v_with_target", ascending=False
    )

    # Binning example on age.
    binned_data = data.copy()
    binned_data["age_bin"] = pd.cut(
        binned_data["age"],
        bins=[-0.01, 0.2, 0.4, 0.6, 0.8, 1.01],
        labels=["very_low", "low", "mid", "high", "very_high"],
    )

    model_df = data.copy()
    X = model_df.drop(columns=[TARGET_COLUMN])
    y = model_df[TARGET_COLUMN]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [c for c in X.columns if c not in NUMERIC_COLUMNS],
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=250, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics_df = pd.DataFrame(
        {
            "metric": ["accuracy", "precision", "recall", "f1"],
            "value": [
                accuracy_score(y_test, y_pred),
                precision_score(y_test, y_pred, zero_division=0),
                recall_score(y_test, y_pred, zero_division=0),
                f1_score(y_test, y_pred, zero_division=0),
            ],
        }
    )

    ohe: OneHotEncoder = model.named_steps["preprocessor"].named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out([c for c in X.columns if c not in NUMERIC_COLUMNS]))
    all_feature_names = NUMERIC_COLUMNS + cat_feature_names

    importances = model.named_steps["clf"].feature_importances_
    feature_importance_df = (
        pd.DataFrame({"feature": all_feature_names, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .head(20)
    )

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    data[TARGET_COLUMN].value_counts().sort_index().plot(kind="bar")
    plt.title("Target Distribution (Approved)")
    plt.xlabel("approved")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(charts_dir / "univariate_target_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(data["age"], kde=True, bins=20)
    plt.title("Age Distribution (Normalized)")
    plt.tight_layout()
    plt.savefig(charts_dir / "univariate_age_histogram.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_corr, annot=True, cmap="Blues", fmt=".2f")
    plt.title("Numeric Correlation Matrix")
    plt.tight_layout()
    plt.savefig(charts_dir / "bivariate_numeric_correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.boxplot(x=TARGET_COLUMN, y="age", data=data)
    plt.title("Age by Approval Class")
    plt.tight_layout()
    plt.savefig(charts_dir / "bivariate_age_vs_target_boxplot.png", dpi=150)
    plt.close()

    logger.info("EDA: completed")

    artifacts = {
        "numeric_correlation": numeric_corr,
        "categorical_target_association": cat_target_assoc_df,
        "binned_preview": binned_data[["age", "age_bin", TARGET_COLUMN]].head(30),
        "feature_importance": feature_importance_df,
        "ml_metrics": metrics_df,
    }
    return artifacts


def save_artifacts(run_dir: Path, artifacts: Dict[str, pd.DataFrame], logger: logging.Logger) -> None:
    for name, table in artifacts.items():
        output_file = run_dir / f"{name}.csv"
        table.to_csv(output_file, index=True)
        logger.info("Saved artifact: %s", output_file)


def write_run_manifest(run_dir: Path, metadata: Dict[str, str], logger: logging.Logger) -> None:
    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved run manifest: %s", manifest_path)


def run_pipeline(project_root: Path | None = None) -> Dict[str, str]:
    root = project_root or Path(__file__).resolve().parents[1]
    csv_path = resolve_dataset_path(root)

    logs_dir = root / "logs"
    outputs_dir = root / "outputs"
    runs_dir = outputs_dir / "runs"

    logs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(logs_dir / "pipeline.log")

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("DataOps run started | run_id=%s", run_id)

    raw_df = load_dataset(csv_path, logger)
    preprocessed_df, preprocess_artifacts = preprocess_data(raw_df, logger)
    eda_artifacts = eda_analysis(preprocessed_df, run_dir, logger)

    save_artifacts(run_dir, preprocess_artifacts, logger)
    save_artifacts(run_dir, eda_artifacts, logger)

    metadata = {
        "run_id": run_id,
        "timestamp_utc": datetime.utcnow().isoformat(),
        "dataset_path": str(csv_path),
        "records": str(len(raw_df)),
        "features": str(raw_df.shape[1] - 1),
    }
    write_run_manifest(run_dir, metadata, logger)

    latest_run_pointer = outputs_dir / "latest_run.txt"
    latest_run_pointer.write_text(run_id, encoding="utf-8")

    logger.info("DataOps run completed | run_id=%s", run_id)

    return {"run_id": run_id, "run_dir": str(run_dir)}


if __name__ == "__main__":
    result = run_pipeline()
    print(result)
