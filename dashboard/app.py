from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Approval DataOps Dashboard", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"
ML_RUNS_DIR = OUTPUTS_DIR / "ml_runs"
LOG_FILE = ROOT / "logs" / "pipeline.log"
ML_LOG_FILE = ROOT / "logs" / "ml_pipeline.log"


def read_latest_run_id() -> str | None:
    pointer = OUTPUTS_DIR / "latest_run.txt"
    if pointer.exists():
        return pointer.read_text(encoding="utf-8").strip()
    return None


def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def read_latest_ml_run_id() -> str | None:
    pointer = OUTPUTS_DIR / "latest_ml_run.txt"
    if pointer.exists():
        return pointer.read_text(encoding="utf-8").strip()
    return None


st.title("Credit Approval DataOps Dashboard")
st.caption("Automated preprocessing + EDA runs every 2 minutes")

latest_run = read_latest_run_id()
if latest_run is None:
    st.warning("No pipeline run detected yet. Run src/run_once.py or start src/scheduler.py")
    st.stop()

run_dir = RUNS_DIR / latest_run
manifest_path = run_dir / "manifest.json"

col1, col2, col3, col4 = st.columns(4)
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    col1.metric("Run ID", manifest.get("run_id", "n/a"))
    col2.metric("Records", manifest.get("records", "n/a"))
    col3.metric("Features", manifest.get("features", "n/a"))
    col4.metric("Timestamp (UTC)", manifest.get("timestamp_utc", "n/a"))
else:
    st.warning("Manifest is missing for latest run")

st.subheader("Preprocessing Outputs")
summary_df = read_csv_safe(run_dir / "summary_stats.csv")
missing_df = read_csv_safe(run_dir / "missing_values.csv")
dtypes_df = read_csv_safe(run_dir / "dtypes.csv")

if not summary_df.empty:
    st.write("Summary statistics")
    st.dataframe(summary_df, use_container_width=True)
if not missing_df.empty:
    st.write("Missing values")
    st.dataframe(missing_df, use_container_width=True)
if not dtypes_df.empty:
    st.write("Data types")
    st.dataframe(dtypes_df, use_container_width=True)

st.subheader("EDA Outputs")
metrics_df = read_csv_safe(run_dir / "ml_metrics.csv")
feat_df = read_csv_safe(run_dir / "feature_importance.csv")
cat_assoc_df = read_csv_safe(run_dir / "categorical_target_association.csv")

c1, c2 = st.columns(2)
with c1:
    if not metrics_df.empty:
        st.write("Model metrics")
        st.dataframe(metrics_df, use_container_width=True)
with c2:
    if not feat_df.empty:
        st.write("Top feature importance")
        st.dataframe(feat_df, use_container_width=True)

if not cat_assoc_df.empty:
    st.write("Categorical association with target (Cramer's V)")
    st.dataframe(cat_assoc_df, use_container_width=True)

st.subheader("Charts")
chart_paths = [
    run_dir / "charts" / "univariate_target_distribution.png",
    run_dir / "charts" / "univariate_age_histogram.png",
    run_dir / "charts" / "bivariate_numeric_correlation_heatmap.png",
    run_dir / "charts" / "bivariate_age_vs_target_boxplot.png",
]
for chart in chart_paths:
    if chart.exists():
        st.image(str(chart), caption=chart.name, use_column_width=True)

st.subheader("Pipeline Logs")
if LOG_FILE.exists():
    lines = LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
    tail = "\n".join(lines[-200:])
    st.text_area("Recent logs", value=tail, height=280)
else:
    st.info("No logs found yet")

st.divider()
st.header("Machine Learning Pipeline (Sub-Objective 2)")

latest_ml_run = read_latest_ml_run_id()
if latest_ml_run is None:
    st.warning("No ML run detected yet. Run src/run_ml_once.py")
else:
    ml_run_dir = ML_RUNS_DIR / latest_ml_run
    ml_manifest_path = ml_run_dir / "manifest.json"

    m1, m2, m3, m4 = st.columns(4)
    if ml_manifest_path.exists():
        ml_manifest = json.loads(ml_manifest_path.read_text(encoding="utf-8"))
        m1.metric("ML Run ID", ml_manifest.get("run_id", "n/a"))
        m2.metric("Best Model", ml_manifest.get("best_model", "n/a"))
        m3.metric("Train Records", ml_manifest.get("train_records", "n/a"))
        m4.metric("Test Records", ml_manifest.get("test_records", "n/a"))

    comparison_df = read_csv_safe(ml_run_dir / "model_comparison.csv")
    best_df = read_csv_safe(ml_run_dir / "best_model_metrics.csv")
    history_df = read_csv_safe(OUTPUTS_DIR / "ml_monitoring_history.csv")

    if not comparison_df.empty:
        st.subheader("Model Comparison (Two Algorithms)")
        st.dataframe(comparison_df, use_container_width=True)

    if not best_df.empty:
        st.subheader("Best Model Metrics")
        st.dataframe(best_df, use_container_width=True)

    if not history_df.empty:
        st.subheader("MLOps Monitoring History")
        st.dataframe(history_df.tail(20), use_container_width=True)

st.subheader("ML Pipeline Logs")
if ML_LOG_FILE.exists():
    ml_lines = ML_LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
    ml_tail = "\n".join(ml_lines[-200:])
    st.text_area("Recent ML logs", value=ml_tail, height=280)
else:
    st.info("No ML logs found yet")
