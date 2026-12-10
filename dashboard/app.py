"""Streamlit dashboard for model health, drift reports and Kafka predictions."""

import json
import os
from pathlib import Path

from confluent_kafka import KafkaException
import httpx
import pandas as pd
import streamlit as st

from dashboard.kafka_snapshot import read_recent

API = os.environ.get("FRAUDGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")
BROKER = os.environ.get("FRAUDGUARD_KAFKA_SERVERS", "localhost:9092")
REPORTS = Path(os.environ.get("FRAUDGUARD_REPORTS_DIR", "reports/drift_monitoring"))


def load_model():
    response = httpx.get(f"{API}/model", timeout=3)
    response.raise_for_status()
    return response.json()


def render_monitoring():
    reports = sorted(
        (path.parent for path in REPORTS.glob("*/run_manifest.json")
         if (path.parent / "windows.csv").is_file() and (path.parent / "alerts.csv").is_file()),
        reverse=True,
    )
    if not reports:
        st.info("No monitoring reports found. Generate a Phase 7 run to see drift and performance.")
        return

    selected = st.selectbox("Monitoring run", reports, format_func=lambda path: path.name)
    manifest = json.loads((selected / "run_manifest.json").read_text())
    windows = pd.read_csv(selected / "windows.csv")
    alerts = pd.read_csv(selected / "alerts.csv")
    st.caption(f"Model: {manifest['model']} · Replay cutoff: step {manifest['as_of_step']}")
    columns = st.columns(4)
    columns[0].metric("Transactions", f"{windows['rows'].sum():,}")
    columns[1].metric("Windows", len(windows))
    columns[2].metric("Labels available", int(windows["label_status"].eq("available").sum()))
    columns[3].metric("Monitoring alerts", len(alerts))
    if windows.empty:
        st.info("There are no observed windows for this run.")
        return

    charts = st.columns(2)
    series = windows.set_index("end_step")
    charts[0].subheader("Fraud-score drift")
    charts[0].line_chart(series[["score_psi"]].dropna(how="all"), height=220)
    charts[1].subheader("Labeled performance")
    metrics = series[["precision", "recall"]].dropna(how="all")
    if metrics.empty:
        charts[1].info("Precision and recall appear when labels mature.")
    else:
        charts[1].line_chart(metrics, height=220)
    st.subheader("Drift alerts")
    if alerts.empty:
        st.success("No drift or recall-drop alerts in this run.")
    else:
        st.dataframe(alerts, hide_index=True)
    with st.expander("Window details"):
        st.dataframe(windows, hide_index=True)


def render_predictions():
    st.caption("Read the latest events delivered to fraudguard.predictions.")
    if st.button("Refresh Kafka predictions"):
        try:
            st.session_state["predictions"] = read_recent(BROKER, "fraudguard.predictions")
        except (KafkaException, RuntimeError, ValueError) as error:
            st.error(f"Kafka snapshot unavailable: {error}")
    predictions = st.session_state.get("predictions")
    if predictions:
        rows = pd.DataFrame(predictions)
        columns = ["transaction_id", "step", "fraud_score", "threshold", "alert", "model"]
        st.dataframe(rows.reindex(columns=columns), hide_index=True)
    elif predictions == []:
        st.info("No predictions yet. Start the worker and replay a batch.")


def render_inference():
    try:
        model = load_model()
    except (httpx.HTTPError, ValueError) as error:
        st.warning(f"Scoring API unavailable: {error}")
        return

    columns = st.columns(2)
    columns[0].metric("Active model", model["name"])
    columns[1].metric("Decision threshold", f"{model['threshold']:.4f}")
    st.caption(f"Model fingerprint: {model['sha256'][:12]}")
    example = {"transaction_id": "manual-review", "features": dict.fromkeys(model["features"])}
    with st.form("score"):
        raw = st.text_area(
            "Engineered transaction JSON", json.dumps(example, indent=2),
            height=240, help="Replace placeholders with values from your feature pipeline.",
        )
        submitted = st.form_submit_button("Score transaction")
    if submitted:
        try:
            response = httpx.post(f"{API}/predict", json=json.loads(raw), timeout=5)
            if response.status_code == 422:
                st.error("The transaction does not match the model's feature contract.")
                st.json(response.json()["detail"])
                return
            response.raise_for_status()
            result = response.json()
            st.metric("Fraud score", f"{result['fraud_score']:.6f}")
            if result["alert"]:
                st.warning("Fraud alert")
            else:
                st.success("Below the alert threshold")
        except (httpx.HTTPError, ValueError) as error:
            st.error(f"Unable to score transaction: {error}")


def main():
    st.set_page_config(page_title="FraudGuard AI", layout="wide")
    st.title("FraudGuard AI")
    page = st.segmented_control(
        "View", ["Monitoring", "Kafka predictions", "Score a transaction"], default="Monitoring",
    )
    if page == "Monitoring":
        render_monitoring()
    elif page == "Kafka predictions":
        render_predictions()
    elif page == "Score a transaction":
        render_inference()


if __name__ == "__main__":
    main()
