from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any

import pandas as pd
import requests
import streamlit as st

from app.services.weight_adjustment import (
    initialize_metric_weights,
    rebalance_metric_weights,
)


st.set_page_config(page_title="MCDM CSV Ranker", layout="wide")
st.title("CSV MCDM Ranker + Explainability + Chat")
st.caption(
    "Run multi-criteria ranking, store sessions, reopen previous runs, generate SHAP explanations, and chat with results."
)


def _safe_json(response: requests.Response) -> dict[str, Any]:
    try:
        return response.json()
    except ValueError:
        return {"detail": response.text}


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        return weights
    return {key: round(value / total, 4) for key, value in weights.items()}


def _slider_key(metric: str) -> str:
    return f"metric_weight_slider::{metric}"


def _sync_weight_state(metrics: list[str]) -> None:
    active_metrics = st.session_state.get("active_weight_metrics", [])
    existing = st.session_state.get("metric_slider_weights", {})

    if active_metrics == metrics and all(_slider_key(metric) in st.session_state for metric in metrics):
        return

    initialized = initialize_metric_weights(metrics, existing_weights=existing, total=100)
    st.session_state["active_weight_metrics"] = metrics
    st.session_state["metric_slider_weights"] = initialized.copy()
    st.session_state["metric_weights_prev"] = initialized.copy()
    st.session_state["locked_weight_metrics"] = [
        metric
        for metric in st.session_state.get("locked_weight_metrics", [])
        if metric in metrics
    ]

    for metric, value in initialized.items():
        st.session_state[_slider_key(metric)] = int(value)


def _on_weight_slider_change(metric: str) -> None:
    metrics = st.session_state.get("active_weight_metrics", [])
    if metric not in metrics:
        return

    previous = st.session_state.get("metric_weights_prev", {})
    locked_metrics = set(st.session_state.get("locked_weight_metrics", []))
    new_value = st.session_state.get(_slider_key(metric), 0)
    updated = rebalance_metric_weights(
        metrics=metrics,
        previous_weights=previous,
        changed_metric=metric,
        new_value=float(new_value),
        locked_metrics=locked_metrics,
        total=100,
    )

    st.session_state["metric_slider_weights"] = updated.copy()
    st.session_state["metric_weights_prev"] = updated.copy()
    st.session_state["locked_weight_metrics"] = sorted(locked_metrics | {metric})

    for name, value in updated.items():
        st.session_state[_slider_key(name)] = int(value)


def _reset_weight_sliders() -> None:
    metrics = st.session_state.get("active_weight_metrics", [])
    initialized = initialize_metric_weights(metrics, total=100)
    st.session_state["metric_slider_weights"] = initialized.copy()
    st.session_state["metric_weights_prev"] = initialized.copy()
    st.session_state["locked_weight_metrics"] = []
    for metric, value in initialized.items():
        st.session_state[_slider_key(metric)] = int(value)


def _fetch_previous_sessions(base_url: str, limit: int = 30) -> list[dict[str, Any]]:
    response = requests.get(
        f"{base_url.rstrip('/')}/sessions",
        params={"limit": limit},
        timeout=60,
    )
    if response.status_code != 200:
        return []
    return response.json()


def _format_session_label(item: dict[str, Any]) -> str:
    created_at = item.get("created_at")
    if created_at is None:
        created_text = "unknown-time"
    else:
        created_text = datetime.fromtimestamp(float(created_at)).strftime("%Y-%m-%d %H:%M:%S")

    top_entity = item.get("top_entity_id") or "n/a"
    method = item.get("method", "?")
    row_count = item.get("row_count", 0)
    return f"{created_text} | {method} | rows={row_count} | top={top_entity} | {item['session_id']}"


with st.sidebar:
    st.subheader("Backend")
    backend_url = st.text_input("FastAPI base URL", value="http://127.0.0.1:8000")
    st.markdown("Run backend with `python3 -m uvicorn app.main:app --reload`")
    st.markdown("Optional LLM mode: set `REPLICATE_API_TOKEN` and `REPLICATE_MODEL` on backend.")

    if st.button("Refresh Previous Runs") or "session_list" not in st.session_state:
        st.session_state["session_list"] = _fetch_previous_sessions(backend_url, limit=30)

    session_list: list[dict[str, Any]] = st.session_state.get("session_list", [])
    st.markdown("### Previous Runs")

    if session_list:
        labels = [_format_session_label(item) for item in session_list]
        selected_label = st.selectbox("Choose a previous run", options=labels)
        selected_idx = labels.index(selected_label)
        selected_session_id = session_list[selected_idx]["session_id"]

        if st.button("Load Selected Run"):
            detail_resp = requests.get(
                f"{backend_url.rstrip('/')}/sessions/{selected_session_id}",
                params={"top_k": 500},
                timeout=90,
            )
            detail_body = _safe_json(detail_resp)
            if detail_resp.status_code != 200:
                st.error("Failed to load selected run")
                st.json(detail_body)
            else:
                st.session_state["ranking_response"] = {
                    "session_id": detail_body["session_id"],
                    "method": detail_body["method"],
                    "results": detail_body["results"],
                    "diagnostics": detail_body["diagnostics"],
                }
                st.session_state["session_id"] = detail_body["session_id"]
                st.session_state["chat_history"] = detail_body.get("chat_history", [])
                st.success("Previous run loaded")
    else:
        st.caption("No stored sessions found.")

uploaded_file = st.file_uploader("Upload CSV to run a new ranking", type=["csv"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        st.error("Uploaded file is empty.")
        st.stop()

    try:
        local_df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to parse CSV locally: {exc}")
        st.stop()

    if local_df.empty:
        st.error("CSV has no data rows.")
        st.stop()

    if st.button("Analyze CSV", type="primary") or "analysis" not in st.session_state:
        analyze_resp = requests.post(
            f"{backend_url.rstrip('/')}/analyze",
            files={"file": (uploaded_file.name, file_bytes, "text/csv")},
            timeout=120,
        )
        analyze_body = _safe_json(analyze_resp)
        if analyze_resp.status_code != 200:
            st.error("Analyze failed")
            st.json(analyze_body)
            st.stop()
        st.session_state["analysis"] = analyze_body

    analysis = st.session_state["analysis"]
    all_columns = analysis["columns"]
    inferred_numeric = analysis["inferred_numeric_columns"]
    inferred_categorical = analysis["inferred_categorical_columns"]

    st.subheader("Detected Schema")
    a, b, c = st.columns(3)
    a.metric("Rows", analysis["row_count"])
    b.metric("Columns", analysis["column_count"])
    c.metric("Suggested ID", analysis.get("suggested_id_column") or "row_index")

    with st.expander("Show inferred columns", expanded=True):
        st.write("Numeric", inferred_numeric)
        st.write("Categorical", inferred_categorical)

    st.subheader("Ranking Setup")
    method = st.selectbox("MCDM method", options=["topsis", "wsm"], index=0)
    categorical_mode = st.selectbox("Categorical handling", options=["drop", "mapped"], index=0)

    id_options = ["(auto)"] + all_columns
    id_choice = st.selectbox("ID column", options=id_options, index=0)
    id_column = None if id_choice == "(auto)" else id_choice

    top_k = st.number_input("Top K results", min_value=1, value=min(20, int(analysis["row_count"])), step=1)

    dedupe_by_entity_id = st.checkbox(
        "Deduplicate by entity_id (keep best-ranked only)",
        value=True,
    )

    dropped_columns = st.multiselect("Drop columns", options=all_columns)

    available_numeric = [col for col in inferred_numeric if col not in dropped_columns]
    available_categorical = [col for col in inferred_categorical if col not in dropped_columns]

    numeric_criteria = st.multiselect(
        "Numeric criteria",
        options=available_numeric,
        default=available_numeric[: min(3, len(available_numeric))],
    )

    categorical_criteria: list[str] = []
    if categorical_mode == "mapped":
        categorical_criteria = st.multiselect(
            "Categorical criteria",
            options=available_categorical,
            default=available_categorical[:1],
        )

    weight_metrics = numeric_criteria + categorical_criteria
    _sync_weight_state(weight_metrics)

    st.markdown("### User-specific Weights")
    st.caption("All selected metrics always sum to 100%. Sliders you move stay fixed, and the untouched ones rebalance automatically.")
    st.button("Reset Weights to Equal", on_click=_reset_weight_sliders, disabled=not weight_metrics)

    weight_columns = st.columns(2) if len(weight_metrics) > 1 else [st]
    for idx, metric in enumerate(weight_metrics):
        container = weight_columns[idx % len(weight_columns)]
        with container:
            st.slider(
                f"{metric} (%)",
                min_value=0,
                max_value=100,
                step=1,
                key=_slider_key(metric),
                on_change=_on_weight_slider_change,
                args=(metric,),
            )

    slider_weights = {
        metric: int(st.session_state.get(_slider_key(metric), 0))
        for metric in weight_metrics
    }
    st.session_state["metric_slider_weights"] = slider_weights.copy()
    st.session_state["metric_weights_prev"] = slider_weights.copy()

    user_numeric_weights = {
        metric: round(slider_weights[metric] / 100, 4)
        for metric in numeric_criteria
    }
    user_categorical_weights = {
        metric: round(slider_weights[metric] / 100, 4)
        for metric in categorical_criteria
    }

    st.caption(f"Current normalized weights: {_normalize_weights({**user_numeric_weights, **user_categorical_weights})}")

    st.markdown("### Criterion Directions")
    directions: dict[str, str] = {}
    for column in numeric_criteria + categorical_criteria:
        default_direction = (
            "cost"
            if any(token in column.lower() for token in ["cost", "time", "churn", "risk", "latency"])
            else "benefit"
        )
        directions[column] = st.selectbox(
            f"Direction: {column}",
            options=["benefit", "cost"],
            index=0 if default_direction == "benefit" else 1,
            key=f"direction_{column}",
        )

    categorical_mappings: dict[str, dict[str, float]] = {}
    if categorical_mode == "mapped" and categorical_criteria:
        st.markdown("### Categorical Value Scoring")
        for column in categorical_criteria:
            st.markdown(f"**{column}**")
            values = local_df[column].dropna().astype(str).str.strip()
            unique_values = sorted([value for value in values.unique().tolist() if value != ""])

            if len(unique_values) > 50:
                st.warning(f"{column} has {len(unique_values)} unique values. Use JSON mapping below.")
                raw_json = st.text_area(
                    f"Mapping JSON for {column}",
                    value="{}",
                    key=f"mapping_json_{column}",
                    height=120,
                )
                try:
                    parsed = json.loads(raw_json)
                    if not isinstance(parsed, dict):
                        raise ValueError("JSON must be an object")
                    categorical_mappings[column] = {str(k): float(v) for k, v in parsed.items()}
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Invalid mapping JSON for {column}: {exc}")
                    st.stop()
            else:
                mapping: dict[str, float] = {}
                for value in unique_values:
                    mapping[value] = st.number_input(
                        f"Score for {column} = {value}",
                        value=1.0,
                        step=1.0,
                        key=f"mapping_{column}_{value}",
                    )
                categorical_mappings[column] = mapping

    payload = {
        "method": method,
        "criteria": {"numeric": numeric_criteria, "categorical": categorical_criteria},
        "weights": {"numeric": user_numeric_weights, "categorical": user_categorical_weights},
        "directions": directions,
        "categorical_mode": categorical_mode,
        "categorical_mappings": categorical_mappings,
        "dropped_columns": dropped_columns,
        "dedupe_by_entity_id": dedupe_by_entity_id,
        "id_column": id_column,
        "top_k": int(top_k),
    }

    st.markdown("### Payload Preview")
    st.code(json.dumps(payload, indent=2), language="json")

    if st.button("Run Ranking", type="primary"):
        rank_resp = requests.post(
            f"{backend_url.rstrip('/')}/rank",
            files={"file": (uploaded_file.name, file_bytes, "text/csv")},
            data={"config": json.dumps(payload)},
            timeout=240,
        )
        rank_body = _safe_json(rank_resp)
        if rank_resp.status_code != 200:
            st.error(f"Ranking failed ({rank_resp.status_code})")
            st.json(rank_body)
            st.stop()

        st.session_state["ranking_response"] = rank_body
        st.session_state["session_id"] = rank_body.get("session_id")
        st.session_state["chat_history"] = []
        st.success("Ranking generated and stored")

if "ranking_response" not in st.session_state:
    st.info("Run a ranking or load a previous run from the sidebar.")
    st.stop()

ranking_body = st.session_state["ranking_response"]
session_id = ranking_body.get("session_id")

st.subheader("Current Session")
st.write(f"`session_id`: {session_id}")

st.subheader("Diagnostics")
st.json(ranking_body.get("diagnostics", {}))

ranked_df = pd.DataFrame(ranking_body.get("results", []))
st.subheader("Ranked Results")
st.dataframe(ranked_df, use_container_width=True, hide_index=True)

st.download_button(
    label="Download Ranked Results CSV",
    data=ranked_df.to_csv(index=False).encode("utf-8"),
    file_name="ranked_results.csv",
    mime="text/csv",
)

st.subheader("SHAP Explainability")
exp_col1, exp_col2 = st.columns(2)
with exp_col1:
    explain_top_n = st.number_input("Top entities to explain", min_value=1, max_value=25, value=5, step=1)
with exp_col2:
    explain_sample = st.number_input("SHAP sample size", min_value=50, max_value=5000, value=500, step=50)

if st.button("Generate SHAP Explanation"):
    explain_resp = requests.post(
        f"{backend_url.rstrip('/')}/explain",
        json={
            "session_id": session_id,
            "top_n": int(explain_top_n),
            "sample_size": int(explain_sample),
        },
        timeout=240,
    )
    explain_body = _safe_json(explain_resp)
    if explain_resp.status_code != 200:
        st.error(f"Explain failed ({explain_resp.status_code})")
        st.json(explain_body)
        st.stop()
    st.session_state["explain_response"] = explain_body

if "explain_response" in st.session_state:
    explain_body = st.session_state["explain_response"]
    st.caption(f"Surrogate: {explain_body.get('surrogate_model')} | R2: {explain_body.get('surrogate_r2')}")

    global_df = pd.DataFrame(explain_body.get("global_feature_importance", []))
    st.markdown("**Global feature importance (mean |SHAP|)**")
    st.dataframe(global_df, use_container_width=True, hide_index=True)

    for item in explain_body.get("top_entity_explanations", []):
        with st.expander(f"Rank #{item['rank']} - {item['entity_id']} (score={item['score']:.4f})"):
            st.write("Top positive contributors", item.get("top_positive_contributors", []))
            st.write("Top negative contributors", item.get("top_negative_contributors", []))
            shap_df = pd.DataFrame(
                [{"feature": k, "shap_value": v} for k, v in item.get("shap_values", {}).items()]
            ).sort_values("shap_value", ascending=False)
            st.dataframe(shap_df, use_container_width=True, hide_index=True)

st.subheader("Chat With Rankings")
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("source_mode"):
            st.caption(f"mode: {msg['source_mode']}")

question = st.chat_input("Ask about this ranking session...")
if question:
    st.session_state["chat_history"].append({"role": "user", "content": question})
    chat_resp = requests.post(
        f"{backend_url.rstrip('/')}/chat",
        json={"session_id": session_id, "question": question, "max_rows_context": 15},
        timeout=180,
    )
    chat_body = _safe_json(chat_resp)
    if chat_resp.status_code != 200:
        st.error(f"Chat failed ({chat_resp.status_code})")
        st.json(chat_body)
        st.stop()

    st.session_state["chat_history"].append(
        {
            "role": "assistant",
            "content": chat_body.get("answer", ""),
            "source_mode": chat_body.get("source_mode", "unknown"),
        }
    )
    st.rerun()
