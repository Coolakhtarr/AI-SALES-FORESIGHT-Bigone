"""Models page: train button, list of trained runs, delete runs."""
from __future__ import annotations

import time

import streamlit as st

from ml import model_store, prophet_model, train
from ml.model_store import ModelRun


st.set_page_config(page_title="Models · AiSalesForesight", page_icon="⚙️", layout="wide")
st.markdown("# ⚙️ Models")
st.caption("Train the forecasting ensemble. Runs are stored under `models/runs/<run_id>/` and "
           "auto-loaded by the Backtest + Forecasts pages.")

st.info(
    f"Prophet installed: **{prophet_model.is_available()}**.  \n"
    "If False, the ensemble degrades to LightGBM-only (still useful, "
    "just no trend/seasonality decomposition from Prophet)."
)


st.markdown("## Train a new run")
if st.button("Train models", type="primary"):
    progress = st.status("Training…", expanded=True)
    last_message = {"text": ""}

    def _cb(p: train.TrainProgress) -> None:
        last_message["text"] = f"[{p.stage}] {p.message} ({p.elapsed_s:.1f}s)"
        progress.update(label=last_message["text"])

    try:
        result = train.train_all(progress_cb=_cb)
    except Exception as e:
        progress.update(label=f"Failed: {e}", state="error")
    else:
        if "error" in result:
            progress.update(label=f"Failed: {result['error']}", state="error")
        else:
            progress.update(label=f"Done — MAPE {result['overall_mape']:.3f} (naive {result['naive_mape']:.3f})", state="complete")
            st.rerun()


st.markdown("---")
st.markdown("## Trained runs")

runs: list[ModelRun] = model_store.list_runs()
if not runs:
    st.info("No trained runs yet — click **Train models** above.")
else:
    for r in runs:
        with st.container():
            cols = st.columns([0.5, 0.15, 0.15, 0.2])
            with cols[0]:
                st.markdown(f"**{r.run_id[:8]}** — {r.path.name}")
                summary = r.summary
                st.caption(
                    f"Created {summary.get('created_at', '?')[:19]} · "
                    f"{summary.get('products', '?')} products · "
                    f"horizon {summary.get('horizon_days', '?')}d · "
                    f"Prophet: {summary.get('has_prophet', False)}"
                )
            with cols[1]:
                st.metric("MAPE", f"{summary.get('overall_mape', 0):.3f}")
            with cols[2]:
                st.metric("Naive", f"{summary.get('naive_mape', 0):.3f}")
            with cols[3]:
                if st.button("Delete", key=f"del-{r.run_id}"):
                    model_store.delete_run(r.run_id)
                    st.success(f"Deleted {r.run_id[:8]}")
                    st.rerun()
            st.markdown("---")
