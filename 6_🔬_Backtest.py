"""Backtest page: walk-forward MAPE/RMSE per product, model comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db
from ml import backtest, model_store


st.set_page_config(page_title="Backtest · AiSalesForesight", page_icon="🔬", layout="wide")
st.markdown("# 🔬 Backtest")
st.caption("Walk-forward validation: train on data through week T, predict week T+1. "
           "Real forecasters should beat the naive baseline (same-week-last-year).")


# ---------- Last cached report ----------
last = model_store.active_run_id()
if last:
    rep = model_store.load_json(model_store.runs_dir() / last / "backtest_report.json")
    if rep:
        st.markdown("## Latest model run")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall MAPE", f"{rep['overall_mape']:.3f}" if rep.get('overall_mape') is not None else "—")
        c2.metric("Overall RMSE", f"{rep['overall_rmse']:.2f}" if rep.get('overall_rmse') is not None else "—")
        c3.metric("Overall bias", f"{rep['overall_bias']:.2f}" if rep.get('overall_bias') is not None else "—")
        c4.metric("Naive MAPE", f"{rep['naive_overall_mape']:.3f}" if rep.get('naive_overall_mape') is not None else "—")

        df = pd.DataFrame(rep.get("per_product", []))
        if not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)


# ---------- Fresh backtest ----------
st.markdown("---")
st.markdown("## Run a fresh backtest")
st.caption("Runs walk-forward validation on the current sales data. May take a minute on the seeded dataset.")

if st.button("Run walk-forward backtest"):
    sales = pd.DataFrame([dict(r) for r in db.fetchall(
        "SELECT product_id, date, quantity, price, discount_flag FROM sales"
    )])
    cal = pd.DataFrame([dict(r) for r in db.fetchall(
        "SELECT date, is_holiday, festival_name FROM calendar"
    )])
    if not cal.empty:
        cal["date"] = pd.to_datetime(cal["date"])

    progress = st.progress(0, text="Starting…")
    with st.spinner("Running walk-forward backtest…"):
        result = backtest.run(sales, cal)
    progress.progress(1.0, text="Done")
    df = backtest.to_dataframe(result)
    st.dataframe(df.sort_values("MAPE"), use_container_width=True, hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall MAPE", f"{result.overall_mape:.3f}")
    c2.metric("Overall RMSE", f"{result.overall_rmse:.2f}")
    c3.metric("Overall bias", f"{result.overall_bias:.2f}")
    c4.metric("Naive MAPE", f"{result.naive_overall_mape:.3f}")
