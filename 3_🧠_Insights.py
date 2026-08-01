"""Insights page: runs all rules-based analytics jobs on demand."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from analytics import (
    bundles,
    cannibalization,
    elasticity,
    festival_watch,
    hidden_gems,
    inventory_risk,
    promo,
    rebalance,
    trend,
)
from core import db


st.set_page_config(page_title="Insights · AiSalesForesight", page_icon="🧠", layout="wide")
st.markdown("# 🧠 Insights")
st.caption("Run the rules-based analytics jobs. Each one writes signals to `analytics_insights` (or `inventory_insights` for risk scoring).")


# ---------- Inventory risk scoring ----------
st.markdown("## Inventory risk scoring")
st.caption("Per-product reorder point, safety stock, status (reorder_now / at_risk / healthy / overstock).")
if st.button("Re-score inventory"):
    with st.spinner("Scoring inventory…"):
        result = inventory_risk.score_all()
    st.success(result)

risk_df = pd.DataFrame([dict(r) for r in db.fetchall(
    """SELECT i.status, COUNT(*) AS n, SUM(i.revenue_at_risk) AS risk,
              SUM(i.capital_locked) AS overstock
       FROM inventory_insights i GROUP BY i.status"""
)])
if not risk_df.empty:
    st.dataframe(risk_df, hide_index=True, use_container_width=True)
else:
    st.info("Click above to score inventory.")


# ---------- Analytics jobs ----------
st.markdown("---")
st.markdown("## Analytics jobs")

JOBS = [
    ("trend",          trend.run,          "Compares last-4-weeks vs prior-8-weeks rolling mean."),
    ("cannibalization", cannibalization.run, "Pairs of products moving in opposite directions week-to-week."),
    ("promo_impact",   promo.run,          "Did promos grow margin / revenue or shrink them?"),
    ("elasticity",     elasticity.run,     "Log-log regression per product; < -1 elastic, > -1 inelastic."),
    ("bundles",        bundles.run,        "Market-basket: product pairs bought together often."),
    ("rebalance",      rebalance.run,      "Multi-location stock imbalances."),
    ("hidden_gems",    hidden_gems.run,    "Steady + above-median-margin + low-volume candidates."),
    ("festival_watch", festival_watch.run, "Upcoming festivals where products historically spike."),
]

cols = st.columns(4)
for idx, (name, fn, desc) in enumerate(JOBS):
    with cols[idx % 4]:
        st.markdown(f"**{name}**")
        st.caption(desc)
        if st.button(f"Run", key=f"run-{name}"):
            with st.spinner(f"Running {name}…"):
                result = fn()
            st.success(f"{name}: {result}")

# Show last insights
st.markdown("---")
st.markdown("## Recent insights")
insights = db.fetchall(
    """SELECT a.type, a.message, a.created_at, p.name AS product_name
       FROM analytics_insights a LEFT JOIN products p ON p.id = a.product_id
       ORDER BY a.created_at DESC LIMIT 100"""
)
if insights:
    df = pd.DataFrame([dict(r) for r in insights])
    type_filter = st.multiselect("Filter by type", sorted(df["type"].unique()),
                                 default=list(df["type"].unique()))
    view = df[df["type"].isin(type_filter)]
    st.dataframe(view, use_container_width=True, hide_index=True)
else:
    st.info("No insights yet — run some jobs above.")
