"""Dashboard: KPIs + actual-vs-forecast chart + action center."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db
from ui.forecast_chart import render as render_forecast_chart
from ui.kpi import kpi


st.set_page_config(page_title="Dashboard · AiSalesForesight", page_icon="📊", layout="wide")
st.markdown("# 📊 Dashboard")
st.caption("A running view of what needs attention and what's ahead.")

risk = pd.DataFrame([dict(r) for r in db.fetchall(
    """SELECT i.product_id, i.status, i.revenue_at_risk, i.capital_locked,
              i.avg_daily_demand, i.reorder_point, p.name AS product_name
       FROM inventory_insights i
       JOIN products p ON p.id = i.product_id
       ORDER BY i.revenue_at_risk DESC LIMIT 8"""
)])

forecasts = pd.DataFrame([dict(r) for r in db.fetchall(
    "SELECT product_id, date, predicted_qty FROM forecasts ORDER BY date"
)])
actuals = pd.DataFrame([dict(r) for r in db.fetchall(
    "SELECT product_id, date, quantity FROM sales ORDER BY date"
)])
if not actuals.empty:
    actuals["date"] = pd.to_datetime(actuals["date"])
if not forecasts.empty:
    forecasts["date"] = pd.to_datetime(forecasts["date"])

# ---------- KPIs ----------
total_risk = float(risk["revenue_at_risk"].sum()) if not risk.empty else 0.0
total_overstock = float(risk[risk["status"] == "overstock"]["capital_locked"].sum()) if not risk.empty else 0.0
products_scored = int(risk["product_id"].nunique()) if not risk.empty else 0

c1, c2, c3 = st.columns(3)
with c1:
    kpi("Revenue at risk", f"₹{total_risk:,.0f}",
        delta="From stockout-risk products", color="#EF5B5B", delta_tone="negative")
with c2:
    kpi("Capital in overstock", f"₹{total_overstock:,.0f}",
        delta="Tied up in slow-moving stock", color="#9B8CFF")
with c3:
    kpi("Products tracked", str(products_scored),
        delta="Scored in the last refresh", color="#4FD1C5", delta_tone="positive")

# ---------- Forecast chart ----------
st.markdown("### Actual vs forecasted demand")
if actuals.empty and forecasts.empty:
    st.info("No data yet — go to Models → Train models to fit the forecaster.")
else:
    fig = render_forecast_chart(actuals, forecasts, title="All products, weekly units")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Action center ----------
st.markdown("### Action Center")
action_items = risk[risk["status"].isin(["reorder_now", "at_risk"])].head(8) if not risk.empty else pd.DataFrame()
if action_items.empty:
    st.success("Nothing flagged right now. Run the analytics jobs from the Insights page for richer signals.")
else:
    for _, row in action_items.iterrows():
        with st.container():
            cols = st.columns([0.6, 0.2, 0.2])
            with cols[0]:
                st.markdown(f"**{row['product_name']}**")
                st.caption(f"{row['avg_daily_demand']:.1f} units/day average demand")
            with cols[1]:
                badge_color = "#EF5B5B" if row["status"] == "reorder_now" else "#F2B443"
                st.markdown(
                    f'<span class="aisf-status-badge" style="background-color:{badge_color};">{row["status"].upper()}</span>',
                    unsafe_allow_html=True,
                )
            with cols[2]:
                st.markdown(f"₹{row['revenue_at_risk']:,.0f} at risk")
