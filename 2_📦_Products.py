"""Products page: per-product table with filters + supplier assignment."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db
from ui.status_badge import legend_html, status_badge


st.set_page_config(page_title="Products · AiSalesForesight", page_icon="📦", layout="wide")
st.markdown("# 📦 Products")

rows = db.fetchall(
    """SELECT p.id, p.external_product_id, p.name, p.category, p.unit_cost, p.supplier_id,
              s.name AS supplier_name, i.status, i.avg_daily_demand, i.revenue_at_risk,
              i.capital_locked, i.reorder_point
       FROM products p
       LEFT JOIN inventory_insights i ON i.product_id = p.id
       LEFT JOIN suppliers s ON s.id = p.supplier_id
       ORDER BY (i.revenue_at_risk IS NULL), i.revenue_at_risk DESC"""
)
df = pd.DataFrame([dict(r) for r in rows])

st.markdown(legend_html(), unsafe_allow_html=True)
st.caption(f"{len(df)} products total")

# Filters
fc1, fc2 = st.columns([1, 1])
with fc1:
    statuses = ["all", "reorder_now", "at_risk", "healthy", "overstock"]
    status_filter = st.selectbox("Status", statuses, index=0)
with fc2:
    categories = ["all"] + sorted(df["category"].dropna().unique().tolist())
    category_filter = st.selectbox("Category", categories, index=0)

view = df.copy()
if status_filter != "all":
    view = view[view["status"] == status_filter]
if category_filter != "all":
    view = view[view["category"] == category_filter]

st.dataframe(
    view[["name", "category", "status", "avg_daily_demand", "revenue_at_risk", "capital_locked", "reorder_point", "supplier_name"]],
    use_container_width=True,
    column_config={
        "name": "Product",
        "avg_daily_demand": st.column_config.NumberColumn("Avg/day", format="%.1f"),
        "revenue_at_risk": st.column_config.NumberColumn("Revenue at risk", format="₹%.0f"),
        "capital_locked": st.column_config.NumberColumn("Capital locked", format="₹%.0f"),
        "reorder_point": st.column_config.NumberColumn("Reorder pt", format="%.0f"),
    },
    hide_index=True,
)

# Supplier assignment
st.markdown("### Assign supplier")
suppliers = db.fetchall("SELECT id, name FROM suppliers ORDER BY name")
sup_map = {s["name"]: s["id"] for s in suppliers}

product_options = {f"{r['name']} ({r['external_product_id']})": r["id"] for _, r in df.iterrows()}
label = st.selectbox("Product", list(product_options.keys()))
product_id = product_options[label]
current_supplier = df.loc[df["id"] == product_id, "supplier_name"].iloc[0]
st.caption(f"Current supplier: {current_supplier or 'unassigned'}")

new_supplier_name = st.selectbox(
    "Assign supplier",
    ["— unassigned —"] + list(sup_map.keys()),
    index=0 if not current_supplier else list(sup_map.keys()).index(current_supplier) + 1,
)
if st.button("Save supplier"):
    new_id = None if new_supplier_name == "— unassigned —" else sup_map[new_supplier_name]
    db.execute("UPDATE products SET supplier_id = ? WHERE id = ?", (new_id, product_id))
    st.success(f"Updated supplier for {label}")
    st.rerun()
