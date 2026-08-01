"""Purchase Orders page."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from analytics import inventory_risk, purchase_orders
from core import db


st.set_page_config(page_title="Purchase Orders · AiSalesForesight", page_icon="🛒", layout="wide")
st.markdown("# 🛒 Purchase Orders")

# ---------- Generate ----------
st.markdown("## Generate drafts")
st.caption("Turns every `reorder_now` product into a draft PO grouped by supplier. "
           "Quantity = reorder_point + safety_stock.")

if st.button("Re-score inventory, then generate draft POs"):
    with st.spinner("Re-scoring inventory…"):
        risk_result = inventory_risk.score_all()
    with st.spinner("Generating draft purchase orders…"):
        po_result = purchase_orders.generate_drafts()
    st.success({
        "risk": risk_result,
        "purchase_orders": po_result,
    })
    st.rerun()


# ---------- List ----------
st.markdown("---")
st.markdown("## Drafts & sent orders")

orders = purchase_orders.list_orders()
if not orders:
    st.info("No purchase orders yet — generate drafts above.")
else:
    for order in orders:
        with st.expander(
            f"{order['status'].upper()} — {order.get('supplier_name') or 'Unassigned'} · "
            f"₹{(order['total_estimated_cost'] or 0):,.0f}"
        ):
            detail = purchase_orders.get_order_detail(order["id"])
            if not detail:
                continue
            items_df = pd.DataFrame(detail["items"])
            st.dataframe(items_df, use_container_width=True, hide_index=True)

            # CSV download (replaces the original PDF export — zero new deps)
            csv_buf = io.StringIO()
            items_df.to_csv(csv_buf, index=False)
            st.download_button(
                label="Download CSV",
                data=csv_buf.getvalue(),
                file_name=f"po_{order['id'][:8]}.csv",
                mime="text/csv",
            )
