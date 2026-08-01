"""
AiSalesForesight — entry point.

Run with:
    streamlit run app.py

First launch creates the SQLite DB in ./data/ and seeds a realistic 12-month
sample retail dataset so every page shows non-trivial output immediately.
Train ML models from the Models page; everything else works on the seeded
data out of the box.
"""
from __future__ import annotations

import sys

# Handle `--reset-data` flag before importing anything that touches the DB
if "--reset-data" in sys.argv:
    from core.settings import reset_data_dir
    reset_data_dir()
    print("[app.py] wiped data/ and models/")

# --- DB bootstrap + sample data ---
from core import db, sample_data
db.init_db()
sample_data.seed_if_empty()

import streamlit as st
from ui.theme import inject_theme_css


st.set_page_config(
    page_title="AiSalesForesight",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()

# Sidebar: header + nav hint + quick stats
with st.sidebar:
    st.markdown("### 📈 AiSalesForesight")
    st.caption("Local retail analytics + ML forecasting. No account required.")

    org = db.fetchone("SELECT name FROM organizations LIMIT 1")
    if org:
        st.markdown(f"**Org:** {org['name']}")

    product_count = db.fetchone("SELECT COUNT(*) AS n FROM products")
    sale_count = db.fetchone("SELECT COUNT(*) AS n FROM sales")
    model_count = db.fetchone("SELECT COUNT(*) AS n FROM model_runs")

    st.markdown("---")
    st.markdown(f"Products: **{product_count['n'] if product_count else 0}**")
    st.markdown(f"Sales rows: **{sale_count['n'] if sale_count else 0:,}**")
    st.markdown(f"Trained models: **{model_count['n'] if model_count else 0}**")

st.title("AiSalesForesight")
st.caption("Forecast demand, spot risk, draft purchase orders — all running locally, no API keys required.")

st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**🚀 Quick start**")
    st.write(
        "1. Open **Models** → click **Train models** to fit the LightGBM + Prophet ensemble.  \n"
        "2. Open **Dashboard** to see KPIs + a forecast chart.  \n"
        "3. Use **Insights** to run the rules-based analytics jobs (trend, promo, bundles…).  \n"
    )
with col2:
    st.markdown("**🧠 What's in here**")
    st.write(
        "• LightGBM global forecaster with quantile bands  \n"
        "• Prophet (per-product) for trend + seasonality  \n"
        "• Hierarchical reconciliation across categories  \n"
        "• Walk-forward backtest with MAPE / RMSE  \n"
    )
with col3:
    st.markdown("**💸 Cost**")
    st.write(
        "$0 to run. SQLite for storage, Streamlit for the UI, all ML libs are open source.  \n"
        "Optional: deploy the same `app.py` to share.streamlit.io for a free public URL.  \n"
    )

st.info("Use the left sidebar to navigate between pages.")
