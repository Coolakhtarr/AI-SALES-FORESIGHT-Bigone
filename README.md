# AiSalesForesight — Streamlit Edition

A local retail analytics + ML forecasting app. Single command to run, **$0 to operate**, no API keys required.

## What this is

A complete rewrite of the original Next.js + FastAPI + Supabase scaffold (also in this repo, under `aisalesforesight-scaffold/`) into a single Python app that runs on Streamlit. The whole thing — UI, analytics, ML — is in `aisalesforesight-streamlit/`.

**Why Streamlit first?** Before committing to a paid deployment, you want to see the app actually working. This version runs on your laptop with one command and zero cloud credentials. When you're ready to put it on a public URL, deploy the same `app.py` to [share.streamlit.io](https://share.streamlit.io) for free.

## What's in here

```
aisalesforesight-streamlit/
├── app.py                       # Entry point — navigation + bootstrap
├── requirements.txt
├── pages/
│   ├── 1_📊_Dashboard.py        # KPIs, forecast chart, action center
│   ├── 2_📦_Products.py         # Per-product table, filters, supplier assignment
│   ├── 3_🧠_Insights.py         # 8 analytics jobs + inventory risk scoring
│   ├── 4_🛒_Purchase_Orders.py  # Generate draft POs, view history, CSV download
│   ├── 5_📈_Forecasts.py        # Per-product ML forecast charts + bands
│   ├── 6_🔬_Backtest.py         # Walk-forward MAPE/RMSE per product
│   └── 7_⚙️_Models.py           # Train models button, list/manage trained runs
├── core/                        # DB, settings, sample data generator
├── analytics/                   # 8 rules-based + 1 inventory risk + 1 PO generator
├── ml/                          # LightGBM, Prophet, ensemble, hierarchical, backtest
└── ui/                          # Theme tokens, KPI cards, forecast chart, status badges
```

## ML features (the part you've been waiting for)

| Piece | What it does | Where |
|---|---|---|
| **LightGBM** | Global gradient-boosted forecaster across all products (`product_id` as categorical). Quantile regression at 0.1 / 0.5 / 0.9 for prediction bands. Predicts in log-space. | `ml/lightgbm_model.py` |
| **Prophet** | Per-product Prophet with weekly seasonality and custom holiday windows. Captures trend + seasonality that LightGBM misses. | `ml/prophet_model.py` |
| **Ensemble** | Per-product weighted blend (LightGBM + Prophet). Weights picked from in-sample MAPE. | `ml/ensemble.py` |
| **Hierarchical reconciliation** | MinTrace: bottom-up product forecasts sum cleanly to category and total. | `ml/hierarchical.py` |
| **Walk-forward backtest** | Train on weeks 1..T, predict T+1, slide forward. Reports MAPE, RMSE, bias per product, plus a naive baseline (same-week-last-year). | `ml/backtest.py` |

The whole pipeline runs from a single "Train models" button on the Models page. Models are saved to `models/runs/<run_id>/` and listed in the sidebar.

## What was preserved from the original FastAPI scaffold

- Inventory risk scoring (reorder point, safety stock, status classification)
- All 8 analytics jobs: trend, cannibalization, promo impact, elasticity, bundles, rebalance, hidden gems, festival watch
- Purchase order generation (CSV download instead of PDF — fewer dependencies)
- Multi-location support
- India-aware festival calendar (Diwali-style spike in the sample data)

## What was dropped

- Next.js frontend (replaced by Streamlit multipage)
- Supabase (replaced by SQLite)
- Stripe / Razorpay / Twilio / Resend / PostHog / Inngest (out of scope for a $0 demo)
- AI chat assistant (was an Anthropic API call — costs money; you can re-add it later)

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
streamlit run app.py
```

First launch creates `data/aisalesforesight.db` and seeds a 12-month retail dataset (30 products, 3 categories, 2 locations) so every page shows non-trivial output immediately.

**Optional:** deploy to [share.streamlit.io](https://share.streamlit.io) for a free public URL — push to GitHub, connect the repo, set main file to `app.py`, done.

## Optional: install Prophet for better seasonality

The app works without Prophet (the ensemble degrades to LightGBM-only). To get full seasonality decomposition:

```bash
pip install prophet
```

Restart `streamlit run app.py` afterwards. The Models page will show "Prophet installed: True".

## Optional: install hierarchicalforecast for proper MinTrace

```bash
pip install hierarchicalforecast
```

Otherwise the app uses a pure-numpy MinTrace equivalent (same math, slower on huge hierarchies, but fine for a single-org demo).

## "I want to see it now"

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then in the browser:
1. **Models** → click **Train models** (give it ~30 seconds)
2. **Dashboard** → see KPIs + forecast chart
3. **Insights** → click any of the 8 job buttons to populate signals
4. **Forecasts** → pick a product, see its ML forecast with confidence bands
5. **Backtest** → click "Run walk-forward backtest" to see MAPE/RMSE per product

## Reset everything

```bash
streamlit run app.py -- --reset-data
```

This wipes `data/` and `models/` and re-seeds the sample dataset on next launch.

## Architecture notes

- **Every analytics module is a pure function** that takes a connection, returns a result dict. No global state, no side effects beyond the DB writes inside the job. Easy to test, easy to call from anywhere.
- **The ML pipeline is a single orchestrator** (`ml/train.py`) that runs feature engineering → LightGBM → Prophet → ensemble → hierarchical reconciliation → backtest in sequence, with progress callbacks for the UI.
- **Theme colors match the Next.js tailwind tokens** (`ink`, `panel`, `line`, `signal.{teal,amber,coral,violet}`) so the visual feel is consistent if you later port pages back to the React stack.
