"""
Training orchestrator: called by the Models page when the user clicks
"Train models". Runs feature engineering, LightGBM, Prophet, ensemble,
hierarchical reconciliation, and a backtest — all in sequence — and
writes the ensemble metadata + backtest report into the run directory.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from core import db
from core.settings import DEFAULT_ORG_ID, get_ml_config
from ml import (
    backtest,
    ensemble,
    hierarchical,
    lightgbm_model,
    model_store,
    prophet_model,
)
from ml.features import add_features, build_daily_series


@dataclass
class TrainProgress:
    stage: str
    message: str
    elapsed_s: float


def train_all(
    progress_cb: Optional[Callable[[TrainProgress], None]] = None,
    org_id: Optional[str] = None,
) -> dict:
    """
    Run the full training pipeline. `progress_cb` is called after each stage
    with a TrainProgress — the Streamlit Models page wires it to st.status.
    """
    org_id = org_id or DEFAULT_ORG_ID
    cfg = get_ml_config()
    t0 = time.time()

    def _emit(stage: str, message: str):
        if progress_cb:
            progress_cb(TrainProgress(stage=stage, message=message, elapsed_s=time.time() - t0))

    # --- Load ---
    _emit("load", "Loading sales + calendar from SQLite")
    sales_rows = db.fetchall(
        "SELECT product_id, date, quantity, price, discount_flag FROM sales WHERE org_id = ?",
        (org_id,),
    )
    cal_rows = db.fetchall(
        "SELECT date, is_holiday, festival_name FROM calendar"
    )
    if not sales_rows:
        return {"error": "No sales data — load a CSV or seed the demo dataset first"}
    sales_df = pd.DataFrame([dict(r) for r in sales_rows])
    calendar_df = pd.DataFrame([dict(r) for r in cal_rows]) if cal_rows else pd.DataFrame()
    if not calendar_df.empty:
        calendar_df["date"] = pd.to_datetime(calendar_df["date"])

    # --- Features ---
    _emit("features", f"Engineering features for {sales_df['product_id'].nunique()} products")
    daily = build_daily_series(sales_df, calendar_df)
    featured = add_features(daily, calendar_df)

    # --- Set up run dir ---
    run_id = str(uuid.uuid4())
    run_dir = model_store.new_run_dir(run_id)

    # --- LightGBM ---
    _emit("lightgbm", "Training global LightGBM (median + 10/90 quantiles)")
    lgb_artifacts = lightgbm_model.train_global(featured, run_dir)
    if lgb_artifacts is None:
        return {"error": f"Not enough history (need ≥{cfg.history_min_days} days per product)"}

    lgbm_forecast = lightgbm_model.predict(lgb_artifacts, featured, horizon_days=cfg.forecast_horizon_days)
    _emit("lightgbm", f"LightGBM trained: {lgb_artifacts.train_meta['products']} products, "
                      f"{lgb_artifacts.train_meta['train_rows']:,} rows")

    # --- Prophet ---
    _emit("prophet", "Training per-product Prophet models")
    prophet_models = prophet_model.train_all(featured, run_dir)
    last_dates = (
        featured.groupby("product_id")["date"].max().to_dict()
    )
    prophet_forecast = prophet_model.predict_all(prophet_models, cfg.forecast_horizon_days, last_dates)
    if not prophet_forecast.empty:
        for pm in prophet_models.values():
            pm.save()
    _emit("prophet", f"Prophet trained: {len(prophet_models)} products")

    # --- Ensemble ---
    _emit("ensemble", "Blending LightGBM + Prophet forecasts")
    if not prophet_forecast.empty:
        weights = ensemble.optimize_weights(sales_df, calendar_df, featured, lgb_artifacts)
        forecast = ensemble.blend(lgbm_forecast, prophet_forecast, weights=weights)
    else:
        forecast = lgbm_forecast
        weights = {}

    # --- Hierarchical reconciliation ---
    _emit("hierarchical", "Reconciling forecasts across category hierarchy")
    prod_meta = db.fetchall("SELECT id, category FROM products WHERE org_id = ?", (org_id,))
    product_to_category = {p["id"]: (p["category"] or "Uncategorized") for p in prod_meta}
    horizon_dates = pd.to_datetime(sorted(forecast["date"].unique()))
    forecast_reconciled = hierarchical.reconcile(forecast, product_to_category, horizon_dates)
    if not forecast_reconciled.empty:
        forecast = forecast_reconciled

    # --- Persist forecasts to SQLite ---
    _emit("persist", "Saving forecasts to SQLite")
    db.execute(
        "DELETE FROM forecasts WHERE org_id = ?", (org_id,)
    )
    rows = []
    for _, r in forecast.iterrows():
        rows.append((
            str(uuid.uuid4()), org_id, str(r["product_id"]),
            pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
            float(r["predicted_qty"]),
            float(r.get("lower_qty") or 0.0),
            float(r.get("upper_qty") or 0.0),
            f"ensemble-{run_id[:8]}",
            run_id,
        ))
    if rows:
        with db.connect() as conn:
            conn.executemany(
                """INSERT INTO forecasts (id, org_id, product_id, date, predicted_qty,
                   lower_qty, upper_qty, model_version, model_run_id)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                rows,
            )

    # --- Backtest ---
    _emit("backtest", "Running walk-forward backtest")
    bt = backtest.run(sales_df, calendar_df)
    bt_payload = {
        "overall_mape": bt.overall_mape,
        "overall_rmse": bt.overall_rmse,
        "overall_bias": bt.overall_bias,
        "naive_overall_mape": bt.naive_overall_mape,
        "per_product": [{
            "product_id": r.product_id,
            "weeks": r.weeks_evaluated,
            "mape": r.mape,
            "rmse": r.rmse,
            "bias": r.bias,
            "naive_mape": r.naive_mape,
        } for r in bt.per_product],
    }
    model_store.save_json(run_dir / "backtest_report.json", bt_payload)

    # --- Meta ---
    meta = {
        "run_id": run_id,
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "products": int(lgb_artifacts.train_meta["products"]),
        "train_rows": int(lgb_artifacts.train_meta["train_rows"]),
        "horizon_days": cfg.forecast_horizon_days,
        "has_prophet": bool(prophet_forecast.size > 0),
        "weights": {k: list(v) for k, v in weights.items()},
        "overall_mape": bt.overall_mape,
        "overall_rmse": bt.overall_rmse,
        "naive_mape": bt.naive_overall_mape,
    }
    model_store.save_json(run_dir / "ensemble_meta.json", meta)

    # Log this run in SQLite so it shows up in the DB
    db.execute(
        "INSERT INTO model_runs (id, org_id, kind, summary_json) VALUES (?, ?, ?, ?)",
        (run_id, org_id, "ensemble", str(meta).replace("'", '"')),
    )

    _emit("done", f"Training complete in {time.time() - t0:.1f}s — "
                  f"MAPE {bt.overall_mape:.3f} (naive {bt.naive_overall_mape:.3f})")
    return meta
