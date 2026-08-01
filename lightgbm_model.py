"""
LightGBM forecaster. Trains one global model across all products with
`product_id` as a categorical feature, plus quantile models at 0.1 / 0.5 / 0.9
for prediction bands.

Predicts in log-space (log1p units), inverse-transformed at predict time
so the UI gets values on the original scale.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from core.settings import get_ml_config
from ml.features import add_features, build_daily_series, feature_columns, TARGET_COL
from ml import model_store


@dataclass
class LightGBMArtifacts:
    run_dir: Path
    model_p50: lgb.Booster
    model_p10: lgb.Booster
    model_p90: lgb.Booster
    feature_cols: list[str]
    train_meta: dict


# ---------- Training ----------

def train_global(featured: pd.DataFrame, run_dir: Path) -> Optional[LightGBMArtifacts]:
    """
    Train one global LightGBM model across all products.

    `featured` is the output of ml.features.add_features (one row per product/day).
    Returns the artifact bundle, or None if there's not enough data.
    """
    cfg = get_ml_config()
    feats = feature_columns(include_categorical=True)

    # Drop rows where any lag feature is NaN — these are the first few weeks of history.
    train = featured.dropna(subset=["lag_28"]).copy()
    if len(train) < cfg.history_min_days:
        return None

    X = train[feats]
    y = train[TARGET_COL]

    # Train three quantile models — median is the forecast, 10/90 give the band.
    p10_params = {**cfg.lightgbm_params, "objective": "quantile", "alpha": cfg.lightgbm_quantiles[0]}
    p50_params = {**cfg.lightgbm_params, "objective": "regression"}
    p90_params = {**cfg.lightgbm_params, "objective": "quantile", "alpha": cfg.lightgbm_quantiles[2]}

    model_p50 = _fit_quantile(X, y, p50_params)
    model_p10 = _fit_quantile(X, y, p10_params)
    model_p90 = _fit_quantile(X, y, p90_params)

    # Persist
    run_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_p50, run_dir / "lightgbm_p50.joblib")
    joblib.dump(model_p10, run_dir / "lightgbm_p10.joblib")
    joblib.dump(model_p90, run_dir / "lightgbm_p90.joblib")

    meta = {
        "kind": "global",
        "feature_cols": feats,
        "train_rows": int(len(train)),
        "products": int(train["product_id"].nunique()),
    }
    model_store.save_json(run_dir / "lightgbm_meta.json", meta)

    return LightGBMArtifacts(
        run_dir=run_dir,
        model_p50=model_p50,
        model_p10=model_p10,
        model_p90=model_p90,
        feature_cols=feats,
        train_meta=meta,
    )


def _fit_quantile(X: pd.DataFrame, y: pd.Series, params: dict) -> lgb.Booster:
    """Fit a single LightGBM model with early stopping on an internal val split."""
    cfg = get_ml_config()
    # Use the last 10% of rows as a tiny val set — purely for early stopping.
    split = int(len(X) * 0.9)
    X_tr, X_val = X.iloc[:split], X.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]

    train_set = lgb.Dataset(X_tr, label=y_tr, categorical_feature="product_id")
    val_set = lgb.Dataset(X_val, label=y_val, categorical_feature="product_id", reference=train_set)

    callbacks = [lgb.early_stopping(cfg.lightgbm_early_stopping_rounds, verbose=False)]
    return lgb.train(
        params,
        train_set,
        num_boost_round=cfg.lightgbm_num_boost_round,
        valid_sets=[val_set],
        callbacks=callbacks,
    )


# ---------- Loading ----------

def load(run_dir: Path) -> Optional[LightGBMArtifacts]:
    p50_path = run_dir / "lightgbm_p50.joblib"
    if not p50_path.exists():
        return None
    meta = model_store.load_json(run_dir / "lightgbm_meta.json") or {}
    return LightGBMArtifacts(
        run_dir=run_dir,
        model_p50=joblib.load(p50_path),
        model_p10=joblib.load(run_dir / "lightgbm_p10.joblib"),
        model_p90=joblib.load(run_dir / "lightgbm_p90.joblib"),
        feature_cols=meta.get("feature_cols", feature_columns(include_categorical=True)),
        train_meta=meta,
    )


# ---------- Prediction ----------

def predict(
    artifacts: LightGBMArtifacts,
    featured: pd.DataFrame,
    horizon_days: int,
) -> pd.DataFrame:
    """
    Generate a `horizon_days`-day forecast per product.

    Approach: recursive one-step prediction. For each future day we build
    the feature row from the most recent history (lag/rolling) and the
    predicted value, then predict the next day. Repeats for `horizon_days`.

    Returns DataFrame with columns: product_id, date, predicted_qty,
    lower_qty, upper_qty.
    """
    cfg = get_ml_config()
    feats = artifacts.feature_cols

    history = featured.dropna(subset=["lag_28"]).copy()
    if history.empty:
        return pd.DataFrame(columns=["product_id", "date", "predicted_qty", "lower_qty", "upper_qty"])

    # Last known day per product, plus last known price
    last = history.sort_values("date").groupby("product_id").tail(1).set_index("product_id")
    future_rows = []

    for product_id, last_row in last.iterrows():
        # Carry forward recent lag values
        buffer = history[history["product_id"] == product_id].sort_values("date").tail(max(cfg.feature_lags) + 5).copy()

        for step in range(1, horizon_days + 1):
            next_date = last_row["date"] + pd.Timedelta(days=step)
            # Build a feature row from buffer tail
            feat_row = _make_future_row(buffer, next_date, product_id)
            if feat_row is None:
                continue
            X = pd.DataFrame([feat_row])[feats]
            X["product_id"] = X["product_id"].astype("category")

            log_pred_p50 = float(artifacts.model_p50.predict(X)[0])
            log_pred_p10 = float(artifacts.model_p10.predict(X)[0])
            log_pred_p90 = float(artifacts.model_p90.predict(X)[0])

            # Inverse of log1p
            q50 = float(np.expm1(log_pred_p50))
            q10 = float(np.expm1(log_pred_p10))
            q90 = float(np.expm1(log_pred_p90))

            q50 = max(q50, 0.0)
            q10 = max(min(q10, q50), 0.0)
            q90 = max(q90, q50)

            future_rows.append({
                "product_id": product_id,
                "date": next_date,
                "predicted_qty": q50,
                "lower_qty": q10,
                "upper_qty": q90,
            })

            # Append to buffer so subsequent steps see this prediction
            new_row = feat_row.copy()
            new_row["date"] = next_date
            new_row["quantity"] = q50
            buffer = pd.concat([buffer, pd.DataFrame([new_row])], ignore_index=True)
            buffer = buffer.sort_values("date").reset_index(drop=True)

    return pd.DataFrame(future_rows)


def _make_future_row(buffer: pd.DataFrame, target_date: pd.Timestamp, product_id) -> Optional[dict]:
    """
    Build a single feature row for `target_date` from the trailing history in `buffer`.
    Mirrors the columns built by ml.features.add_features so the model sees the same shape.
    """
    if buffer.empty:
        return None
    buffer = buffer.sort_values("date").reset_index(drop=True)
    qty = buffer["quantity"]
    price = float(buffer["price"].iloc[-1]) if "price" in buffer.columns else 0.0
    disc = bool(buffer["discount_flag"].iloc[-1]) if "discount_flag" in buffer.columns else False

    row = {
        "lag_7": float(qty.iloc[-7]) if len(qty) >= 7 else float(qty.iloc[-1]),
        "lag_14": float(qty.iloc[-14]) if len(qty) >= 14 else float(qty.iloc[-1]),
        "lag_28": float(qty.iloc[-28]) if len(qty) >= 28 else float(qty.iloc[-1]),
        "rolling_mean_7": float(qty.tail(7).mean()),
        "rolling_mean_28": float(qty.tail(28).mean()),
        "rolling_std_28": float(qty.tail(28).std()) if len(qty) >= 2 else 0.0,
        "dow": int(target_date.dayofweek),
        "month": int(target_date.month),
        "week_of_year": int(target_date.isocalendar()[1]),
        "is_month_start": int(target_date.is_month_start),
        "is_month_end": int(target_date.is_month_end),
        "is_holiday": 0,
        "is_festival_window": 0,
        "price": price,
        "price_vs_30d_mean": 0.0,
        "discount_flag": int(disc),
        "product_id": product_id,
    }
    return row
