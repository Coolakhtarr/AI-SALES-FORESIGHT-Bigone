"""
Feature engineering for the LightGBM forecaster.

We assemble per-product daily series with:
  - lag features (past demand)
  - rolling stats (level + volatility)
  - calendar features (dow, month, holiday flag)
  - price features (price level relative to recent history, discount flag)

Target is `log1p(units)` so the model predicts in log-space, which is
much friendlier than raw counts (zero-inflated, right-skewed).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from core.settings import get_ml_config


FEATURE_COLS_BASE = [
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_28",
    "dow", "month", "week_of_year",
    "is_month_start", "is_month_end",
    "is_holiday", "is_festival_window",
    "price", "price_vs_30d_mean", "discount_flag",
]
CATEGORICAL_COLS = ["product_id"]
TARGET_COL = "log_units"
DATE_COL = "date"


def build_daily_series(sales_df: pd.DataFrame, calendar_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Resample raw sales (one row per line) into a daily-per-product series.

    `sales_df` columns: product_id, date (datetime), quantity, price, discount_flag
    Returns one row per (date, product_id) pair with quantity filled for missing days = 0.
    """
    cfg = get_ml_config()

    df = sales_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["product_id", "date"])

    # Aggregate to (date, product_id) — sum quantity, mean price, any discount flag
    daily = (
        df.groupby(["product_id", "date"])
        .agg(quantity=("quantity", "sum"), price=("price", "mean"),
             discount_flag=("discount_flag", "any"))
        .reset_index()
    )

    # Fill missing dates with 0 quantity (a day with no sales is still a data point)
    products = daily["product_id"].unique()
    full_idx = pd.MultiIndex.from_product(
        [products, pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")],
        names=["product_id", "date"],
    )
    daily = (
        daily.set_index(["product_id", "date"])
        .reindex(full_idx)
        .reset_index()
    )
    daily["quantity"] = daily["quantity"].fillna(0.0)
    # Forward-fill price per product, then back-fill any remaining gaps
    daily["price"] = (
        daily.groupby("product_id")["price"]
        .transform(lambda s: s.ffill().bfill())
    )
    daily["discount_flag"] = daily["discount_flag"].fillna(False).astype(bool)
    daily = daily.sort_values(["product_id", "date"]).reset_index(drop=True)

    return daily


def add_features(daily_df: pd.DataFrame, calendar_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute lags, rolling stats, calendar features. Returns feature-ready DataFrame."""
    cfg = get_ml_config()
    df = daily_df.sort_values(["product_id", "date"]).copy()

    # Lag features per product
    grouped = df.groupby("product_id")["quantity"]
    for lag in cfg.feature_lags:
        df[f"lag_{lag}"] = grouped.shift(lag)

    # Rolling stats
    for win in cfg.feature_rolling_windows:
        df[f"rolling_mean_{win}"] = grouped.transform(
            lambda s: s.rolling(win, min_periods=1).mean()
        )
    df["rolling_std_28"] = grouped.transform(lambda s: s.rolling(28, min_periods=1).std())

    # Calendar features
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    # Holiday / festival window: ±3 days around a festival in the calendar
    if calendar_df is not None and not calendar_df.empty:
        cal = calendar_df.copy()
        cal["date"] = pd.to_datetime(cal["date"])
        festival_dates = set(cal.loc[cal["festival_name"].notna(), "date"])
        holiday_dates = set(cal.loc[cal["is_holiday"].astype(bool), "date"])

        df["is_holiday"] = df["date"].isin(holiday_dates).astype(int)
        df["is_festival_window"] = df["date"].apply(
            lambda d: int(any(abs((d - fd).days) <= 3 for fd in festival_dates))
        )
    else:
        df["is_holiday"] = 0
        df["is_festival_window"] = 0

    # Price relative to recent history
    df["price_vs_30d_mean"] = (
        df.groupby("product_id")["price"]
        .transform(lambda s: s / s.rolling(30, min_periods=1).mean() - 1.0)
        .fillna(0.0)
    )
    df["discount_flag"] = df["discount_flag"].astype(int)

    # Target in log space
    df[TARGET_COL] = np.log1p(df["quantity"].clip(lower=0))

    # Encode product_id as category for LightGBM
    df["product_id"] = df["product_id"].astype("category")

    return df


def feature_columns(include_categorical: bool = True) -> list[str]:
    cols = list(FEATURE_COLS_BASE)
    if include_categorical:
        cols += list(CATEGORICAL_COLS)
    return cols
