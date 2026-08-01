"""
Prophet forecaster, per-product. Falls back gracefully if prophet isn't
installed — returns None and the ensemble degrades to LightGBM-only.

Each Prophet model is small (one product) so storage and training are cheap.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from ml import model_store


# Soft import: if prophet isn't installed, the trainer becomes a no-op.
try:
    from prophet import Prophet  # type: ignore
    _HAS_PROPHET = True
except ImportError:
    _HAS_PROPHET = False


def is_available() -> bool:
    return _HAS_PROPHET


def train_all(
    featured: pd.DataFrame,
    run_dir: Path,
    progress_cb=None,
) -> dict[str, "ProphetModel"]:
    """
    Train a Prophet model per product. Returns a dict product_id -> ProphetModel.
    `progress_cb(idx, total, product_id)` is called after each product finishes.
    """
    if not _HAS_PROPHET:
        return {}

    # Pull a simple (date, quantity) series per product.
    series_per_product = {
        pid: g.sort_values("date")[["date", "quantity"]].rename(columns={"quantity": "y"})
        for pid, g in featured.groupby("product_id", observed=True)
    }

    out_dir = run_dir / "prophet"
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, "ProphetModel"] = {}
    total = len(series_per_product)
    for idx, (product_id, df) in enumerate(series_per_product.items(), start=1):
        if len(df) < 14:
            continue
        try:
            m = Prophet(
                weekly_seasonality=True,
                yearly_seasonality=False,
                daily_seasonality=False,
                uncertainty_samples=0,
            )
            m.fit(df)
            models[str(product_id)] = ProphetModel(product_id=str(product_id), model=m, model_dir=out_dir)
        except Exception:
            continue
        if progress_cb:
            progress_cb(idx, total, str(product_id))

    return models


def predict_all(
    models: dict[str, "ProphetModel"],
    horizon_days: int,
    last_dates: dict[str, pd.Timestamp],
) -> pd.DataFrame:
    """
    Generate `horizon_days`-day forecasts for every product with a trained Prophet model.
    """
    if not models or not _HAS_PROPHET:
        return pd.DataFrame(columns=["product_id", "date", "predicted_qty", "lower_qty", "upper_qty"])

    rows = []
    for product_id, pm in models.items():
        last_date = last_dates.get(product_id)
        if last_date is None:
            continue
        future = pm.model.make_future_dataframe(periods=horizon_days, freq="D")
        forecast = pm.model.predict(future)
        forecast = forecast[forecast["ds"] > last_date].head(horizon_days)
        for _, r in forecast.iterrows():
            rows.append({
                "product_id": product_id,
                "date": r["ds"],
                "predicted_qty": max(float(r["yhat"]), 0.0),
                "lower_qty": max(float(r["yhat_lower"]), 0.0),
                "upper_qty": max(float(r["yhat_upper"]), 0.0),
            })
    return pd.DataFrame(rows)


# ---------- Wrapper ----------

class ProphetModel:
    """Persistable wrapper around a Prophet model. We just pickle the inner model."""
    def __init__(self, product_id: str, model, model_dir: Path):
        self.product_id = product_id
        self.model = model
        self.model_dir = model_dir

    def save(self) -> Path:
        import pickle
        path = self.model_dir / f"{self.product_id}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        return path

    @classmethod
    def load(cls, product_id: str, model_dir: Path) -> Optional["ProphetModel"]:
        import pickle
        path = model_dir / f"{product_id}.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return cls(product_id=product_id, model=pickle.load(f), model_dir=model_dir)
