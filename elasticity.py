"""
Price elasticity: log-log OLS regression per product.
  log(qty) = a + b * log(price)        (b = elasticity estimate)

Interpretation:
  b < -1   → elastic (demand very price-sensitive)
  -1 < b < 0 → inelastic (some room to raise price)
  b >= 0   → unreliable / not enough price variation, skip
"""
from __future__ import annotations

import json
import uuid
from typing import Optional

import numpy as np
import pandas as pd

from core import db
from core.settings import DEFAULT_ORG_ID, get_analytics_config
from analytics.trend import _write_insights


def run(org_id: Optional[str] = None) -> dict:
    org_id = org_id or DEFAULT_ORG_ID
    cfg = get_analytics_config()

    sales = db.fetchall(
        "SELECT product_id, date, quantity, price FROM sales WHERE org_id = ?",
        (org_id,),
    )
    products = db.fetchall("SELECT id, name FROM products WHERE org_id = ?", (org_id,))
    if not sales:
        return {"insights_written": 0, "message": "No sales data"}
    name_map = {p["id"]: p["name"] for p in products}

    df = pd.DataFrame([dict(r) for r in sales])
    df["date"] = pd.to_datetime(df["date"])

    records = []
    for product_id, group in df.groupby("product_id"):
        weekly = (
            group.set_index("date")
            .resample("W")
            .agg({"quantity": "sum", "price": "mean"})
            .dropna()
        )
        weekly = weekly[(weekly["quantity"] > 0) & (weekly["price"] > 0)]
        if weekly["price"].nunique() < cfg.elasticity_min_price_points:
            continue

        slope, intercept = np.polyfit(np.log(weekly["price"]), np.log(weekly["quantity"]), 1)
        if cfg.elasticity_skip_non_negative_slope and slope >= 0:
            continue

        if slope < -1:
            interpretation = (
                "Demand is quite sensitive to price — raising price would likely reduce total revenue."
            )
        else:
            interpretation = (
                "Demand is relatively stable across the prices you've charged — "
                "there may be room to raise price without losing much volume."
            )

        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "type": "elasticity",
            "product_id": str(product_id),
            "message": f"Estimated price elasticity is {slope:.2f}. {interpretation}",
            "metrics_json": json.dumps({
                "elasticity": float(slope),
                "intercept": float(intercept),
                "weeks_used": int(len(weekly)),
            }),
        })

    _write_insights(records)
    return {"insights_written": len(records)}
