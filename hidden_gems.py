"""
Hidden gems: products with steady demand, above-median margin, but outside
the top 20% by volume — reliable earners that aren't obvious bestsellers.
"""
from __future__ import annotations

import json
import uuid
from typing import Optional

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
    products = db.fetchall(
        "SELECT id, name, unit_cost FROM products WHERE org_id = ?", (org_id,)
    )
    if not sales:
        return {"insights_written": 0, "message": "No sales data"}

    cost_map = {p["id"]: p.get("unit_cost") for p in products}
    name_map = {p["id"]: p["name"] for p in products}

    df = pd.DataFrame([dict(r) for r in sales])
    df["date"] = pd.to_datetime(df["date"])

    per_product = []
    for product_id, group in df.groupby("product_id"):
        weekly = group.set_index("date")["quantity"].resample("W").sum()
        if len(weekly) < cfg.hidden_gem_min_weeks or weekly.mean() == 0:
            continue
        cv = float(weekly.std() / weekly.mean())
        total_qty = float(group["quantity"].sum())
        avg_price = float(group["price"].mean())
        unit_cost = cost_map.get(product_id)
        margin_per_unit = (
            float(avg_price - unit_cost)
            if unit_cost is not None and not pd.isna(unit_cost)
            else avg_price
        )
        per_product.append({
            "product_id": product_id,
            "cv": cv,
            "total_qty": total_qty,
            "margin_per_unit": margin_per_unit,
        })

    if len(per_product) < cfg.hidden_gem_min_products:
        return {"insights_written": 0, "message": "Need at least 5 products with sufficient history"}

    stats_df = pd.DataFrame(per_product)
    median_margin = float(stats_df["margin_per_unit"].median())
    top20_cutoff = float(stats_df["total_qty"].quantile(cfg.hidden_gem_top20_quantile))
    steady_cutoff = float(stats_df["cv"].quantile(cfg.hidden_gem_steady_quantile))

    candidates = stats_df[
        (stats_df["cv"] <= steady_cutoff)
        & (stats_df["margin_per_unit"] >= median_margin)
        & (stats_df["total_qty"] < top20_cutoff)
    ]

    records = []
    for _, row in candidates.iterrows():
        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "type": "hidden_gem",
            "product_id": str(row["product_id"]),
            "message": (
                f"{name_map.get(row['product_id'], 'This product')} sells steadily week to week "
                f"with above-average margin, but isn't one of your top sellers — it may be worth "
                f"more promotion or better shelf placement."
            ),
            "metrics_json": json.dumps({
                "demand_steadiness_cv": float(row["cv"]),
                "margin_per_unit": float(row["margin_per_unit"]),
                "total_qty": float(row["total_qty"]),
            }),
        })

    _write_insights(records)
    return {"insights_written": len(records)}
