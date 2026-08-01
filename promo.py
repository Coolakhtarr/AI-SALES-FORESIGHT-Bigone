"""
Promo impact: per-product, compare weekly margin (or revenue) during
discount_flag=True periods vs the rest. Margin is used if unit_cost is
present; otherwise revenue is the proxy.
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
        "SELECT product_id, date, quantity, price, discount_flag FROM sales WHERE org_id = ?",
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
    df["discount_flag"] = df["discount_flag"].astype(bool)

    records = []
    for product_id, group in df.groupby("product_id"):
        promo = group[group["discount_flag"]]
        non_promo = group[~group["discount_flag"]]
        if promo.empty or non_promo.empty:
            continue

        unit_cost = cost_map.get(product_id)
        label, promo_avg = _weekly_metric(promo, unit_cost)
        _, non_promo_avg = _weekly_metric(non_promo, unit_cost)

        if non_promo_avg == 0 or non_promo_avg is None:
            continue
        pct_change = (promo_avg - non_promo_avg) / abs(non_promo_avg)

        if pct_change > cfg.promo_effect_threshold:
            message = (
                f"Promotions on this product increased average weekly {label} by "
                f"{pct_change*100:.0f}%."
            )
        elif pct_change < -cfg.promo_effect_threshold:
            message = (
                f"Promotions on this product decreased average weekly {label} by "
                f"{abs(pct_change)*100:.0f}% despite any unit-volume gains."
            )
        else:
            message = (
                f"Promotions on this product had little net effect on {label} "
                f"({pct_change*100:+.0f}%)."
            )

        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "type": "promo_impact",
            "product_id": str(product_id),
            "message": message,
            "metrics_json": json.dumps({
                "metric": label,
                "promo_avg": float(promo_avg),
                "non_promo_avg": float(non_promo_avg),
                "pct_change": float(pct_change),
            }),
        })

    _write_insights(records)
    return {"insights_written": len(records)}


def _weekly_metric(g: pd.DataFrame, unit_cost) -> tuple[str, float]:
    g = g.set_index("date")
    if unit_cost is not None and not pd.isna(unit_cost):
        g["margin"] = g["quantity"] * (g["price"] - unit_cost)
        metric = g["margin"].resample("W").sum()
        return "margin", float(metric.mean()) if len(metric) else 0.0
    g["revenue"] = g["quantity"] * g["price"]
    metric = g["revenue"].resample("W").sum()
    return "revenue", float(metric.mean()) if len(metric) else 0.0
