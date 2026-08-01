"""
Cannibalization detection: pairwise weekly-sales correlations within a category.
Flags pairs whose weekly movement is meaningfully negative — a hypothesis
worth checking, not a fact, since correlation isn't causation.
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
        "SELECT product_id, date, quantity FROM sales WHERE org_id = ?", (org_id,)
    )
    products = db.fetchall("SELECT id, name, category FROM products WHERE org_id = ?", (org_id,))
    if not sales or not products:
        return {"insights_written": 0, "message": "No sales/product data"}

    category_map = {p["id"]: p.get("category") for p in products}
    name_map = {p["id"]: p["name"] for p in products}

    df = pd.DataFrame([dict(r) for r in sales])
    df["date"] = pd.to_datetime(df["date"])

    weekly_by_product: dict[str, pd.Series] = {}
    for product_id, group in df.groupby("product_id"):
        weekly = group.set_index("date")["quantity"].resample("W").sum()
        if len(weekly) >= cfg.cannibalization_min_weeks:
            weekly_by_product[product_id] = weekly

    records = []
    product_ids = list(weekly_by_product.keys())
    for i, pid_a in enumerate(product_ids):
        for pid_b in product_ids[i + 1:]:
            if category_map.get(pid_a) != category_map.get(pid_b) or category_map.get(pid_a) is None:
                continue
            joined = pd.concat(
                [weekly_by_product[pid_a], weekly_by_product[pid_b]], axis=1, join="inner"
            )
            if len(joined) < cfg.cannibalization_min_weeks:
                continue
            joined.columns = ["a", "b"]
            corr = joined["a"].corr(joined["b"])
            if corr is None or corr > cfg.cannibalization_min_corr:
                continue
            records.append({
                "id": str(uuid.uuid4()),
                "org_id": org_id,
                "type": "cannibalization",
                "product_id": str(pid_a),
                "message": (
                    f"{name_map.get(pid_a, 'Product A')} and {name_map.get(pid_b, 'Product B')} "
                    f"tend to move in opposite directions week to week (correlation {corr:.2f}) — "
                    f"worth checking whether one is cannibalizing the other's demand."
                ),
                "metrics_json": json.dumps({
                    "related_product_id": str(pid_b),
                    "correlation": float(corr),
                }),
            })

    _write_insights(records)
    return {"insights_written": len(records)}
