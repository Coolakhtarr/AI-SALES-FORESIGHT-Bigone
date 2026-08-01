"""
Market-basket bundle detection: find product pairs that co-occur in the
same order_id more often than chance. Uses support + co-occurrence count
thresholds to filter noise.
"""
from __future__ import annotations

import json
import uuid
from collections import Counter
from itertools import combinations
from typing import Optional

import pandas as pd

from core import db
from core.settings import DEFAULT_ORG_ID, get_analytics_config
from analytics.trend import _write_insights


def run(org_id: Optional[str] = None) -> dict:
    org_id = org_id or DEFAULT_ORG_ID
    cfg = get_analytics_config()

    sales = db.fetchall(
        "SELECT product_id, order_id FROM sales WHERE org_id = ? AND order_id IS NOT NULL",
        (org_id,),
    )
    products = db.fetchall("SELECT id, name FROM products WHERE org_id = ?", (org_id,))
    if not sales:
        return {"insights_written": 0, "message": "No sales data"}
    name_map = {p["id"]: p["name"] for p in products}

    df = pd.DataFrame([dict(r) for r in sales]).dropna(subset=["order_id"])
    if df.empty:
        return {"insights_written": 0, "message": "No order_id data — bundle detection needs order_id populated on sales rows"}

    pair_counts: Counter = Counter()
    for _order_id, group in df.groupby("order_id"):
        unique_products = sorted(set(group["product_id"]))
        for a, b in combinations(unique_products, 2):
            pair_counts[(a, b)] += 1

    total_orders = df["order_id"].nunique()
    records = []
    for (a, b), co_count in pair_counts.most_common(cfg.bundle_top_n * 3):
        support = co_count / total_orders
        if support < cfg.bundle_min_support or co_count < cfg.bundle_min_cooccurrence:
            continue
        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "type": "bundle",
            "product_id": str(a),
            "message": (
                f"{name_map.get(a, 'Product A')} and {name_map.get(b, 'Product B')} "
                f"are bought together in {support*100:.0f}% of orders that include either — "
                f"consider bundling them or placing them near each other."
            ),
            "metrics_json": json.dumps({
                "related_product_id": str(b),
                "co_occurrence_count": int(co_count),
                "support": float(support),
            }),
        })
        if len(records) >= cfg.bundle_top_n:
            break

    _write_insights(records)
    return {"insights_written": len(records)}
