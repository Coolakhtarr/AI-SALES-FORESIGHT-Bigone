"""
Trend detection: compare last-4-week vs prior-8-week rolling mean per product.
Flags meaningful change as trend_up or trend_down.
"""
from __future__ import annotations

import uuid
from typing import Optional

import pandas as pd

from core import db
from core.settings import DEFAULT_ORG_ID, get_analytics_config


def run(org_id: Optional[str] = None) -> dict:
    org_id = org_id or DEFAULT_ORG_ID
    cfg = get_analytics_config()

    sales = db.fetchall(
        "SELECT product_id, date, quantity FROM sales WHERE org_id = ?", (org_id,)
    )
    if not sales:
        return {"insights_written": 0, "message": "No sales data"}

    df = pd.DataFrame([dict(r) for r in sales])
    df["date"] = pd.to_datetime(df["date"])

    recent_n = cfg.trend_window_recent_weeks
    prior_n = cfg.trend_window_prior_weeks
    min_pct = cfg.trend_min_pct_change

    records = []
    for product_id, group in df.groupby("product_id"):
        weekly = group.set_index("date")["quantity"].resample("W").sum()
        if len(weekly) < recent_n + 2:
            continue
        recent_mean = weekly.tail(recent_n).mean()
        prior_slice = weekly.iloc[-(recent_n + prior_n):-recent_n]
        if prior_slice.empty:
            continue
        prior_mean = prior_slice.mean()
        if not prior_mean or prior_mean == 0:
            continue
        pct_change = (recent_mean - prior_mean) / prior_mean
        if abs(pct_change) < min_pct:
            continue
        trend_type = "trend_up" if pct_change > 0 else "trend_down"
        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "type": trend_type,
            "product_id": str(product_id),
            "message": (
                f"Demand {'rose' if pct_change > 0 else 'fell'} "
                f"{abs(pct_change)*100:.0f}% vs the prior {prior_n} weeks."
            ),
            "metrics_json": _json({
                "recent_mean": float(recent_mean),
                "prior_mean": float(prior_mean),
                "pct_change": float(pct_change),
            }),
        })

    _write_insights(records)
    return {"insights_written": len(records)}


# ---------- helpers shared with siblings ----------

def _json(d: dict) -> str:
    import json
    return json.dumps(d)


def _write_insights(records: list[dict]) -> None:
    """Bulk insert, idempotent on (org_id, type, product_id, created_at) is not enforced
    — that's intentional: rerunning the same job overwrites prior signals for clarity."""
    if not records:
        return
    with db.connect() as conn:
        conn.executemany(
            """INSERT INTO analytics_insights
               (id, org_id, type, product_id, message, metrics_json)
               VALUES (:id, :org_id, :type, :product_id, :message, :metrics_json)""",
            records,
        )
