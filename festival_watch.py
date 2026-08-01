"""
Festival-watch: looks ahead N days, finds any product that historically
spiked in the same festival window last year, flags it as an early reorder
reminder. Generic forecasters miss lunar-calendar festivals unless told.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Optional

import pandas as pd

from core import db
from core.settings import DEFAULT_ORG_ID, get_analytics_config
from analytics.trend import _write_insights


def run(org_id: Optional[str] = None) -> dict:
    org_id = org_id or DEFAULT_ORG_ID
    cfg = get_analytics_config()

    today = pd.Timestamp.today().normalize()
    horizon = today + pd.Timedelta(days=cfg.festival_lookahead_days)

    upcoming = db.fetchall(
        """SELECT date, festival_name FROM calendar
           WHERE festival_name IS NOT NULL
             AND date >= ? AND date <= ?""",
        (today.strftime("%Y-%m-%d"), horizon.strftime("%Y-%m-%d")),
    )
    if not upcoming:
        return {"insights_written": 0, "message": "No festivals in the next 21 days"}

    sales = db.fetchall(
        "SELECT product_id, date, quantity FROM sales WHERE org_id = ?", (org_id,)
    )
    products = db.fetchall("SELECT id, name FROM products WHERE org_id = ?", (org_id,))
    name_map = {p["id"]: p["name"] for p in products}
    if not sales:
        return {"insights_written": 0, "message": "No sales data"}

    df = pd.DataFrame([dict(r) for r in sales])
    df["date"] = pd.to_datetime(df["date"])

    records = []
    for festival in upcoming:
        festival_date = pd.Timestamp(festival["date"])
        last_year_window = df[
            (df["date"] >= festival_date - pd.Timedelta(days=372))
            & (df["date"] <= festival_date - pd.Timedelta(days=358))
        ]
        if last_year_window.empty:
            continue
        baseline = df[df["date"] < festival_date - pd.Timedelta(days=372)]
        for product_id, festival_group in last_year_window.groupby("product_id"):
            product_baseline = baseline[baseline["product_id"] == product_id]
            if product_baseline.empty:
                continue
            festival_daily_avg = festival_group["quantity"].sum() / 14
            unique_days = product_baseline["date"].dt.date.nunique()
            baseline_daily_avg = (
                product_baseline["quantity"].sum() / max(unique_days, 1)
            )
            if baseline_daily_avg == 0:
                continue
            spike_ratio = festival_daily_avg / baseline_daily_avg
            if spike_ratio < cfg.festival_min_spike_ratio:
                continue
            days_until = int((festival_date - today).days)
            name = name_map.get(product_id, "This product")
            records.append({
                "id": str(uuid.uuid4()),
                "org_id": org_id,
                "type": "festival_watch",
                "product_id": str(product_id),
                "message": (
                    f"{festival['festival_name']} is in {days_until} days. {name} sold "
                    f"~{spike_ratio:.1f}× its normal daily volume around this festival last year — "
                    f"consider reordering ahead of the rush."
                ),
                "metrics_json": json.dumps({
                    "festival_name": festival["festival_name"],
                    "festival_date": festival["date"],
                    "spike_ratio": float(spike_ratio),
                    "days_until": days_until,
                }),
            })

    _write_insights(records)
    return {"insights_written": len(records)}
