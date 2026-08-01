"""
Multi-location stock rebalancing. Compares each location's days-of-cover
for a product and suggests moving units from surplus locations to deficit
locations — cheaper than a fresh purchase order when the imbalance is real.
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
        "SELECT product_id, date, quantity, location FROM sales WHERE org_id = ? AND location IS NOT NULL",
        (org_id,),
    )
    stock = db.fetchall(
        "SELECT product_id, date, stock_qty, location FROM inventory_snapshots WHERE org_id = ? AND location IS NOT NULL",
        (org_id,),
    )
    if not sales or not stock:
        return {"insights_written": 0, "message": "Need both sales and inventory data"}
    products = db.fetchall("SELECT id, name FROM products WHERE org_id = ?", (org_id,))
    name_map = {p["id"]: p["name"] for p in products}

    sales_df = pd.DataFrame([dict(r) for r in sales])
    stock_df = pd.DataFrame([dict(r) for r in stock])
    if sales_df.empty or stock_df.empty:
        return {"insights_written": 0, "message": "No multi-location data"}

    sales_df["date"] = pd.to_datetime(sales_df["date"])
    cutoff = sales_df["date"].max() - pd.Timedelta(days=cfg.rebalance_lookback_days)
    recent = sales_df[sales_df["date"] >= cutoff]

    stock_df["date"] = pd.to_datetime(stock_df["date"])
    latest_stock = stock_df.sort_values("date").groupby(["product_id", "location"]).tail(1)

    records = []
    for product_id, group in recent.groupby("product_id"):
        by_location = group.groupby("location")["quantity"].sum() / cfg.rebalance_lookback_days
        product_stock = (
            latest_stock[latest_stock["product_id"] == product_id].set_index("location")["stock_qty"]
        )
        if len(by_location) < 2 or len(product_stock) < 2:
            continue

        cover_days = {}
        for loc in set(by_location.index) & set(product_stock.index):
            demand = by_location.get(loc, 0)
            stock_qty = product_stock.get(loc, 0)
            cover_days[loc] = (stock_qty / demand) if demand > 0 else float("inf")
        if len(cover_days) < 2:
            continue

        surplus_loc = max(cover_days, key=cover_days.get)
        deficit_loc = min(cover_days, key=cover_days.get)
        if (
            surplus_loc == deficit_loc
            or cover_days[surplus_loc] < cfg.rebalance_min_cover_days_surplus
            or cover_days[deficit_loc] > cfg.rebalance_max_cover_days_deficit
        ):
            continue

        transfer_qty = round((product_stock[surplus_loc] - product_stock[deficit_loc]) / 2)
        if transfer_qty <= 0:
            continue

        name = name_map.get(product_id, "This product")
        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "type": "rebalance",
            "product_id": str(product_id),
            "message": (
                f"{name} has {cover_days[surplus_loc]:.0f} days of cover at {surplus_loc} but only "
                f"{cover_days[deficit_loc]:.0f} at {deficit_loc}. Consider transferring ~{transfer_qty} units "
                f"from {surplus_loc} to {deficit_loc} instead of placing a new order."
            ),
            "metrics_json": json.dumps({
                "surplus_location": surplus_loc,
                "deficit_location": deficit_loc,
                "surplus_cover_days": float(cover_days[surplus_loc]),
                "deficit_cover_days": float(cover_days[deficit_loc]),
                "suggested_transfer_qty": int(transfer_qty),
            }),
        })

    _write_insights(records)
    return {"insights_written": len(records)}
