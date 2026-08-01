"""
Inventory risk scoring: reorder point, safety stock, status classification.

Rules-based — this is the same logic as the FastAPI version but lifted out
into pure functions that take a connection, so it's easy to test and easy
to call from a button-click "re-score" in the UI.
"""
from __future__ import annotations

import math
import uuid
from typing import Optional

import pandas as pd

from core import db
from core.settings import (
    DEFAULT_ORG_ID,
    InventoryConfig,
    get_inventory_config,
)


def score_all(org_id: Optional[str] = None, config: Optional[InventoryConfig] = None) -> dict:
    """
    Compute risk scores for every product in the org and replace the
    inventory_insights table for that org in one transaction.

    Returns a summary dict for the UI to display.
    """
    org_id = org_id or DEFAULT_ORG_ID
    config = config or get_inventory_config()

    org_row = db.fetchone(
        "SELECT default_lead_time_days FROM organizations WHERE id = ?", (org_id,)
    )
    lead_time_days = (org_row["default_lead_time_days"] if org_row else config.default_lead_time_days)

    sales = db.fetchall(
        "SELECT product_id, date, quantity, price FROM sales WHERE org_id = ?", (org_id,)
    )
    stock = db.fetchall(
        "SELECT product_id, date, stock_qty, location FROM inventory_snapshots WHERE org_id = ?",
        (org_id,),
    )
    if not sales or not stock:
        return {"message": "Need both sales and inventory data to compute risk", "products_scored": 0}

    sales_df = pd.DataFrame([dict(r) for r in sales])
    sales_df["date"] = pd.to_datetime(sales_df["date"])
    cutoff = sales_df["date"].max() - pd.Timedelta(days=90)
    recent = sales_df[sales_df["date"] >= cutoff]

    stock_df = pd.DataFrame([dict(r) for r in stock])
    stock_df["date"] = pd.to_datetime(stock_df["date"])
    latest_stock = stock_df.sort_values("date").groupby("product_id").tail(1)

    records = []
    for product_id, group in recent.groupby("product_id"):
        daily = group.groupby(group["date"].dt.date)["quantity"].sum()
        if daily.empty:
            continue
        avg_daily_demand = float(daily.mean())
        demand_std = float(daily.std()) if len(daily) > 1 else 0.0
        avg_price = float(group["price"].mean())

        # Reorder point = demand_during_lead_time + safety_stock
        # Safety stock = z * std_daily_demand * sqrt(lead_time_days)
        safety_stock = config.service_level_z * demand_std * math.sqrt(lead_time_days)
        reorder_point = avg_daily_demand * lead_time_days + safety_stock

        stock_row = latest_stock[latest_stock["product_id"] == product_id]
        if stock_row.empty:
            current_stock = 0.0
            location = None
        else:
            current_stock = float(stock_row["stock_qty"].iloc[0])
            location = stock_row["location"].iloc[0]

        healthy_upper = reorder_point * config.healthy_upper_multiplier
        overstock_threshold = 2 * (avg_daily_demand * lead_time_days)

        if current_stock <= reorder_point:
            status = "reorder_now"
        elif current_stock <= healthy_upper:
            status = "at_risk"
        elif current_stock > overstock_threshold:
            status = "overstock"
        else:
            status = "healthy"

        days_of_cover = (current_stock / avg_daily_demand) if avg_daily_demand > 0 else float("inf")
        stockout_days_at_risk = max(0.0, lead_time_days - days_of_cover)
        revenue_at_risk = stockout_days_at_risk * avg_daily_demand * avg_price
        capital_locked = (
            max(0.0, current_stock - overstock_threshold) * avg_price if status == "overstock" else 0.0
        )

        records.append({
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "product_id": product_id,
            "location": location,
            "status": status,
            "avg_daily_demand": avg_daily_demand,
            "demand_std": demand_std,
            "reorder_point": reorder_point,
            "safety_stock": safety_stock,
            "revenue_at_risk": revenue_at_risk,
            "capital_locked": capital_locked,
        })

    with db.connect() as conn:
        # Replace old scoring in one transaction so a partial failure
        # doesn't leave the UI showing half-fresh / half-stale data.
        conn.execute("DELETE FROM inventory_insights WHERE org_id = ?", (org_id,))
        if records:
            conn.executemany(
                """INSERT INTO inventory_insights
                   (id, org_id, product_id, location, status, avg_daily_demand, demand_std,
                    reorder_point, safety_stock, revenue_at_risk, capital_locked)
                   VALUES (:id,:org_id,:product_id,:location,:status,:avg_daily_demand,:demand_std,
                           :reorder_point,:safety_stock,:revenue_at_risk,:capital_locked)""",
                records,
            )

    return {"products_scored": len(records), "lead_time_days": lead_time_days}
