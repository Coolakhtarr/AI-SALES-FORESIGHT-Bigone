"""
Purchase order generation. Turns every 'reorder_now' product into a draft
PO grouped by supplier, with quantity = reorder_point + safety_stock.
"""
from __future__ import annotations

import uuid
from typing import Optional

from core import db
from core.settings import DEFAULT_ORG_ID


def generate_drafts(org_id: Optional[str] = None) -> dict:
    """Generate draft POs from current inventory risk scoring."""
    org_id = org_id or DEFAULT_ORG_ID

    risk_rows = db.fetchall(
        """SELECT product_id, reorder_point, safety_stock, avg_daily_demand
           FROM inventory_insights
           WHERE org_id = ? AND status = 'reorder_now'""",
        (org_id,),
    )
    if not risk_rows:
        return {"purchase_orders": [], "message": "No products currently need reordering"}

    product_ids = [r["product_id"] for r in risk_rows]
    placeholders = ",".join("?" * len(product_ids))
    products = db.fetchall(
        f"SELECT id, name, unit_cost, supplier_id FROM products "
        f"WHERE org_id = ? AND id IN ({placeholders})",
        [org_id, *product_ids],
    )
    product_map = {p["id"]: dict(p) for p in products}

    # Group products by supplier (None becomes "Unassigned")
    groups: dict[Optional[str], list[tuple[dict, dict]]] = {}
    for row in risk_rows:
        product = product_map.get(row["product_id"])
        if not product:
            continue
        groups.setdefault(product.get("supplier_id"), []).append((dict(row), product))

    created = []
    with db.connect() as conn:
        for supplier_id, items in groups.items():
            po_id = str(uuid.uuid4())
            conn.execute(
                """INSERT INTO purchase_orders (id, org_id, supplier_id, status, total_estimated_cost)
                   VALUES (?, ?, ?, 'draft', 0)""",
                (po_id, org_id, supplier_id),
            )

            line_items = []
            total_cost = 0.0
            for risk, product in items:
                order_qty = round((risk["reorder_point"] or 0) + (risk["safety_stock"] or 0))
                order_qty = max(int(order_qty), 1)
                unit_cost = product.get("unit_cost") or 0
                total_cost += order_qty * unit_cost
                line_items.append({
                    "id": str(uuid.uuid4()),
                    "purchase_order_id": po_id,
                    "product_id": product["id"],
                    "quantity": float(order_qty),
                    "estimated_unit_cost": unit_cost,
                    "reason": (
                        f"Reorder point reached — ~{risk['avg_daily_demand']:.1f} "
                        f"units/day average demand"
                    ),
                })

            conn.executemany(
                """INSERT INTO purchase_order_items
                   (id, purchase_order_id, product_id, quantity, estimated_unit_cost, reason)
                   VALUES (:id, :purchase_order_id, :product_id, :quantity, :estimated_unit_cost, :reason)""",
                line_items,
            )
            conn.execute(
                "UPDATE purchase_orders SET total_estimated_cost = ? WHERE id = ?",
                (total_cost, po_id),
            )
            created.append({
                "purchase_order_id": po_id,
                "supplier_id": supplier_id,
                "line_items": len(line_items),
                "total_estimated_cost": total_cost,
            })

    return {"purchase_orders": created, "drafts_created": len(created)}


def list_orders(org_id: Optional[str] = None) -> list[dict]:
    org_id = org_id or DEFAULT_ORG_ID
    orders = db.fetchall(
        """SELECT po.id, po.status, po.total_estimated_cost, po.created_at,
                  s.name AS supplier_name
           FROM purchase_orders po
           LEFT JOIN suppliers s ON s.id = po.supplier_id
           WHERE po.org_id = ?
           ORDER BY po.created_at DESC""",
        (org_id,),
    )
    return [dict(o) for o in orders]


def get_order_detail(order_id: str) -> dict | None:
    po = db.fetchone(
        """SELECT po.*, s.name AS supplier_name
           FROM purchase_orders po
           LEFT JOIN suppliers s ON s.id = po.supplier_id
           WHERE po.id = ?""",
        (order_id,),
    )
    if not po:
        return None
    items = db.fetchall(
        """SELECT i.quantity, i.estimated_unit_cost, i.reason, p.name AS product_name
           FROM purchase_order_items i
           JOIN products p ON p.id = i.product_id
           WHERE i.purchase_order_id = ?""",
        (order_id,),
    )
    return {"order": dict(po), "items": [dict(it) for it in items]}
