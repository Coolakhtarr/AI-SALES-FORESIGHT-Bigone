"""
SQLite bootstrap + query helpers.

The schema mirrors the Supabase schema from the original FastAPI scaffold, minus
auth/RLS (we're a single-org local demo). All access goes through the helpers
in this file so we have one place to swap the DB engine later if needed.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, Sequence

from core.settings import DB_PATH, DEFAULT_ORG_ID, DEFAULT_ORG_NAME, ensure_dirs


# ---------- Connection management ----------

@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row factory and FK enforcement on."""
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, isolation_level=None)  # autocommit; we use transactions explicitly
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def execute(sql: str, params: Sequence[Any] | None = None) -> None:
    with connect() as conn:
        conn.execute(sql, params or ())


def executemany(sql: str, seq_of_params: Iterable[Sequence[Any]]) -> None:
    with connect() as conn:
        conn.executemany(sql, seq_of_params)


def fetchall(sql: str, params: Sequence[Any] | None = None) -> list[sqlite3.Row]:
    with connect() as conn:
        return list(conn.execute(sql, params or ()).fetchall())


def fetchone(sql: str, params: Sequence[Any] | None = None) -> sqlite3.Row | None:
    with connect() as conn:
        return conn.execute(sql, params or ()).fetchone()


def execute_returning(sql: str, params: Sequence[Any] | None = None) -> sqlite3.Row | None:
    """Run INSERT/UPDATE with RETURNING and return the first row (or None)."""
    with connect() as conn:
        cur = conn.execute(sql, params or ())
        row = cur.fetchone()
        return row


# ---------- Schema bootstrap ----------

SCHEMA = """
CREATE TABLE IF NOT EXISTS organizations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    default_lead_time_days INTEGER NOT NULL DEFAULT 14,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS suppliers (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    email TEXT,
    whatsapp_number TEXT,
    lead_time_days INTEGER DEFAULT 14,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS products (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    external_product_id TEXT,
    name TEXT NOT NULL,
    category TEXT,
    unit_cost REAL,
    supplier_id TEXT REFERENCES suppliers(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(org_id, external_product_id)
);

CREATE TABLE IF NOT EXISTS sales (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    location TEXT,
    discount_flag INTEGER NOT NULL DEFAULT 0,
    order_id TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS sales_org_date_idx ON sales (org_id, date);
CREATE INDEX IF NOT EXISTS sales_org_product_idx ON sales (org_id, product_id);

CREATE TABLE IF NOT EXISTS inventory_snapshots (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    stock_qty REAL NOT NULL,
    location TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS inv_org_product_idx ON inventory_snapshots (org_id, product_id);

CREATE TABLE IF NOT EXISTS calendar (
    date TEXT PRIMARY KEY,
    week INTEGER,
    month INTEGER,
    year INTEGER,
    season TEXT,
    is_holiday INTEGER DEFAULT 0,
    festival_name TEXT
);

CREATE TABLE IF NOT EXISTS forecasts (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    predicted_qty REAL NOT NULL,
    lower_qty REAL,
    upper_qty REAL,
    model_version TEXT NOT NULL,
    model_run_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS forecasts_org_product_idx ON forecasts (org_id, product_id, date);

CREATE TABLE IF NOT EXISTS inventory_insights (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    location TEXT,
    status TEXT NOT NULL CHECK(status IN ('reorder_now','at_risk','healthy','overstock')),
    avg_daily_demand REAL,
    demand_std REAL,
    reorder_point REAL,
    safety_stock REAL,
    revenue_at_risk REAL,
    capital_locked REAL,
    computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS inv_insights_org_status_idx ON inventory_insights (org_id, status);

CREATE TABLE IF NOT EXISTS analytics_insights (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    product_id TEXT REFERENCES products(id) ON DELETE SET NULL,
    message TEXT NOT NULL,
    metrics_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS analytics_org_type_idx ON analytics_insights (org_id, type, created_at DESC);

CREATE TABLE IF NOT EXISTS purchase_orders (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    supplier_id TEXT REFERENCES suppliers(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    total_estimated_cost REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    sent_at TEXT
);

CREATE TABLE IF NOT EXISTS purchase_order_items (
    id TEXT PRIMARY KEY,
    purchase_order_id TEXT NOT NULL REFERENCES purchase_orders(id) ON DELETE CASCADE,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    quantity REAL NOT NULL,
    estimated_unit_cost REAL,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS model_runs (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    summary_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def init_db() -> None:
    """Create tables if missing; seed the default org if not present."""
    ensure_dirs()
    with connect() as conn:
        conn.executescript(SCHEMA)
        existing = conn.execute(
            "SELECT id FROM organizations WHERE id = ?", (DEFAULT_ORG_ID,)
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO organizations (id, name, default_lead_time_days) VALUES (?, ?, ?)",
                (DEFAULT_ORG_ID, DEFAULT_ORG_NAME, 14),
            )


def get_default_org_id() -> str:
    return DEFAULT_ORG_ID
