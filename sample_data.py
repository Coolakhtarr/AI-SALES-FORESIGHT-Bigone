"""
Generates a realistic ~12-month retail dataset on first run, so a fresh
install of the app shows non-trivial output without any signup or upload.

Pattern is deliberately mixed so every analytics job has at least one
case worth flagging:

  - 30 products across 3 categories (Apparel, Grocery, Home) and 2 locations
  - weekday > weekend pattern
  - mild upward seasonal trend
  - one festival spike (Oct 20, Diwali-like) lifting Apparel + Home
  - one product (P029) with a strong price-elasticity story (price cut → big lift)
  - one product (P014) in steady decline → trend_down job catches it
  - one overstocked product (P007) → risk job flags it
  - weekly inventory snapshots

Sales figures are deterministic via a fixed RNG seed so reruns reproduce.
"""
from __future__ import annotations

import math
import random
import uuid
from datetime import date, timedelta
from typing import List

from core import db
from core.settings import DEFAULT_ORG_ID

RNG_SEED = 42
HISTORY_DAYS = 365
CATEGORIES = ["Apparel", "Grocery", "Home"]
LOCATIONS = ["Store-Mumbai", "Store-Delhi"]


PRODUCTS_SPEC: List[dict] = [
    # name, category, base_daily_qty (weekday), base_price, optional story
    ("Cotton T-Shirt",       "Apparel", 12, 499,  None),
    ("Denim Jeans",          "Apparel",  6, 1499, None),
    ("Hooded Sweatshirt",    "Apparel",  5, 1799, None),
    ("Summer Dress",         "Apparel",  4, 1299, None),
    ("Formal Shirt",         "Apparel",  7, 1099, None),
    ("Sneakers Classic",     "Apparel",  3, 2999, None),
    ("Woolen Muffler",       "Apparel",  3, 599,  "overstock"),  # overstocked
    ("Silk Scarf",           "Apparel",  2, 999,  None),
    ("Basmati Rice 5kg",     "Grocery", 18, 599,  None),
    ("Sunflower Oil 1L",     "Grocery", 16, 199,  None),
    ("Whole Wheat Atta 5kg", "Grocery", 14, 349,  None),
    ("Toor Dal 1kg",         "Grocery", 11, 159,  None),
    ("Green Tea 250g",       "Grocery",  9, 299,  None),
    ("Dark Chocolate Bar",   "Grocery", 13, 120,  "decline"),   # declining trend
    ("Honey 500g",           "Grocery",  7, 449,  None),
    ("Almonds 200g",         "Grocery",  6, 549,  None),
    ("Ceramic Dinner Set",   "Home",     2, 3499, None),
    ("Bed Sheet King",       "Home",     3, 1599, None),
    ("Pressure Cooker 5L",   "Home",     2, 2899, None),
    ("Non-stick Pan",        "Home",     4, 1299, None),
    ("Table Lamp",           "Home",     3, 899,  None),
    ("Yoga Mat",             "Home",     5, 799,  None),
    ("Storage Box Set",      "Home",     6, 599,  None),
    ("Steel Water Bottle",   "Home",     8, 349,  None),
    ("Floor Cleaner 1L",     "Home",     9, 199,  None),
    ("Air Freshener",        "Home",    10, 249,  None),
    ("Curtain Pair",         "Home",     2, 1299, None),
    ("Wall Clock",           "Home",     2, 799,  None),
    ("Smart LED Bulb",       "Home",     7, 299,  "elastic"),   # price-elasticity story
    ("Scented Candle",       "Home",     4, 599,  None),
]
assert len(PRODUCTS_SPEC) == 30


# ---------- Calendar ----------

def seed_calendar(today: date) -> None:
    """Insert one row per day for HISTORY_DAYS, with festival annotation."""
    rows = []
    for i in range(HISTORY_DAYS + 28):  # +28 so future forecasts have calendar
        d = today - timedelta(days=HISTORY_DAYS) + timedelta(days=i)
        festival = None
        # Diwali-like festival: Oct 20 — fixed for the synthetic dataset
        if d.month == 10 and d.day == 20:
            festival = "Diwali"
        rows.append((
            d.isoformat(),
            d.isocalendar()[1],
            d.month,
            d.year,
            _season(d.month),
            1 if festival else 0,
            festival,
        ))
    db.executemany(
        "INSERT OR REPLACE INTO calendar (date, week, month, year, season, is_holiday, festival_name) VALUES (?,?,?,?,?,?,?)",
        rows,
    )


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


# ---------- Suppliers + products ----------

def seed_suppliers() -> dict[str, str]:
    """Create a few suppliers, return name -> id map."""
    suppliers = [
        ("Wholesale Apparel Co.", "apparel@wholesale.example", "+919876500001", 14),
        ("Daily Fresh Distributors", "orders@dailyfresh.example", "+919876500002", 7),
        ("Home Essentials Ltd.", "support@homeessentials.example", "+919876500003", 21),
    ]
    name_to_id = {}
    for name, email, whatsapp, lead in suppliers:
        sid = str(uuid.uuid4())
        name_to_id[name] = sid
        db.execute(
            "INSERT INTO suppliers (id, org_id, name, email, whatsapp_number, lead_time_days) VALUES (?,?,?,?,?,?)",
            (sid, DEFAULT_ORG_ID, name, email, whatsapp, lead),
        )
    return name_to_id


def _supplier_for_category(suppliers: dict[str, str], category: str) -> str:
    return {
        "Apparel": suppliers["Wholesale Apparel Co."],
        "Grocery": suppliers["Daily Fresh Distributors"],
        "Home": suppliers["Home Essentials Ltd."],
    }[category]


def seed_products(suppliers: dict[str, str]) -> dict[str, str]:
    """Return external_product_id -> uuid map."""
    id_map = {}
    for i, (name, category, _base_qty, _base_price, _story) in enumerate(PRODUCTS_SPEC, start=1):
        ext_id = f"P{i:03d}"
        pid = str(uuid.uuid4())
        id_map[ext_id] = pid
        unit_cost = _unit_cost(_base_price_for(name, category))
        supplier_id = _supplier_for_category(suppliers, category)
        db.execute(
            "INSERT INTO products (id, org_id, external_product_id, name, category, unit_cost, supplier_id) "
            "VALUES (?,?,?,?,?,?,?)",
            (pid, DEFAULT_ORG_ID, ext_id, name, category, unit_cost, supplier_id),
        )
    return id_map


def _base_price_for(name: str, category: str) -> float:
    for n, c, _q, p, _s in PRODUCTS_SPEC:
        if n == name and c == category:
            return p
    raise KeyError(name)


def _unit_cost(price: float) -> float:
    """Cost ~55% of retail on average, with a bit of noise."""
    return round(price * 0.55 * random.uniform(0.92, 1.08), 2)


# ---------- Sales ----------

def seed_sales(today: date, product_ids: dict[str, str]) -> int:
    """Generate daily sales rows for HISTORY_DAYS for every product."""
    rng = random.Random(RNG_SEED)
    sales_rows = []
    order_counter = 1000
    location_split = [0.55, 0.45]  # Mumbai gets the larger share

    # Pre-index product metadata for fast lookup
    product_meta = {}
    for i, (name, category, base_qty, base_price, story) in enumerate(PRODUCTS_SPEC, start=1):
        ext_id = f"P{i:03d}"
        product_meta[ext_id] = {
            "id": product_ids[ext_id],
            "name": name,
            "category": category,
            "base_qty": base_qty,
            "base_price": base_price,
            "story": story,
        }

    for d_offset in range(HISTORY_DAYS):
        d = today - timedelta(days=HISTORY_DAYS - 1 - d_offset)
        weekday = d.weekday()  # 0=Mon
        # Weekend lift: Sun > Sat > weekdays
        weekday_mult = 1.0
        if weekday == 5:
            weekday_mult = 1.25
        elif weekday == 6:
            weekday_mult = 1.40

        # Gentle upward seasonal trend (~15% over the year)
        trend_mult = 1.0 + 0.15 * (d_offset / HISTORY_DAYS)

        # Diwali spike: days 290-300 (mid-October)
        festival_mult = 1.0
        if 290 <= d_offset <= 300:
            festival_mult = 2.5 if (d.day % 7) in (0, 1) else 2.0

        for ext_id, meta in product_meta.items():
            story = meta["story"]

            # Decline story: multiply by 0.7^year_fraction
            if story == "decline":
                trend_mult_p = max(0.4, 1.0 - 0.5 * (d_offset / HISTORY_DAYS))
            else:
                trend_mult_p = trend_mult

            # Elasticity story: 25% price cut in the back half → ~2× demand lift
            price = meta["base_price"]
            discount_flag = False
            if story == "elastic" and d_offset > HISTORY_DAYS / 2:
                price = round(price * 0.75, 2)
                discount_flag = True

            base = meta["base_qty"] * weekday_mult * trend_mult_p * festival_mult
            # Poisson-ish integer-ish noise so values stay realistic
            qty = max(0, int(round(rng.gauss(base, math.sqrt(max(base, 1)) / 2))))

            if qty == 0:
                continue

            # Split across two locations per day
            remaining = qty
            for loc_idx, loc_share in enumerate(location_split):
                if loc_idx == len(location_split) - 1:
                    loc_qty = remaining
                else:
                    loc_qty = int(round(qty * loc_share))
                    remaining -= loc_qty
                if loc_qty <= 0:
                    continue

                order_id = f"O{order_counter}" if random.random() < 0.55 else None
                if order_id is not None:
                    order_counter += 1

                sales_rows.append((
                    str(uuid.uuid4()),
                    DEFAULT_ORG_ID,
                    meta["id"],
                    d.isoformat(),
                    float(loc_qty),
                    price,
                    LOCATIONS[loc_idx],
                    1 if discount_flag else 0,
                    order_id,
                ))

    # Bulk insert in chunks (SQLite handles ~50k params/insert well, but chunking is safer)
    chunk = 1000
    for i in range(0, len(sales_rows), chunk):
        db.executemany(
            "INSERT INTO sales (id, org_id, product_id, date, quantity, price, location, discount_flag, order_id) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            sales_rows[i:i + chunk],
        )
    return len(sales_rows)


# ---------- Inventory snapshots ----------

def seed_inventory(today: date, product_ids: dict[str, str]) -> int:
    """Weekly stock snapshots per product per location."""
    # PRODUCTS_SPEC is a list of tuples; build a parallel dict by external_id.
    product_meta = {f"P{i+1:03d}": {"base_qty": spec[2], "story": spec[4]}
                    for i, spec in enumerate(PRODUCTS_SPEC)}
    rows = []
    for week_offset in range(HISTORY_DAYS // 7 + 2):
        d = today - timedelta(days=HISTORY_DAYS - 1 - week_offset * 7)
        for ext_id, meta in product_meta.items():
            for loc in LOCATIONS:
                # Base stock ~21 days of demand, with noise. Overstocked product gets 2.5×.
                base_daily = meta["base_qty"]
                mult = 2.5 if meta["story"] == "overstock" else 1.0
                stock = round(base_daily * 21 * mult * random.uniform(0.85, 1.15))
                rows.append((
                    str(uuid.uuid4()),
                    DEFAULT_ORG_ID,
                    product_ids[ext_id],
                    d.isoformat(),
                    float(stock),
                    loc,
                ))
    chunk = 500
    for i in range(0, len(rows), chunk):
        db.executemany(
            "INSERT INTO inventory_snapshots (id, org_id, product_id, date, stock_qty, location) VALUES (?,?,?,?,?,?)",
            rows[i:i + chunk],
        )
    return len(rows)


# ---------- Public entry point ----------

def seed_if_empty() -> None:
    """Top-level call from app.py: skip if data already exists, otherwise seed everything."""
    existing = db.fetchone("SELECT COUNT(*) AS n FROM products")
    if existing and existing["n"] > 0:
        return

    today = date.today()
    seed_calendar(today)
    suppliers = seed_suppliers()
    product_ids = seed_products(suppliers)
    sales_n = seed_sales(today, product_ids)
    inv_n = seed_inventory(today, product_ids)
    # Surface in stdout (Streamlit captures this in the run log) so you can
    # confirm a fresh install actually populated the DB rather than failing silently.
    print(f"[sample_data] seeded {sales_n:,} sales rows, {inv_n} inventory snapshots, 30 products")
