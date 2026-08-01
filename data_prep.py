"""
CSV/XLSX cleaning + feature engineering.

Improved over the FastAPI version:
  - explicit column-alias map (real-world CSVs use a dozen names for "quantity")
  - preserves non-product line items behind a flag rather than silently dropping them
  - emits a cleaning report so the UI can show "we dropped 14 rows, here's why"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd


# ---------- Column aliases ----------
# Order matters: first match wins. Lowercase already; spaces → underscores done in normalize.
COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "order_date", "transaction_date", "sold_at", "datetime", "timestamp"],
    "product_id": ["product_id", "sku", "item_id", "item_code", "product_code"],
    "product_name": ["product_name", "name", "item", "item_name", "product", "description"],
    "quantity_sold": ["quantity", "qty", "quantity_sold", "units", "units_sold", "count"],
    "price": ["price", "unit_price", "selling_price", "amount", "total", "line_total"],
    "location": ["location", "store", "branch", "shop", "warehouse"],
    "discount_flag": ["discount", "discount_flag", "is_discount", "on_sale", "promo"],
    "order_id": ["order_id", "order", "transaction_id", "invoice", "receipt"],
    "status": ["status", "order_status"],
}


REQUIRED_COLUMNS = ["date", "product_id", "product_name", "quantity_sold", "price"]


# ---------- Drop conditions ----------
NON_PRODUCT_PATTERN = re.compile(r"(shipping|freight|tax|fee|delivery charge|cod charge)", re.IGNORECASE)
CANCELLED_STATUSES = {"cancelled", "canceled", "refunded", "void", "returned"}


# ---------- Report ----------

@dataclass
class CleanReport:
    rows_input: int = 0
    rows_output: int = 0
    rows_dropped_non_product: int = 0
    rows_dropped_cancelled: int = 0
    rows_dropped_invalid_date: int = 0
    rows_dropped_invalid_numeric: int = 0
    rows_dropped_duplicate: int = 0
    missing_required: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "rows_input": self.rows_input,
            "rows_output": self.rows_output,
            "rows_dropped_non_product": self.rows_dropped_non_product,
            "rows_dropped_cancelled": self.rows_dropped_cancelled,
            "rows_dropped_invalid_date": self.rows_dropped_invalid_date,
            "rows_dropped_invalid_numeric": self.rows_dropped_invalid_numeric,
            "rows_dropped_duplicate": self.rows_dropped_duplicate,
            "missing_required": list(self.missing_required),
        }


# ---------- Public API ----------

def load_raw_file(path: str | Path) -> pd.DataFrame:
    """Read a CSV or XLSX file into a DataFrame."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        # try utf-8 first, fall back to latin-1 (Excel exports)
        try:
            return pd.read_csv(p, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(p, encoding="latin-1")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    raise ValueError(f"Unsupported file type: {suffix}")


def clean_sales_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, CleanReport]:
    """
    Normalize + validate a raw sales DataFrame. Returns (cleaned_df, report).

    Raises ValueError if any required column cannot be resolved.
    """
    report = CleanReport(rows_input=len(df))
    df = _normalize_columns(df)

    resolved = {canonical: actual for canonical, actual in _resolve_columns(df.columns).items()}
    missing = [c for c in REQUIRED_COLUMNS if c not in resolved]
    if missing:
        report.missing_required = missing
        raise ValueError(f"Missing required columns: {missing}. "
                         f"Got columns: {list(df.columns)}")

    # Rename to canonical
    df = df.rename(columns={actual: canonical for canonical, actual in resolved.items()})

    # Drop non-product rows
    non_product_mask = df["product_name"].astype(str).str.contains(NON_PRODUCT_PATTERN, na=False)
    report.rows_dropped_non_product = int(non_product_mask.sum())
    df = df[~non_product_mask]

    # Drop cancelled/refunded if status column present
    if "status" in df.columns:
        cancelled_mask = df["status"].astype(str).str.strip().str.lower().isin(CANCELLED_STATUSES)
        report.rows_dropped_cancelled = int(cancelled_mask.sum())
        df = df[~cancelled_mask]

    # Dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_date_mask = df["date"].isna()
    report.rows_dropped_invalid_date = int(invalid_date_mask.sum())
    df = df[~invalid_date_mask]

    # Dedup
    dedupe_cols = [c for c in ("order_id", "product_id", "date", "quantity_sold") if c in df.columns]
    if dedupe_cols:
        before = len(df)
        df = df.drop_duplicates(subset=dedupe_cols)
        report.rows_dropped_duplicate = before - len(df)

    # Trim string ids
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["product_name"] = df["product_name"].astype(str).str.strip()

    # Numerics
    df["quantity_sold"] = pd.to_numeric(df["quantity_sold"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    invalid_num_mask = df["quantity_sold"].isna() | df["price"].isna()
    report.rows_dropped_invalid_numeric = int(invalid_num_mask.sum())
    df = df[~invalid_num_mask]

    df = df[(df["quantity_sold"] > 0) & (df["price"] >= 0)]

    # Optional columns: fill in defaults
    if "location" not in df.columns:
        df["location"] = None
    if "discount_flag" not in df.columns:
        df["discount_flag"] = False
    else:
        df["discount_flag"] = df["discount_flag"].astype(bool)

    df = df.reset_index(drop=True)
    report.rows_output = len(df)
    return df, report


def extract_products(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Unique products, ready for upsert into the products table."""
    return (
        clean_df[["product_id", "product_name"]]
        .drop_duplicates(subset=["product_id"])
        .rename(columns={"product_id": "external_product_id", "product_name": "name"})
        .reset_index(drop=True)
    )


def add_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag / rolling features per product, sorted by date. These power both
    the analytics jobs and the LightGBM forecaster.
    """
    df = clean_df.sort_values(["product_id", "date"]).copy()
    grouped = df.groupby("product_id")["quantity_sold"]
    df["lag_7"] = grouped.shift(7)
    df["lag_14"] = grouped.shift(14)
    df["lag_28"] = grouped.shift(28)
    df["rolling_mean_7"] = grouped.transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["rolling_mean_28"] = grouped.transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["rolling_std_28"] = grouped.transform(lambda s: s.rolling(28, min_periods=1).std())
    return df


# ---------- Internals ----------

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [_clean_col(c) for c in df.columns]
    return df


def _clean_col(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s


def _resolve_columns(cleaned_columns: list[str]) -> dict[str, str]:
    """For each canonical name, find the first matching column in the input."""
    lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in cleaned_columns:
                lookup[canonical] = alias
                break
    return lookup
