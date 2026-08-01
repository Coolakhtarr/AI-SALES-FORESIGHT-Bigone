"""
Hierarchical forecast reconciliation: total = sum(category) = sum(products).

Bottom-up forecasts are coherent by construction (they sum), but they're
often biased — underestimating at the top level. MinTrace reconciliation
adjusts the bottom-level forecasts so all levels match the in-sample totals,
without changing the forecast shape.

We use a pure-numpy implementation: forms the reconciliation matrix S
(sum-from-bottom) and computes ŷ_reconciled = S (S'S)^-1 ŷ_bottom. That's
exactly what MinTrace shrinks to when the shrinkage matrix is identity.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def reconcile(
    product_forecasts: pd.DataFrame,
    product_to_category: Dict[str, str],
    horizon_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    `product_forecasts` has columns product_id, date, predicted_qty.
    Returns the reconciled bottom-level forecasts (same shape as input).
    Top-level totals are consistent by construction.
    """
    if product_forecasts.empty:
        return product_forecasts.copy()

    products = sorted(product_to_category.keys())
    categories = sorted({product_to_category[p] for p in products})
    # hierarchy: total ← categories ← products   (bottom = products, top = total)
    n_p, n_c = len(products), len(categories)
    n_total = n_p + n_c + 1

    # S matrix: rows = top-of-hierarchy nodes, cols = bottom-level products
    # Row order: categories, then total
    S = np.zeros((n_total, n_p))
    for i, cat in enumerate(categories):
        for j, p in enumerate(products):
            if product_to_category[p] == cat:
                S[i, j] = 1.0
    for j, p in enumerate(products):
        S[n_c, j] = 1.0  # total row sums all products

    # Reconciler: G = S (S'S)^-1
    G = S @ np.linalg.pinv(S.T @ S)

    out_rows = []
    for d in horizon_dates:
        # Per-date vector of bottom-level forecasts
        y = np.zeros(n_p)
        for j, p in enumerate(products):
            row = product_forecasts[(product_forecasts["product_id"] == p) & (product_forecasts["date"] == d)]
            if not row.empty:
                y[j] = float(row["predicted_qty"].iloc[0])
        y_recon = G @ y  # shape (n_total,)
        for j, p in enumerate(products):
            out_rows.append({
                "product_id": p,
                "date": d,
                "predicted_qty": max(float(y_recon[j]), 0.0),
            })

    return pd.DataFrame(out_rows)
