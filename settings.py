"""
Centralised config. Anything tunable belongs here, not as a magic number
sprinkled through the analytics modules — easier to find, easier to A/B.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Set


# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = DATA_DIR / "aisalesforesight.db"

# Single-tenant for the local demo; swap to per-user when adding auth later.
DEFAULT_ORG_ID: str = "00000000-0000-0000-0000-000000000001"
DEFAULT_ORG_NAME: str = "Demo Store"


# ---------- Org / inventory ----------
@dataclass(frozen=True)
class InventoryConfig:
    """Defaults used when an org/product hasn't been overridden."""
    default_lead_time_days: int = 14
    service_level_z: float = 1.65  # 95% service level
    healthy_upper_multiplier: float = 1.2  # 1.2 × reorder point = top of "healthy" band
    overstock_multiplier: float = 2.0  # > 2 × cycle stock = overstock


# ---------- Analytics thresholds ----------
@dataclass(frozen=True)
class AnalyticsConfig:
    """All the magic numbers the rules-based jobs use, in one place."""

    # Trend detection (jobs/trends)
    trend_window_recent_weeks: int = 4
    trend_window_prior_weeks: int = 8
    trend_min_pct_change: float = 0.25  # ±25% is the noise floor

    # Cannibalization detection
    cannibalization_min_weeks: int = 8
    cannibalization_min_corr: float = -0.5  # only flag clearly opposite movement

    # Price elasticity regression
    elasticity_min_price_points: int = 3
    elasticity_skip_non_negative_slope: bool = True

    # Promo impact
    promo_effect_threshold: float = 0.10  # ±10% considered meaningful

    # Hidden gems
    hidden_gem_min_products: int = 5
    hidden_gem_min_weeks: int = 6
    hidden_gem_steady_quantile: float = 0.40
    hidden_gem_top20_quantile: float = 0.80

    # Bundles (market-basket)
    bundle_min_support: float = 0.03
    bundle_min_cooccurrence: int = 5
    bundle_top_n: int = 20

    # Rebalance
    rebalance_min_cover_days_surplus: float = 20.0
    rebalance_max_cover_days_deficit: float = 10.0
    rebalance_lookback_days: int = 60

    # Festival watch
    festival_lookahead_days: int = 21
    festival_min_spike_ratio: float = 1.5


# ---------- ML ----------
@dataclass(frozen=True)
class MLConfig:
    """Forecasting knobs."""
    history_min_days: int = 28  # skip products without this much history
    forecast_horizon_days: int = 28
    feature_lags: tuple = (7, 14, 28)
    feature_rolling_windows: tuple = (7, 28)

    lightgbm_params: dict = field(default_factory=lambda: {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "n_jobs": -1,
    })
    lightgbm_quantiles: tuple = (0.1, 0.5, 0.9)
    lightgbm_num_boost_round: int = 500
    lightgbm_early_stopping_rounds: int = 30

    backtest_initial_train_weeks: int = 8
    backtest_step_weeks: int = 1


# ---------- Misc ----------
VALID_STATUSES: Set[str] = {"reorder_now", "at_risk", "healthy", "overstock"}


def get_inventory_config() -> InventoryConfig:
    return InventoryConfig()


def get_analytics_config() -> AnalyticsConfig:
    return AnalyticsConfig()


def get_ml_config() -> MLConfig:
    return MLConfig()


def reset_data_dir() -> None:
    """Used by the `--reset-data` flag in app.py. Wipes DB + uploaded CSVs."""
    import shutil

    for path in (DATA_DIR, MODELS_DIR):
        if path.exists():
            shutil.rmtree(path)


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
