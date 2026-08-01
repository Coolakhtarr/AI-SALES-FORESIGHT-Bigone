"""
Model persistence: save/load/list/delete trained models and model runs.

Storage layout:
    models/
        runs/<run_id>/
            lightgbm_global.joblib        # the global LGBM
            lightgbm_per_product/...       # per-product fallbacks (optional)
            prophet/<product_id>/...       # per-product Prophet
            ensemble_meta.json             # per-product weights, run config
            backtest_report.json
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from core.settings import MODELS_DIR


@dataclass
class ModelRun:
    run_id: str
    path: Path
    summary: dict


def runs_dir() -> Path:
    p = MODELS_DIR / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_run_dir(run_id: str) -> Path:
    p = runs_dir() / run_id
    p.mkdir(parents=True, exist_ok=True)
    (p / "prophet").mkdir(exist_ok=True)
    (p / "lightgbm_per_product").mkdir(exist_ok=True)
    return p


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_runs() -> list[ModelRun]:
    runs = []
    for p in sorted(runs_dir().iterdir(), reverse=True):
        if not p.is_dir():
            continue
        summary = load_json(p / "ensemble_meta.json") or {}
        runs.append(ModelRun(run_id=p.name, path=p, summary=summary))
    return runs


def get_run(run_id: str) -> Optional[ModelRun]:
    p = runs_dir() / run_id
    if not p.exists():
        return None
    return ModelRun(run_id=run_id, path=p, summary=load_json(p / "ensemble_meta.json") or {})


def delete_run(run_id: str) -> bool:
    p = runs_dir() / run_id
    if p.exists():
        shutil.rmtree(p)
        return True
    return False


def active_run_id() -> Optional[str]:
    """The most recent run that has an ensemble_meta.json (i.e. finished training)."""
    for run in list_runs():
        if (run.path / "ensemble_meta.json").exists():
            return run.run_id
    return None
