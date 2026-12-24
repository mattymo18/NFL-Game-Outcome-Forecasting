"""Unified experiment logging for reproducible model runs.

Every benchmark/training run should call `log_experiment()` with the model
name, hyperparameters, feature list, fold info, and resulting metrics. This
gives us:

- A durable, append-only ledger (`results/experiments.csv`) of every run ever
  executed, so results can be compared across days/weeks.
- A per-run JSON snapshot (`results/experiments/<run_id>.json`) with full
  detail (params, features, git commit, dataset hash) for deep debugging.
- A `config_hash` that uniquely identifies "this model + these params + this
  feature set + this exact dataset". If two runs share a config_hash, they
  are expected to produce identical metrics - this is the reproducibility
  contract for the project.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "results" / "experiments"
EXPERIMENTS_LOG_CSV = PROJECT_ROOT / "results" / "experiments.csv"


def _hash_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def dataset_hash(df: pd.DataFrame) -> str:
    """Stable fingerprint of dataset shape + season coverage to detect drift.

    This is intentionally lightweight (not a full content hash, which would be
    slow on every run) but is sufficient to notice "the dataset changed" between
    two experiment runs that claim the same config.
    """
    summary = {
        "rows": int(len(df)),
        "cols": sorted(df.columns.tolist()),
        "season_min": int(df["season"].min()),
        "season_max": int(df["season"].max()),
    }
    return _hash_obj(summary)


def build_config_hash(model_name: str, params: dict, feature_list: list[str], data_hash: str) -> str:
    """Hash identifying a fully-specified, reproducible run configuration."""
    return _hash_obj(
        {
            "model": model_name,
            "params": params,
            "features": sorted(feature_list),
            "data_hash": data_hash,
        }
    )


def make_run_id(model_name: str, fold_season: int | None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    suffix = f"season{fold_season}" if fold_season is not None else "all"
    return f"{ts}_{model_name}_{suffix}"


@dataclass
class ExperimentRecord:
    run_id: str
    timestamp: str
    model_name: str
    fold_season: int | None
    feature_list: list[str]
    params: dict
    n_train_rows: int
    n_val_rows: int
    metrics: dict
    data_hash: str
    git_commit: str = field(default_factory=_git_commit)
    python_version: str = field(default_factory=platform.python_version)
    config_hash: str = ""

    def __post_init__(self) -> None:
        if not self.config_hash:
            self.config_hash = build_config_hash(
                self.model_name, self.params, self.feature_list, self.data_hash
            )


def log_experiment(record: ExperimentRecord) -> Path:
    """Persist an experiment record to both the JSON archive and the CSV ledger."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)

    json_path = EXPERIMENTS_DIR / f"{record.run_id}.json"
    with open(json_path, "w") as f:
        json.dump(record.__dict__, f, indent=2, default=str)

    row = {
        "run_id": record.run_id,
        "timestamp": record.timestamp,
        "model_name": record.model_name,
        "fold_season": record.fold_season,
        "n_features": len(record.feature_list),
        "n_train_rows": record.n_train_rows,
        "n_val_rows": record.n_val_rows,
        "config_hash": record.config_hash,
        "data_hash": record.data_hash,
        "git_commit": record.git_commit,
        **{f"metric_{k}": v for k, v in record.metrics.items()},
    }
    row_df = pd.DataFrame([row])
    if EXPERIMENTS_LOG_CSV.exists():
        row_df.to_csv(EXPERIMENTS_LOG_CSV, mode="a", header=False, index=False)
    else:
        row_df.to_csv(EXPERIMENTS_LOG_CSV, index=False)
    return json_path
