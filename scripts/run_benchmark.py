"""Weekend 1 benchmark: rolling time-series CV leaderboard across all models.

This is the single source of truth for "which model is actually best": it
validates the dataset contract first (fail-fast), builds season-forward
rolling CV folds, retrains every model from scratch on each fold, logs every
run to the unified experiment ledger, and writes a fold-level + aggregated
leaderboard.

Run with:

    .venv/bin/python3 scripts/run_benchmark.py
    .venv/bin/python3 scripts/run_benchmark.py --min-train-seasons 3 --max-folds 5
"""

from pathlib import Path
import argparse
import os
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNetCV, LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES_FILENAME, PROCESSED_DATA_DIR
from src.data_contract import validate_dataset
from src.experiment_log import ExperimentRecord, dataset_hash, log_experiment, make_run_id
from src.rolling_cv import generate_forward_folds
from src.train_model import FEATURE_COLUMNS

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

METRIC_COLUMNS = [
    "win_accuracy",
    "win_log_loss",
    "win_auc",
    "win_brier",
    "spread_rmse",
    "spread_mae",
]


def _ensure_omp_path() -> None:
    """Point macOS at Homebrew's libomp so LightGBM/XGBoost can import cleanly."""
    if platform.system() != "Darwin":
        return
    if "DYLD_LIBRARY_PATH" in os.environ:
        return
    lib_root = Path("/opt/homebrew/Cellar/libomp")
    if lib_root.exists():
        versions = sorted(p for p in lib_root.iterdir() if p.is_dir())
        if versions:
            target = versions[-1] / "lib"
            if target.exists():
                os.environ["DYLD_LIBRARY_PATH"] = str(target)


def build_model_registry() -> dict:
    """Factories (not fitted instances) for every model in the benchmark.

    Factories are used instead of shared instances so each fold gets a fresh,
    unfitted model - required for valid rolling CV.
    """
    _ensure_omp_path()
    registry: dict = {}

    registry["baseline"] = {
        "win": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "spread": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(random_state=42, n_estimators=100, learning_rate=0.1),
                ),
            ]
        ),
        "params": {"win": "logreg(max_iter=1000)", "spread": "gbr(n_estimators=100,lr=0.1)"},
    }

    registry["et"] = {
        "win": lambda: ExtraTreesClassifier(n_estimators=200, random_state=42),
        "spread": lambda: ExtraTreesRegressor(n_estimators=200, random_state=42),
        "params": {"n_estimators": 200},
    }

    registry["rf"] = {
        "win": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
        "spread": lambda: RandomForestRegressor(n_estimators=200, random_state=42),
        "params": {"n_estimators": 200},
    }

    registry["penalized"] = {
        "win": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegressionCV(
                        Cs=5,
                        cv=3,
                        penalty="elasticnet",
                        solver="saga",
                        l1_ratios=[0.1, 0.5, 0.9],
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "spread": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", ElasticNetCV(cv=3, random_state=42)),
            ]
        ),
        "params": {"win": "logregcv(elasticnet,cv=3)", "spread": "elasticnetcv(cv=3)"},
    }

    try:
        from xgboost import XGBClassifier, XGBRegressor

        registry["xgb"] = {
            "win": lambda: XGBClassifier(
                n_estimators=200, learning_rate=0.05, random_state=42, eval_metric="logloss"
            ),
            "spread": lambda: XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
            "params": {"n_estimators": 200, "learning_rate": 0.05},
        }
    except ImportError:
        print("XGBoost not available; skipping from benchmark.")

    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        registry["lgbm"] = {
            "win": lambda: LGBMClassifier(
                n_estimators=200, learning_rate=0.05, random_state=42, verbosity=-1
            ),
            "spread": lambda: LGBMRegressor(
                n_estimators=200, learning_rate=0.05, random_state=42, verbosity=-1
            ),
            "params": {"n_estimators": 200, "learning_rate": 0.05},
        }
    except ImportError:
        print("LightGBM not available; skipping from benchmark.")

    return registry


def evaluate_fold(factories: dict, fold, feature_cols: list[str]) -> tuple[dict, int, int]:
    X_train = fold.train[feature_cols]
    y_train_win = fold.train["win"]
    y_train_spread = fold.train["point_diff"]
    X_val = fold.val[feature_cols]
    y_val_win = fold.val["win"]
    y_val_spread = fold.val["point_diff"]

    win_model = factories["win"]()
    win_model.fit(X_train, y_train_win)
    spread_model = factories["spread"]()
    spread_model.fit(X_train, y_train_spread)

    win_proba = win_model.predict_proba(X_val)[:, 1]
    win_pred = win_model.predict(X_val)
    spread_pred = spread_model.predict(X_val)

    metrics = {
        "win_accuracy": float(accuracy_score(y_val_win, win_pred)),
        "win_log_loss": float(log_loss(y_val_win, win_proba, labels=[0, 1])),
        "win_auc": float(roc_auc_score(y_val_win, win_proba)),
        "win_brier": float(brier_score_loss(y_val_win, win_proba)),
        "spread_rmse": float(np.sqrt(mean_squared_error(y_val_spread, spread_pred))),
        "spread_mae": float(mean_absolute_error(y_val_spread, spread_pred)),
    }
    return metrics, len(X_train), len(X_val)


def run_benchmark(min_train_seasons: int = 3, max_folds: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(PROCESSED_DATA_DIR / FEATURES_FILENAME)

    print("=" * 80)
    print("STEP 1: Dataset contract validation")
    print("=" * 80)
    report = validate_dataset(df)
    for w in report.warnings:
        print(f"WARNING: {w}")
    if not report.is_valid:
        for e in report.errors:
            print(f"ERROR: {e}")
        raise SystemExit("Dataset failed validation. Fix data issues before running the benchmark.")
    print(f"Dataset OK: {len(df)} rows, {df['season'].nunique()} seasons.")

    print("\n" + "=" * 80)
    print("STEP 2: Building season-forward rolling folds")
    print("=" * 80)
    folds = generate_forward_folds(
        df,
        FEATURE_COLUMNS,
        target_cols=["win", "point_diff"],
        min_train_seasons=min_train_seasons,
        max_folds=max_folds,
    )
    for f in folds:
        print(f"Fold season={f.season}: train_rows={len(f.train)}, val_rows={len(f.val)}")

    d_hash = dataset_hash(df)
    registry = build_model_registry()

    print("\n" + "=" * 80)
    print("STEP 3: Training + evaluating all models across all folds")
    print("=" * 80)

    long_rows = []
    for model_name, factories in registry.items():
        for fold in folds:
            metrics, n_train, n_val = evaluate_fold(factories, fold, FEATURE_COLUMNS)

            run_id = make_run_id(model_name, fold.season)
            record = ExperimentRecord(
                run_id=run_id,
                timestamp=pd.Timestamp.now("UTC").isoformat(),
                model_name=model_name,
                fold_season=fold.season,
                feature_list=FEATURE_COLUMNS,
                params=factories.get("params", {}),
                n_train_rows=n_train,
                n_val_rows=n_val,
                metrics=metrics,
                data_hash=d_hash,
            )
            log_experiment(record)

            row = {
                "model": model_name,
                "fold_season": fold.season,
                "n_train_rows": n_train,
                "n_val_rows": n_val,
                "config_hash": record.config_hash,
            }
            row.update(metrics)
            long_rows.append(row)

            print(
                f"  {model_name:10s} season={fold.season}: "
                f"win_auc={metrics['win_auc']:.4f} win_acc={metrics['win_accuracy']:.4f} "
                f"spread_rmse={metrics['spread_rmse']:.3f}"
            )

    leaderboard = pd.DataFrame(long_rows)
    leaderboard_path = RESULTS_DIR / "leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    summary = leaderboard.groupby("model")[METRIC_COLUMNS].agg(["mean", "std"])
    summary.columns = [f"{c}_{stat}" for c, stat in summary.columns]
    summary = summary.reset_index().sort_values("win_auc_mean", ascending=False)
    summary_path = RESULTS_DIR / "leaderboard_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("MODEL LEADERBOARD (rolling time-series CV, season-forward folds)")
    print("=" * 80)
    display_cols = [
        "model",
        "win_auc_mean",
        "win_auc_std",
        "win_accuracy_mean",
        "win_log_loss_mean",
        "spread_rmse_mean",
        "spread_mae_mean",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(summary[display_cols].round(4).to_string(index=False))
    print(f"\nFold-level results saved to {leaderboard_path}")
    print(f"Summary leaderboard saved to {summary_path}")
    print("=" * 80)

    return leaderboard, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run rolling time-series CV benchmark across all models.")
    parser.add_argument("--min-train-seasons", type=int, default=3)
    parser.add_argument("--max-folds", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(min_train_seasons=args.min_train_seasons, max_folds=args.max_folds)
