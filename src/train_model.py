"""
Training pipeline for NFL win probability and point differential models.

This module loads engineered features, trains a logistic regression model
for win probability and an XGBoost regressor for point margin.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURES_FILENAME,
    METRICS_FILENAME,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    SPREAD_MODEL_FILENAME,
    WIN_MODEL_FILENAME,
)

FEATURE_COLUMNS = [
    "is_home",
    "elo_diff",
    "points_for_avg_3",
    "points_against_avg_3",
    "point_diff_avg_3",
    "win_pct_3",
    "points_for_avg_5",
    "points_against_avg_5",
    "point_diff_avg_5",
    "win_pct_5",
    "rest_days",
    "opp_elo_pre",
    "opp_win_pct_3",
    "opp_point_diff_avg_3",
    "qb_qbr_total_avg_3",
    "qb_pts_added_avg_3",
    "def_sacks_avg_3",
    "def_hurries_avg_3",
    "st_tds_avg_3",
    "st_snap_pct_avg_3",
    "opp_qb_qbr_avg_3",
    "opp_def_sacks_avg_3",
    "opp_st_tds_avg_3",
    "opp_st_snap_pct_avg_3",
    "qb_injury_severity",
    "qb_out_count",
    "qb_replacement_score",
    "qb_starter_stability",
    "opp_qb_injury_severity",
    "opp_qb_out_count",
    "opp_qb_replacement_score",
    "opp_qb_starter_stability",
]

TARGET_WIN = "win"
TARGET_SPREAD = "point_diff"


def load_features() -> pd.DataFrame:
    """Load the engineered feature dataset from disk."""
    path = PROCESSED_DATA_DIR / FEATURES_FILENAME
    return pd.read_parquet(path)


def prepare_training_data(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split feature data into training and validation sets by season."""
    features = features.copy()
    features = features.sort_values(["season", "week", "team", "gameday"])

    all_seasons = sorted(features["season"].unique())
    if len(all_seasons) < 2:
        raise ValueError("Need at least two seasons of data to create a validation split.")

    # Choose the most recent season that contains at least one fully-populated
    # validation row (no NaNs in feature columns and targets). This avoids
    # selecting a future season with empty scores as the validation fold.
    validation_season = None
    for s in reversed(all_seasons):
        candidate = features[features["season"] == s]
        candidate_nonnull = candidate.dropna(subset=FEATURE_COLUMNS + [TARGET_WIN, TARGET_SPREAD])
        train_candidates = features[features["season"] < s]
        train_nonnull = train_candidates.dropna(subset=FEATURE_COLUMNS + [TARGET_WIN, TARGET_SPREAD])
        if len(candidate_nonnull) > 0 and len(train_nonnull) > 0:
            validation_season = s
            break

    if validation_season is None:
        raise ValueError("Could not find a suitable validation season with completed games.")

    train_data = features[features["season"] < validation_season]
    validation_data = features[features["season"] == validation_season]

    if train_data.empty or validation_data.empty:
        raise ValueError("Not enough data to split into train and validation sets.")

    train_data = train_data.dropna(subset=FEATURE_COLUMNS + [TARGET_WIN, TARGET_SPREAD])
    validation_data = validation_data.dropna(subset=FEATURE_COLUMNS + [TARGET_WIN, TARGET_SPREAD])

    X_train = train_data[FEATURE_COLUMNS]
    y_train_win = train_data[TARGET_WIN]
    y_train_spread = train_data[TARGET_SPREAD]

    X_val = validation_data[FEATURE_COLUMNS]
    y_val_win = validation_data[TARGET_WIN]
    y_val_spread = validation_data[TARGET_SPREAD]

    return X_train, X_val, y_train_win, y_val_win, y_train_spread, y_val_spread, validation_season


def train_win_model(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Train a logistic regression model for win probability."""
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X, y)
    return model


def train_spread_model(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Train a gradient boosting regressor for point margin."""
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "regressor",
                GradientBoostingRegressor(
                    random_state=42,
                    n_estimators=100,
                    learning_rate=0.1,
                ),
            ),
        ]
    )
    model.fit(X, y)
    return model


def evaluate_win_model(model: Pipeline, X: pd.DataFrame, y_true: pd.Series) -> dict:
    """Compute validation metrics for the win probability model."""
    proba = model.predict_proba(X)[:, 1]
    predictions = model.predict(X)

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "log_loss": float(log_loss(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def evaluate_spread_model(model: Pipeline, X: pd.DataFrame, y_true: pd.Series) -> dict:
    """Compute validation metrics for the point spread model."""
    predictions = model.predict(X)

    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "mae": float(mean_absolute_error(y_true, predictions)),
    }


def save_model(model: Pipeline, filename: str) -> Path:
    """Save a fitted model to disk."""
    path = MODEL_DIR / filename
    with open(path, "wb") as handle:
        pickle.dump(model, handle)
    return path


def save_metrics(metrics: dict) -> Path:
    """Save training validation metrics to disk."""
    path = MODEL_DIR / METRICS_FILENAME
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return path


def run() -> None:
    features = load_features()
    # Local import avoids a module-level cycle (contract uses FEATURE_COLUMNS).
    from src.data_contract import validate_dataset
    report = validate_dataset(features)
    report.raise_if_invalid()
    for warning in report.warnings:
        print(f"Dataset warning: {warning}")
    X_train, X_val, y_train_win, y_val_win, y_train_spread, y_val_spread, validation_season = prepare_training_data(features)

    print(f"Training on seasons < {validation_season}, validating on season {validation_season}.")

    win_model = train_win_model(X_train, y_train_win)
    spread_model = train_spread_model(X_train, y_train_spread)

    win_metrics = evaluate_win_model(win_model, X_val, y_val_win)
    spread_metrics = evaluate_spread_model(spread_model, X_val, y_val_spread)

    metrics = {
        "validation_season": int(validation_season),
        "win_model": win_metrics,
        "spread_model": spread_metrics,
    }

    win_path = save_model(win_model, WIN_MODEL_FILENAME)
    spread_path = save_model(spread_model, SPREAD_MODEL_FILENAME)
    metrics_path = save_metrics(metrics)

    print("Training complete.")
    print(f"Saved win probability model to {win_path}")
    print(f"Saved spread model to {spread_path}")
    print(f"Saved training metrics to {metrics_path}")
    print(json.dumps(metrics, indent=2))
