"""
Backtest the trained model on the most recent season in the feature dataset.

This script computes validation metrics for the saved win probability and
spread models using the latest available seasons of engineered features.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pickle
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
import numpy as np

from src.config import (
    FEATURES_FILENAME,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    SPREAD_MODEL_FILENAME,
    WIN_MODEL_FILENAME,
)
from src.train_model import FEATURE_COLUMNS


def load_data() -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / FEATURES_FILENAME
    return pd.read_parquet(path)


def load_models():
    win_path = MODEL_DIR / WIN_MODEL_FILENAME
    spread_path = MODEL_DIR / SPREAD_MODEL_FILENAME

    with open(win_path, "rb") as handle:
        win_model = pickle.load(handle)
    with open(spread_path, "rb") as handle:
        spread_model = pickle.load(handle)
    return win_model, spread_model


def evaluate_holdout():
    df = load_data()
    win_model, spread_model = load_models()

    df = df.dropna(
        subset=[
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
            "win",
            "point_diff",
        ]
    )

    seasons = sorted(df["season"].unique())
    if len(seasons) < 2:
        raise RuntimeError("Need at least two seasons for backtesting.")

    validation_season = seasons[-1]
    validation = df[df["season"] == validation_season]
    feature_cols = FEATURE_COLUMNS

    X_val = validation[feature_cols]
    y_val_win = validation["win"]
    y_val_spread = validation["point_diff"]

    win_probas = win_model.predict_proba(X_val)[:, 1]
    win_preds = win_model.predict(X_val)
    spread_preds = spread_model.predict(X_val)

    metrics = {
        "validation_season": int(validation_season),
        "win_accuracy": float(accuracy_score(y_val_win, win_preds)),
        "win_log_loss": float(log_loss(y_val_win, win_probas)),
        "win_auc": float(roc_auc_score(y_val_win, win_probas)),
        "spread_rmse": float(np.sqrt(mean_squared_error(y_val_spread, spread_preds))),
        "spread_mae": float(mean_absolute_error(y_val_spread, spread_preds)),
    }

    return metrics


if __name__ == "__main__":
    result = evaluate_holdout()
    print("Backtest metrics:")
    for key, value in result.items():
        print(f"{key}: {value}")
