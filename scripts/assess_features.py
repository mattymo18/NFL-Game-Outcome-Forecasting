"""
Feature assessment script.
Generates results/feature_assessment.json and results/feature_assessment.txt
Run with: .venv/bin/python3 scripts/assess_features.py
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    brier_score_loss,
)
import pickle

from src.config import PROCESSED_DATA_DIR, MODEL_DIR
from src.train_model import load_features, FEATURE_COLUMNS, prepare_training_data

OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)


def run_assessment():
    features = load_features()

    # Basic missingness and descriptives
    missing = features.isna().sum().to_dict()
    missing_pct = (features.isna().mean() * 100).round(2).to_dict()
    describe = features[FEATURE_COLUMNS].describe().to_dict()

    # Determine training / validation using existing prepare_training_data
    X_train, X_val, y_train_win, y_val_win, y_train_spread, y_val_spread, validation_season = prepare_training_data(features)

    # Correlation on training
    corr = X_train.corr()
    high_corr_pairs = []
    for i, a in enumerate(corr.columns):
        for j, b in enumerate(corr.columns):
            if j <= i:
                continue
            v = corr.loc[a, b]
            if abs(v) >= 0.85:
                high_corr_pairs.append((a, b, float(v)))

    # VIF computation
    vif = {}
    Xv = X_train.fillna(X_train.mean())
    for i, col in enumerate(Xv.columns):
        y = Xv[col].values
        X_others = Xv.drop(columns=[col]).values
        lr = LinearRegression()
        lr.fit(X_others, y)
        r2 = lr.score(X_others, y)
        vif[col] = float(np.round(1.0 / (1.0 - r2) if r2 < 0.9999 else np.inf, 4))

    # PCA explained variance
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xv)
    pca = PCA()
    pca.fit(Xs)
    explained = pca.explained_variance_ratio_.tolist()
    cum_explained = np.cumsum(explained).tolist()

    # Load models
    win_model = pickle.load(open(MODEL_DIR / "win_model.pkl", "rb"))
    spread_model = pickle.load(open(MODEL_DIR / "spread_model.pkl", "rb"))

    # Feature importances
    clf = win_model.named_steps["classifier"]
    coef = None
    if hasattr(clf, "coef_"):
        coef = dict(zip(FEATURE_COLUMNS, clf.coef_[0].tolist()))

    reg = spread_model.named_steps["regressor"]
    fi = None
    if hasattr(reg, "feature_importances_"):
        fi = dict(zip(FEATURE_COLUMNS, reg.feature_importances_.tolist()))

    # Permutation importance on validation
    perm_win = permutation_importance(win_model, X_val, y_val_win, n_repeats=12, random_state=42, n_jobs=1)
    perm_spread = permutation_importance(spread_model, X_val, y_val_spread, n_repeats=12, random_state=42, n_jobs=1)
    perm_win_importances = dict(zip(FEATURE_COLUMNS, perm_win.importances_mean.tolist()))
    perm_spread_importances = dict(zip(FEATURE_COLUMNS, perm_spread.importances_mean.tolist()))

    # Model metrics
    Xv_full = X_val.copy()
    win_proba = win_model.predict_proba(Xv_full)[:, 1]
    win_pred = win_model.predict(Xv_full)
    spread_pred = spread_model.predict(Xv_full)
    metrics = {
        "validation_season": int(validation_season),
        "win_accuracy": float(accuracy_score(y_val_win, win_pred)),
        "win_log_loss": float(log_loss(y_val_win, win_proba)),
        "win_auc": float(roc_auc_score(y_val_win, win_proba)),
        "win_brier": float(brier_score_loss(y_val_win, win_proba)),
        "spread_rmse": float(np.sqrt(mean_squared_error(y_val_spread, spread_pred))),
        "spread_mae": float(mean_absolute_error(y_val_spread, spread_pred)),
    }

    results = {
        "missing_counts": missing,
        "missing_pct": missing_pct,
        "descriptive": describe,
        "high_corr_pairs": high_corr_pairs,
        "vif": vif,
        "pca_explained": explained,
        "pca_cum_explained": cum_explained,
        "coef": coef,
        "tree_feature_importances": fi,
        "perm_win_importances": perm_win_importances,
        "perm_spread_importances": perm_spread_importances,
        "metrics": metrics,
    }

    # Save outputs
    with open(OUT_DIR / "feature_assessment.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(OUT_DIR / "feature_assessment.txt", "w") as f:
        f.write("Feature Assessment Summary\n")
        f.write("Validation season: %s\n\n" % metrics["validation_season"])
        f.write("Top model metrics:\n")
        for k, v in metrics.items():
            f.write(f" - {k}: {v}\n")
        f.write("\nHigh correlation pairs (abs>=0.85):\n")
        for a, b, v in high_corr_pairs:
            f.write(f" - {a} <-> {b}: {v}\n")
        f.write("\nTop 10 VIFs:\n")
        for k, v in sorted(vif.items(), key=lambda x: x[1], reverse=True)[:10]:
            f.write(f" - {k}: {v}\n")
        f.write("\nTop 10 permutation importances (win):\n")
        for k, v in sorted(perm_win_importances.items(), key=lambda x: x[1], reverse=True)[:10]:
            f.write(f" - {k}: {v}\n")
        f.write("\nTop 10 permutation importances (spread):\n")
        for k, v in sorted(perm_spread_importances.items(), key=lambda x: x[1], reverse=True)[:10]:
            f.write(f" - {k}: {v}\n")

    print("Wrote results to", OUT_DIR)


if __name__ == "__main__":
    run_assessment()
