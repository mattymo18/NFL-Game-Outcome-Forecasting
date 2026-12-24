"""
Train LightGBM classifiers/regressors for win probability and spread.
Saves models to models/lgbm_win.pkl and models/lgbm_spread.pkl
"""
from pathlib import Path
import sys
import os
import platform
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pickle
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, mean_squared_error, mean_absolute_error

from src.config import PROCESSED_DATA_DIR, MODEL_DIR
from src.train_model import FEATURE_COLUMNS, prepare_training_data


def ensure_omp_path() -> None:
    if platform.system() != 'Darwin':
        return
    if 'DYLD_LIBRARY_PATH' in os.environ:
        return
    brew_prefix = '/opt/homebrew'
    lib_path = Path(brew_prefix) / 'Cellar' / 'libomp'
    if lib_path.exists():
        versions = sorted([p for p in lib_path.iterdir() if p.is_dir()])
        if versions:
            target = versions[-1] / 'lib'
            if target.exists():
                os.environ['DYLD_LIBRARY_PATH'] = str(target)


def import_lightgbm():
    ensure_omp_path()
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
    except ImportError as err:
        raise ImportError(
            'LightGBM is required for this script. Install with `pip install lightgbm` and ensure libomp is available on macOS.'
        ) from err
    return LGBMClassifier, LGBMRegressor

OUT_DIR = Path('results')
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    LGBMClassifier, LGBMRegressor = import_lightgbm()
    features = pd.read_parquet(PROCESSED_DATA_DIR / 'team_games_features.parquet')
    X_train, X_val, y_train_win, y_val_win, y_train_spread, y_val_spread, validation_season = prepare_training_data(features)

    # LightGBM doesn't need scaling
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    clf.fit(X_train, y_train_win)

    reg = LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
    reg.fit(X_train, y_train_spread)

    # metrics
    win_proba = clf.predict_proba(X_val)[:,1]
    win_pred = clf.predict(X_val)
    spread_pred = reg.predict(X_val)

    metrics = {
        'validation_season': int(validation_season),
        'win_accuracy': float(accuracy_score(y_val_win, win_pred)),
        'win_log_loss': float(log_loss(y_val_win, win_proba)),
        'win_auc': float(roc_auc_score(y_val_win, win_proba)),
        'spread_rmse': float(np.sqrt(mean_squared_error(y_val_spread, spread_pred))),
        'spread_mae': float(mean_absolute_error(y_val_spread, spread_pred)),
    }

    with open(MODEL_DIR / 'lgbm_win.pkl','wb') as f:
        pickle.dump({'model': clf, 'features': FEATURE_COLUMNS}, f)
    with open(MODEL_DIR / 'lgbm_spread.pkl','wb') as f:
        pickle.dump({'model': reg, 'features': FEATURE_COLUMNS}, f)

    with open(OUT_DIR / 'lgbm_metrics.json','w') as f:
        json.dump(metrics, f, indent=2)

    print('Saved LightGBM models and metrics to', OUT_DIR)

if __name__ == '__main__':
    main()
