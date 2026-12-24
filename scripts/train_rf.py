"""
Train RandomForest/ExtraTrees as baseline ensemble models.
Saves models to models/rf_win.pkl and models/rf_spread.pkl
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pickle
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, mean_squared_error, mean_absolute_error

from src.config import PROCESSED_DATA_DIR, MODEL_DIR
from src.train_model import FEATURE_COLUMNS, prepare_training_data

OUT_DIR = Path('results')
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    features = pd.read_parquet(PROCESSED_DATA_DIR / 'team_games_features.parquet')
    X_train, X_val, y_train_win, y_val_win, y_train_spread, y_val_spread, validation_season = prepare_training_data(features)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train_win)

    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(X_train, y_train_spread)

    et_clf = ExtraTreesClassifier(n_estimators=200, random_state=42)
    et_clf.fit(X_train, y_train_win)

    et_reg = ExtraTreesRegressor(n_estimators=200, random_state=42)
    et_reg.fit(X_train, y_train_spread)

    win_proba = clf.predict_proba(X_val)[:,1]
    win_pred = clf.predict(X_val)
    spread_pred = reg.predict(X_val)

    rf_metrics = {
        'validation_season': int(validation_season),
        'win_accuracy': float(accuracy_score(y_val_win, win_pred)),
        'win_log_loss': float(log_loss(y_val_win, win_proba)),
        'win_auc': float(roc_auc_score(y_val_win, win_proba)),
        'spread_rmse': float(np.sqrt(mean_squared_error(y_val_spread, spread_pred))),
        'spread_mae': float(mean_absolute_error(y_val_spread, spread_pred)),
    }

    et_win_proba = et_clf.predict_proba(X_val)[:,1]
    et_win_pred = et_clf.predict(X_val)
    et_spread_pred = et_reg.predict(X_val)
    et_metrics = {
        'validation_season': int(validation_season),
        'win_accuracy': float(accuracy_score(y_val_win, et_win_pred)),
        'win_log_loss': float(log_loss(y_val_win, et_win_proba)),
        'win_auc': float(roc_auc_score(y_val_win, et_win_proba)),
        'spread_rmse': float(np.sqrt(mean_squared_error(y_val_spread, et_spread_pred))),
        'spread_mae': float(mean_absolute_error(y_val_spread, et_spread_pred)),
    }

    with open(MODEL_DIR / 'rf_win.pkl','wb') as f:
        pickle.dump({'model': clf, 'features': FEATURE_COLUMNS}, f)
    with open(MODEL_DIR / 'rf_spread.pkl','wb') as f:
        pickle.dump({'model': reg, 'features': FEATURE_COLUMNS}, f)
    with open(MODEL_DIR / 'et_win.pkl','wb') as f:
        pickle.dump({'model': et_clf, 'features': FEATURE_COLUMNS}, f)
    with open(MODEL_DIR / 'et_spread.pkl','wb') as f:
        pickle.dump({'model': et_reg, 'features': FEATURE_COLUMNS}, f)

    with open(OUT_DIR / 'rf_metrics.json','w') as f:
        json.dump(rf_metrics, f, indent=2)
    with open(OUT_DIR / 'et_metrics.json','w') as f:
        json.dump(et_metrics, f, indent=2)

    print('Saved RF and ExtraTrees models and metrics to', OUT_DIR)

if __name__ == '__main__':
    main()
