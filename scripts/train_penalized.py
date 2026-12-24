"""
Train penalized GLMs: logistic (ElasticNet) for win, and ElasticNet for spread.
Saves models to models/penalized_win.pkl and models/penalized_spread.pkl
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pickle
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV, ElasticNetCV
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.config import PROCESSED_DATA_DIR, MODEL_DIR
from src.train_model import FEATURE_COLUMNS, prepare_training_data

OUT_DIR = Path('results')
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    features = pd.read_parquet(PROCESSED_DATA_DIR / 'team_games_features.parquet')
    X_train, X_val, y_train_win, y_val_win, y_train_spread, y_val_spread, validation_season = prepare_training_data(features)

    # Logistic with ElasticNet via saga solver and scaled inputs
    log_clf = Pipeline(
        [
            ('scaler', StandardScaler()),
            (
                'classifier',
                LogisticRegressionCV(
                    Cs=5,
                    cv=3,
                    penalty='elasticnet',
                    solver='saga',
                    l1_ratios=[0.1, 0.5, 0.9],
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    log_clf.fit(X_train, y_train_win)

    # ElasticNet for spread with scaling
    enet = Pipeline(
        [
            ('scaler', StandardScaler()),
            ('regressor', ElasticNetCV(cv=3, random_state=42)),
        ]
    )
    enet.fit(X_train, y_train_spread)

    # metrics
    win_proba = log_clf.predict_proba(X_val)[:,1]
    win_pred = log_clf.predict(X_val)
    spread_pred = enet.predict(X_val)

    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, mean_squared_error, mean_absolute_error
    metrics = {
        'validation_season': int(validation_season),
        'win_accuracy': float(accuracy_score(y_val_win, win_pred)),
        'win_log_loss': float(log_loss(y_val_win, win_proba)),
        'win_auc': float(roc_auc_score(y_val_win, win_proba)),
        'spread_rmse': float(np.sqrt(mean_squared_error(y_val_spread, spread_pred))),
        'spread_mae': float(mean_absolute_error(y_val_spread, spread_pred)),
    }

    with open(MODEL_DIR / 'penalized_win.pkl','wb') as f:
        pickle.dump({'model': log_clf, 'features': FEATURE_COLUMNS}, f)
    with open(MODEL_DIR / 'penalized_spread.pkl','wb') as f:
        pickle.dump({'model': enet, 'features': FEATURE_COLUMNS}, f)

    with open(OUT_DIR / 'penalized_metrics.json','w') as f:
        json.dump(metrics, f, indent=2)

    print('Saved penalized GLM models and metrics to', OUT_DIR)

if __name__ == '__main__':
    main()
