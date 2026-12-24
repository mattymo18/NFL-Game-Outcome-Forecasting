"""
Prototype neural-net models (MLP) for win probability and spread.
Saves models to models/nn_win.pkl and models/nn_spread.pkl and metrics to results/nn_prototype.json
Run with: .venv/bin/python3 scripts/prototype_nn.py
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, mean_squared_error, mean_absolute_error, brier_score_loss
import pickle

from src.config import PROCESSED_DATA_DIR, MODEL_DIR

OUT_DIR = Path('results')
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def choose_validation_season(df, features):
    seasons = sorted(df['season'].unique())
    for s in reversed(seasons):
        cand = df[df['season']==s]
        cand_nonnull = cand.dropna(subset=features + ['win','point_diff'])
        train_cand = df[df['season'] < s]
        train_nonnull = train_cand.dropna(subset=features + ['win','point_diff'])
        if len(cand_nonnull) > 0 and len(train_nonnull) > 0:
            return s
    raise RuntimeError('No suitable validation season found')


def main():
    df = pd.read_parquet(PROCESSED_DATA_DIR / 'team_games_features.parquet')
    # try to read pruned features from previous run
    pruned_file = Path('results') / 'prune_ablation.json'
    if pruned_file.exists():
        pruned = json.load(open(pruned_file))['pruned_features']
    else:
        # fallback - use all FEATURES in train_model
        from src.train_model import FEATURE_COLUMNS
        pruned = FEATURE_COLUMNS

    features = pruned

    val_season = choose_validation_season(df, features)
    train = df[df['season'] < val_season].dropna(subset=features + ['win','point_diff'])
    val = df[df['season'] == val_season].dropna(subset=features + ['win','point_diff'])

    X_train = train[features].values
    y_train_win = train['win'].values
    y_train_spread = train['point_diff'].values

    X_val = val[features].values
    y_val_win = val['win'].values
    y_val_spread = val['point_diff'].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    clf = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500, random_state=42)
    clf.fit(X_train_s, y_train_win)

    reg = MLPRegressor(hidden_layer_sizes=(64,32), max_iter=500, random_state=42)
    reg.fit(X_train_s, y_train_spread)

    win_proba = clf.predict_proba(X_val_s)[:,1]
    win_pred = clf.predict(X_val_s)
    spread_pred = reg.predict(X_val_s)

    metrics = {
        'validation_season': int(val_season),
        'win_accuracy': float(accuracy_score(y_val_win, win_pred)),
        'win_log_loss': float(log_loss(y_val_win, win_proba)),
        'win_auc': float(roc_auc_score(y_val_win, win_proba)),
        'win_brier': float(brier_score_loss(y_val_win, win_proba)),
        'spread_rmse': float(np.sqrt(mean_squared_error(y_val_spread, spread_pred))),
        'spread_mae': float(mean_absolute_error(y_val_spread, spread_pred)),
    }

    # save models and metrics
    with open(MODEL_DIR / 'nn_win.pkl', 'wb') as f:
        pickle.dump({'model': clf, 'scaler': scaler, 'features': features}, f)
    with open(MODEL_DIR / 'nn_spread.pkl', 'wb') as f:
        pickle.dump({'model': reg, 'scaler': scaler, 'features': features}, f)

    with open(OUT_DIR / 'nn_prototype.json', 'w') as f:
        json.dump({'metrics': metrics, 'features': features}, f, indent=2)

    with open(OUT_DIR / 'nn_prototype.txt', 'w') as f:
        f.write('NN Prototype Results\n')
        for k,v in metrics.items():
            f.write(f' - {k}: {v}\n')

    print('Wrote results to', OUT_DIR)

if __name__ == '__main__':
    main()
