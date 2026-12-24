"""
Prune correlated/high-VIF features and run ablation tests.
Saves results to results/prune_ablation.json and results/prune_ablation.txt
Run with: .venv/bin/python3 scripts/prune_and_ablate.py
"""

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, mean_squared_error, mean_absolute_error, brier_score_loss

from src.config import PROCESSED_DATA_DIR, MODEL_DIR
from src.train_model import FEATURE_COLUMNS

OUT_DIR = Path('results')
OUT_DIR.mkdir(exist_ok=True)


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


def compute_vif(X):
    vif = {}
    Xv = X.fillna(X.mean())
    for col in Xv.columns:
        y = Xv[col].values
        X_others = Xv.drop(columns=[col]).values
        lr = LinearRegression()
        lr.fit(X_others, y)
        r2 = lr.score(X_others, y)
        vif[col] = float(np.round(1.0 / (1.0 - r2) if r2 < 0.9999 else np.inf, 4))
    return vif


def train_and_eval(df, features):
    # choose validation season
    val_season = choose_validation_season(df, features)
    train = df[df['season'] < val_season].dropna(subset=features + ['win','point_diff'])
    val = df[df['season'] == val_season].dropna(subset=features + ['win','point_diff'])

    X_train = train[features]
    y_train_win = train['win']
    y_train_spread = train['point_diff']

    X_val = val[features]
    y_val_win = val['win']
    y_val_spread = val['point_diff']

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_s, y_train_win)

    reg = GradientBoostingRegressor(random_state=42, n_estimators=100, learning_rate=0.1)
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

    return metrics, clf, reg


def main():
    df = pd.read_parquet(PROCESSED_DATA_DIR / 'team_games_features.parquet')
    base_features = FEATURE_COLUMNS.copy()

    # Compute correlations on available rows
    corr = df[base_features].corr()
    high_pairs = []
    for i,a in enumerate(corr.columns):
        for j,b in enumerate(corr.columns):
            if j <= i: continue
            v = corr.loc[a,b]
            if abs(v) >= 0.85:
                high_pairs.append((a,b,float(v)))

    # Prune: drop second member of each high-corr pair unless it's essential
    essential = {'elo_diff','is_home','opp_elo_pre'}
    to_drop = set()
    for a,b,v in high_pairs:
        drop_candidate = b
        if drop_candidate in essential:
            drop_candidate = a
        if drop_candidate not in essential:
            to_drop.add(drop_candidate)

    pruned = [f for f in base_features if f not in to_drop]

    # Iteratively drop high-VIF features > 50
    X_for_vif = df[pruned].fillna(df[pruned].mean())
    vif = compute_vif(X_for_vif)
    vif_threshold = 50.0
    dropped_vif = []
    while True:
        max_feat = max(vif.items(), key=lambda x: x[1])
        if max_feat[1] <= vif_threshold:
            break
        feat_to_remove = max_feat[0]
        if feat_to_remove in essential:
            # don't remove essential features; set its VIF to 0 to skip
            vif[feat_to_remove] = 0
            continue
        pruned.remove(feat_to_remove)
        dropped_vif.append((feat_to_remove, float(max_feat[1])))
        X_for_vif = df[pruned].fillna(df[pruned].mean())
        vif = compute_vif(X_for_vif)

    # Train on pruned set
    pruned_metrics, pruned_clf, pruned_reg = train_and_eval(df, pruned)

    # Ablation groups
    groups = {
        'qb': [c for c in pruned if c.startswith('qb_') or 'qb_' in c],
        'defense': [c for c in pruned if c.startswith('def_') or 'def_' in c],
        'st': [c for c in pruned if c.startswith('st_') or c.startswith('kicker_') or c.startswith('punter_') or 'st_snap' in c],
    }

    ablation_results = {}
    for name, cols in groups.items():
        if not cols:
            ablation_results[name] = {'skipped': True}
            continue
        features_minus = [f for f in pruned if f not in cols]
        metrics_minus, _, _ = train_and_eval(df, features_minus)
        ablation_results[name] = {
            'removed_count': len(cols),
            'removed': cols,
            'metrics': metrics_minus,
        }

    # Save results
    out = {
        'base_features': base_features,
        'initial_prune_drops': list(to_drop),
        'dropped_vif': dropped_vif,
        'pruned_features': pruned,
        'pruned_metrics': pruned_metrics,
        'ablation': ablation_results,
    }

    with open(OUT_DIR / 'prune_ablation.json','w') as f:
        json.dump(out, f, indent=2)
    with open(OUT_DIR / 'prune_ablation.txt','w') as f:
        f.write('Prune & Ablation Results\n')
        f.write(f"Pruned features count: {len(pruned)}\n")
        f.write('Dropped due to correlation:\n')
        for d in to_drop:
            f.write(f' - {d}\n')
        f.write('\nDropped due to VIF:\n')
        for d,v in dropped_vif:
            f.write(f' - {d}: {v}\n')
        f.write('\nPruned metrics:\n')
        for k,v in pruned_metrics.items():
            f.write(f' - {k}: {v}\n')
        f.write('\nAblation results:\n')
        for k,v in ablation_results.items():
            f.write(f' - {k}: {v}\n')

    print('Wrote results to', OUT_DIR)

if __name__ == '__main__':
    main()
