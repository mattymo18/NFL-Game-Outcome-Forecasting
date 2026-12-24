"""
Calibrate classifier models (original logistic and NN) using Platt (sigmoid)
and isotonic methods. Computes ECE and calibration metrics and saves results.
Run with: .venv/bin/python3 scripts/calibrate_models.py
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import pickle
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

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


def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0., 1., n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    ece = 0.0
    for i in range(n_bins):
        mask = binids == i
        if not np.any(mask):
            continue
        p_hat = y_prob[mask].mean()
        p_true = y_true[mask].mean()
        ece += (abs(p_hat - p_true) * mask.sum()) / len(y_prob)
    return float(ece)


def main():
    df = pd.read_parquet(PROCESSED_DATA_DIR / 'team_games_features.parquet')
    # load pruned features
    pruned_file = Path('results') / 'prune_ablation.json'
    if pruned_file.exists():
        pruned = json.load(open(pruned_file))['pruned_features']
    else:
        pruned = FEATURE_COLUMNS

    features = pruned
    val_season = choose_validation_season(df, features)
    train = df[df['season'] < val_season].dropna(subset=features + ['win','point_diff'])
    val = df[df['season'] == val_season].dropna(subset=features + ['win','point_diff'])

    X_train = train[features].values
    y_train = train['win'].values
    X_val = val[features].values
    y_val = val['win'].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # load base models
    base_log = pickle.load(open(MODEL_DIR / 'win_model.pkl','rb'))
    # extract pipeline's classifier and scaler
    # assume pipeline has scaler then classifier
    base_clf = base_log.named_steps['classifier']

    nn_path = MODEL_DIR / 'nn_win.pkl'
    if not nn_path.exists():
        raise RuntimeError('NN model not found; run prototype_nn.py first')
    nn_blob = pickle.load(open(nn_path,'rb'))
    nn_clf = nn_blob['model']

    results = {}

    # Calibrate logistic pipeline on full FEATURE_COLUMNS validation subset
    val_full = df[df['season'] == val_season].dropna(subset=FEATURE_COLUMNS + ['win','point_diff'])
    X_calib_log = val_full[FEATURE_COLUMNS].values
    y_calib_log = val_full['win'].values
    base_pipeline = pickle.load(open(MODEL_DIR / 'win_model.pkl','rb'))
    # Get uncalibrated probs
    raw_prob_log = base_pipeline.predict_proba(X_calib_log)[:,1]
    # Platt scaling (logistic) on probs
    try:
        platt = LogisticRegression(max_iter=1000)
        platt.fit(raw_prob_log.reshape(-1,1), y_calib_log)
        prob_platt = platt.predict_proba(raw_prob_log.reshape(-1,1))[:,1]
        ll = float(log_loss(y_calib_log, prob_platt))
        brier = float(brier_score_loss(y_calib_log, prob_platt))
        auc = float(roc_auc_score(y_calib_log, prob_platt))
        ece = expected_calibration_error(y_calib_log, prob_platt, n_bins=10)
        frac_pos, mean_pred = calibration_curve(y_calib_log, prob_platt, n_bins=10)
        results.setdefault('logistic', {})['sigmoid'] = {
            'log_loss': ll,
            'brier': brier,
            'auc': auc,
            'ece': ece,
            'calibration_curve_frac_pos': frac_pos.tolist(),
            'calibration_curve_mean_pred': mean_pred.tolist(),
        }
    except Exception as e:
        results.setdefault('logistic', {})['sigmoid'] = {'error': str(e)}
    # Isotonic
    try:
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(raw_prob_log, y_calib_log)
        prob_iso = iso.predict(raw_prob_log)
        ll = float(log_loss(y_calib_log, prob_iso))
        brier = float(brier_score_loss(y_calib_log, prob_iso))
        auc = float(roc_auc_score(y_calib_log, prob_iso))
        ece = expected_calibration_error(y_calib_log, prob_iso, n_bins=10)
        frac_pos, mean_pred = calibration_curve(y_calib_log, prob_iso, n_bins=10)
        results.setdefault('logistic', {})['isotonic'] = {
            'log_loss': ll,
            'brier': brier,
            'auc': auc,
            'ece': ece,
            'calibration_curve_frac_pos': frac_pos.tolist(),
            'calibration_curve_mean_pred': mean_pred.tolist(),
        }
    except Exception as e:
        results.setdefault('logistic', {})['isotonic'] = {'error': str(e)}

    # Calibrate NN on pruned features validation set (already loaded as X_val_s, y_val)
    raw_prob_nn = nn_clf.predict_proba(X_val_s)[:,1]
    try:
        platt_nn = LogisticRegression(max_iter=1000)
        platt_nn.fit(raw_prob_nn.reshape(-1,1), y_val)
        prob_platt_nn = platt_nn.predict_proba(raw_prob_nn.reshape(-1,1))[:,1]
        ll = float(log_loss(y_val, prob_platt_nn))
        brier = float(brier_score_loss(y_val, prob_platt_nn))
        auc = float(roc_auc_score(y_val, prob_platt_nn))
        ece = expected_calibration_error(y_val, prob_platt_nn, n_bins=10)
        frac_pos, mean_pred = calibration_curve(y_val, prob_platt_nn, n_bins=10)
        results.setdefault('nn', {})['sigmoid'] = {
            'log_loss': ll,
            'brier': brier,
            'auc': auc,
            'ece': ece,
            'calibration_curve_frac_pos': frac_pos.tolist(),
            'calibration_curve_mean_pred': mean_pred.tolist(),
        }
    except Exception as e:
        results.setdefault('nn', {})['sigmoid'] = {'error': str(e)}
    try:
        iso_nn = IsotonicRegression(out_of_bounds='clip')
        iso_nn.fit(raw_prob_nn, y_val)
        prob_iso_nn = iso_nn.predict(raw_prob_nn)
        ll = float(log_loss(y_val, prob_iso_nn))
        brier = float(brier_score_loss(y_val, prob_iso_nn))
        auc = float(roc_auc_score(y_val, prob_iso_nn))
        ece = expected_calibration_error(y_val, prob_iso_nn, n_bins=10)
        frac_pos, mean_pred = calibration_curve(y_val, prob_iso_nn, n_bins=10)
        results.setdefault('nn', {})['isotonic'] = {
            'log_loss': ll,
            'brier': brier,
            'auc': auc,
            'ece': ece,
            'calibration_curve_frac_pos': frac_pos.tolist(),
            'calibration_curve_mean_pred': mean_pred.tolist(),
        }
    except Exception as e:
        results.setdefault('nn', {})['isotonic'] = {'error': str(e)}

    # baseline (no calibration)
    # for logistic pipeline, need to transform using its scaler in pipeline
    # but base_log expects pipeline; use its predict_proba
    base_prob = base_pipeline.predict_proba(val_full[FEATURE_COLUMNS])[:,1]
    results['logistic']['none'] = {
        'log_loss': float(log_loss(y_calib_log, base_prob)),
        'brier': float(brier_score_loss(y_calib_log, base_prob)),
        'auc': float(roc_auc_score(y_calib_log, base_prob)),
        'ece': expected_calibration_error(y_calib_log, base_prob, n_bins=10),
    }

    # nn baseline
    # nn_blob includes scaler
    nn_blob = pickle.load(open(MODEL_DIR / 'nn_win.pkl','rb'))
    nn_model = nn_blob['model']
    nn_scaler = nn_blob['scaler']
    nn_prob = nn_model.predict_proba(nn_scaler.transform(val[features]))[:,1]
    results['nn']['none'] = {
        'log_loss': float(log_loss(y_val, nn_prob)),
        'brier': float(brier_score_loss(y_val, nn_prob)),
        'auc': float(roc_auc_score(y_val, nn_prob)),
        'ece': expected_calibration_error(y_val, nn_prob, n_bins=10),
    }

    with open(OUT_DIR / 'calibration_results.json','w') as f:
        json.dump(results, f, indent=2)

    with open(OUT_DIR / 'calibration_results.txt','w') as f:
        f.write('Calibration results\n')
        for model_name, val in results.items():
            f.write(f'Model: {model_name}\n')
            for method, stats in val.items():
                f.write(f' - {method}: {stats}\n')

    print('Wrote results to', OUT_DIR)

if __name__ == '__main__':
    main()
