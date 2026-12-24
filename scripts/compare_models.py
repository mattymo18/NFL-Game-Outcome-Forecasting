"""
Compare saved models' validation metrics and produce a summary table.
Reads results/*_metrics.json and models/training_metrics.json, then writes CSV.
"""
from pathlib import Path
import json
import pandas as pd

RESULTS = Path('results')
MODEL_DIR = Path('models')
OUT = RESULTS / 'model_comparison.csv'

rows = []
for p in RESULTS.glob('*_metrics.json'):
    name = p.name.split('_')[0]
    try:
        with open(p, 'r') as f:
            j = json.load(f)
    except Exception:
        continue
    j['model'] = name
    rows.append(j)

baseline_metrics_path = MODEL_DIR / 'training_metrics.json'
if baseline_metrics_path.exists():
    try:
        with open(baseline_metrics_path, 'r') as f:
            baseline = json.load(f)
        baseline_entry = {'model': 'baseline'}
        # flatten nested metric dicts if present
        if 'win_model' in baseline:
            baseline_entry.update({
                ('win_auc' if k == 'roc_auc' else f'win_{k}'):
                v for k, v in baseline['win_model'].items()
            })
        if 'spread_model' in baseline:
            baseline_entry.update({f'spread_{k}': v for k, v in baseline['spread_model'].items()})
        baseline_entry['validation_season'] = baseline.get('validation_season')
        rows.append(baseline_entry)
    except Exception:
        pass

if rows:
    df = pd.DataFrame(rows)
    df = df.set_index('model')
    df.to_csv(OUT)
    print('\\n' + '='*120)
    print('MODEL COMPARISON - VALIDATION METRICS')
    print('='*120)
    # Sort by best AUC or accuracy for easy comparison
    if 'win_auc' in df.columns:
        df_sorted = df.sort_values('win_auc', ascending=False)
    else:
        df_sorted = df.sort_values('win_accuracy', ascending=False)
    
    # Format numeric columns for readability
    display_df = df_sorted.round(4).copy()
    with pd.option_context('display.max_columns', None, 'display.width', 200, 'display.max_colwidth', 15):
        print(display_df.to_string())
    print('\\n' + '='*120)
    print(f'Metrics saved to: {OUT}')
    print('='*120 + '\\n')
else:
    print('No metrics found in results or models/')
