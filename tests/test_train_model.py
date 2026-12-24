import pandas as pd

from src.train_model import (
    evaluate_spread_model,
    evaluate_win_model,
    train_spread_model,
    train_win_model,
)


def test_train_win_and_spread_models_fit():
    X = pd.DataFrame(
        {
            "is_home": [1, 0, 1, 0],
            "elo_diff": [20, -10, 15, -5],
            "points_for_avg_3": [25.0, 18.0, 28.0, 17.0],
            "points_against_avg_3": [20.0, 22.0, 19.0, 21.0],
            "point_diff_avg_3": [5.0, -4.0, 9.0, -4.0],
            "win_pct_3": [0.75, 0.25, 1.0, 0.0],
            "points_for_avg_5": [24.0, 17.0, 27.0, 16.0],
            "points_against_avg_5": [21.0, 23.0, 20.0, 22.0],
            "point_diff_avg_5": [3.0, -6.0, 7.0, -6.0],
            "win_pct_5": [0.6, 0.2, 0.8, 0.0],
            "rest_days": [7, 7, 7, 7],
            "opp_elo_pre": [1480.0, 1510.0, 1485.0, 1505.0],
            "opp_win_pct_3": [0.5, 0.5, 0.4, 0.7],
            "opp_point_diff_avg_3": [2.0, -1.0, 1.0, -2.0],
            "qb_qbr_total_avg_3": [65.0, 55.0, 72.0, 50.0],
            "qb_pts_added_avg_3": [3.5, 1.0, 4.0, 0.5],
            "def_sacks_avg_3": [2.5, 1.8, 3.0, 1.5],
            "def_hurries_avg_3": [8.0, 6.0, 10.0, 5.0],
            "st_tds_avg_3": [0.2, 0.1, 0.3, 0.0],
            "st_snap_pct_avg_3": [0.34, 0.28, 0.36, 0.25],
            "opp_qb_qbr_avg_3": [55.0, 65.0, 50.0, 70.0],
            "opp_def_sacks_avg_3": [1.8, 2.5, 1.5, 3.0],
            "opp_st_tds_avg_3": [0.1, 0.2, 0.05, 0.25],
            "opp_st_snap_pct_avg_3": [0.28, 0.34, 0.24, 0.37],
        }
    )
    y_win = pd.Series([1, 0, 1, 0])
    y_spread = pd.Series([7.0, -3.0, 10.0, -4.0])

    win_model = train_win_model(X, y_win)
    spread_model = train_spread_model(X, y_spread)

    win_metrics = evaluate_win_model(win_model, X, y_win)
    spread_metrics = evaluate_spread_model(spread_model, X, y_spread)

    assert win_metrics["accuracy"] >= 0.5
    assert win_metrics["roc_auc"] >= 0.5
    assert spread_metrics["rmse"] >= 0.0
    assert spread_metrics["mae"] >= 0.0
