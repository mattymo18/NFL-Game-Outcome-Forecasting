import pickle

import numpy as np
import pandas as pd

from src import predict_weekly


class DummyClassifier:
    def predict_proba(self, X):
        return np.tile([0.3, 0.7], (len(X), 1))


class DummyRegressor:
    def predict(self, X):
        return [4.0] * len(X)


def test_predict_weekly_generates_home_predictions(tmp_path, monkeypatch):
    schedule = pd.DataFrame(
        {
            "season": [2025],
            "week": [1],
            "game_id": [100],
            "home_team": ["NE"],
            "away_team": ["NYJ"],
            "gameday": ["2025-09-10"],
            "home_score": [None],
            "away_score": [None],
        }
    )

    def fake_import_schedules(years):
        return schedule.copy()

    monkeypatch.setattr(predict_weekly, "load_schedules", fake_import_schedules)

    features = pd.DataFrame(
        {
            "season": [2025, 2025],
            "week": [0, 0],
            "game_id": [90, 91],
            "team": ["NE", "NYJ"],
            "opponent": ["NYJ", "NE"],
            "is_home": [1, 0],
            "gameday": ["2025-09-03", "2025-09-03"],
            "elo_pre": [1550.0, 1500.0],
            "points_for": [30.0, 20.0],
            "points_for_avg_3": [30.0, 20.0],
            "points_against_avg_3": [20.0, 25.0],
            "point_diff_avg_3": [10.0, -5.0],
            "win_pct_3": [1.0, 0.25],
            "points_for_avg_5": [28.0, 22.0],
            "points_against_avg_5": [18.0, 26.0],
            "point_diff_avg_5": [10.0, -4.0],
            "win_pct_5": [0.8, 0.4],
            "rest_days": [7, 7],
            "qb_qbr_total_avg_3": [70.0, 55.0],
            "qb_pts_added_avg_3": [4.0, 1.0],
            "def_sacks_avg_3": [3.0, 2.0],
            "def_hurries_avg_3": [10.0, 8.0],
            "st_tds_avg_3": [0.2, 0.1],
            "st_snap_pct_avg_3": [0.35, 0.28],
            "opp_qb_qbr_avg_3": [55.0, 70.0],
            "opp_def_sacks_avg_3": [2.0, 3.0],
            "opp_st_tds_avg_3": [0.1, 0.2],
            "opp_st_snap_pct_avg_3": [0.28, 0.35],
        }
    )
    features["gameday"] = pd.to_datetime(features["gameday"])

    features_path = tmp_path / "team_games_features.parquet"
    features.to_parquet(features_path)

    # Mock the current auxiliary-source schemas so this test never needs the
    # machine's raw files or a network call.
    snap_counts = pd.DataFrame(
        {
            "season": [2025, 2025],
            "week": [0, 0],
            "team": ["NE", "NYJ"],
            "position": ["QB", "QB"],
            "offense_pct": [1.0, 0.9],
            "pfr_player_id": ["TestQB1", "TestQB2"],
        }
    )
    qbr_weekly = pd.DataFrame(
        {"season": [2024, 2024], "week_num": [1, 1], "player_id": [1, 2], "qbr_total": [70.0, 55.0], "qualified": [True, True]}
    )
    player_ids = pd.DataFrame({"pfr_id": ["TestQB1", "TestQB2"], "espn_id": [1, 2]})
    empty_injuries = pd.DataFrame(columns=["week", "position", "team", "report_status"])
    monkeypatch.setattr(predict_weekly, "load_snap_counts", lambda: snap_counts.copy())
    monkeypatch.setattr(predict_weekly, "load_qbr_weekly", lambda: qbr_weekly.copy())
    monkeypatch.setattr(predict_weekly, "load_player_ids", lambda: player_ids.copy())
    monkeypatch.setattr(predict_weekly, "load_injuries", lambda years: empty_injuries.copy())

    monkeypatch.setattr(predict_weekly, "load_features", lambda: pd.read_parquet(features_path))
    monkeypatch.setattr(predict_weekly, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(predict_weekly, "PROCESSED_DATA_DIR", tmp_path)
    monkeypatch.setattr(predict_weekly, "PREDICTIONS_DIR", tmp_path / "predictions")

    model_dir = tmp_path / "models"
    prediction_dir = tmp_path / "predictions"
    model_dir.mkdir()
    prediction_dir.mkdir()

    with open(model_dir / predict_weekly.WIN_MODEL_FILENAME, "wb") as fh:
        pickle.dump(DummyClassifier(), fh)
    with open(model_dir / predict_weekly.SPREAD_MODEL_FILENAME, "wb") as fh:
        pickle.dump(DummyRegressor(), fh)

    predictions = predict_weekly.predict_weekly(2025, 1)

    assert predictions.shape[0] == 1
    assert predictions.loc[0, "home_team"] == "NE"
    assert predictions.loc[0, "away_team"] == "NYJ"
    assert predictions.loc[0, "predicted_win_prob"] == 0.7
    assert predictions.loc[0, "predicted_home_point_diff"] == 4.0
    assert (prediction_dir / "weekly_2025_week_1.csv").exists()



def test_load_schedule_excludes_completed_games_and_other_weeks(monkeypatch):
    schedule = pd.DataFrame(
        {
            "season": [2025, 2025, 2025],
            "week": [1, 1, 2],
            "game_id": [100, 101, 102],
            "home_team": ["NE", "BUF", "NYJ"],
            "away_team": ["NYJ", "MIA", "NE"],
            "gameday": ["2025-09-10", "2025-09-08", "2025-09-17"],
            "home_score": [None, 24, None],
            "away_score": [None, 17, None],
        }
    )
    monkeypatch.setattr(predict_weekly, "load_schedules", lambda years: schedule.copy())

    upcoming = predict_weekly.load_schedule(2025, 1)

    assert upcoming["game_id"].tolist() == [100]
    assert upcoming["home_score"].isna().all()
