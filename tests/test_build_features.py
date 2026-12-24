import pandas as pd

from src.build_features import (
    add_opponent_features,
    add_pass_defense_features,
    add_qb_features,
    add_special_teams_features,
    add_team_rolling_features,
    compute_elo_ratings,
    merge_elo_features,
)


def test_compute_elo_ratings_starts_at_1500():
    raw_games = pd.DataFrame(
        {
            "game_id": [1, 2],
            "season": [2025, 2025],
            "week": [1, 2],
            "gameday": ["2025-09-10", "2025-09-17"],
            "home_team": ["NE", "NYJ"],
            "away_team": ["NYJ", "NE"],
            "home_score": [24, 17],
            "away_score": [17, 20],
        }
    )

    elo = compute_elo_ratings(raw_games)

    assert elo.shape[0] == 2
    assert elo.loc[0, "home_elo_pre"] == 1500.0
    assert elo.loc[0, "away_elo_pre"] == 1500.0
    assert "home_elo_post" in elo.columns
    assert "away_elo_post" in elo.columns


def test_rolling_features_shift_by_one_game():
    team_games = pd.DataFrame(
        {
            "game_id": [1, 2],
            "team": ["NE", "NE"],
            "opponent": ["NYJ", "NYJ"],
            "is_home": [1, 0],
            "gameday": ["2025-09-10", "2025-09-17"],
            "points_for": [24, 17],
            "points_against": [17, 20],
            "point_diff": [7, -3],
            "win": [1, 0],
        }
    )
    team_games["gameday"] = pd.to_datetime(team_games["gameday"])

    rolled = add_team_rolling_features(team_games)

    assert pd.isna(rolled.loc[0, "points_for_avg_3"])
    assert rolled.loc[1, "points_for_avg_3"] == 24.0
    assert rolled.loc[1, "win_pct_3"] == 1.0


def test_opponent_features_merge_values():
    team_games = pd.DataFrame(
        {
            "game_id": [1, 1],
            "team": ["NE", "NYJ"],
            "opponent": ["NYJ", "NE"],
            "is_home": [1, 0],
            "gameday": ["2025-09-10", "2025-09-10"],
            "points_for": [24, 17],
            "points_against": [17, 20],
            "point_diff": [7, -3],
            "win": [1, 0],
            "elo_pre": [1500.0, 1500.0],
            "win_pct_3": [pd.NA, pd.NA],
            "point_diff_avg_3": [pd.NA, pd.NA],
        }
    )
    team_games["gameday"] = pd.to_datetime(team_games["gameday"])

    merged = add_opponent_features(team_games)

    assert "opp_elo_pre" in merged.columns
    assert merged.loc[0, "opp_elo_pre"] == 1500.0
    assert merged.loc[1, "opp_elo_pre"] == 1500.0


def test_add_qb_and_special_teams_features():
    team_games = pd.DataFrame(
        {
            "game_id": [1],
            "season": [2025],
            "week": [1],
            "team": ["NE"],
            "opponent": ["NYJ"],
            "gameday": ["2025-09-10"],
            "points_for": [24],
            "points_against": [17],
            "point_diff": [7],
            "win": [1],
        }
    )
    team_games["gameday"] = pd.to_datetime(team_games["gameday"])

    qbr_weekly = pd.DataFrame(
        {
            "season": [2025],
            "week_num": [1],
            "team_abb": ["NE"],
            "qbr_total": [90.0],
            "pts_added": [5.0],
            "epa_total": [4.1],
            "sack": [-1.0],
            "exp_sack": [0],
        }
    )

    pfr_pass = pd.DataFrame(
        {
            "season": [2025],
            "week": [1],
            "team": ["NYJ"],
            "opponent": ["NE"],
            "times_sacked": [3.0],
            "def_times_blitzed": [6.0],
            "def_times_hurried": [8.0],
            "def_times_hitqb": [4.0],
        }
    )

    weekly_stats = pd.DataFrame(
        {
            "season": [2025],
            "week": [1],
            "recent_team": ["NE"],
            "position": ["P"],
            "special_teams_tds": [1.0],
        }
    )

    snap_counts = pd.DataFrame(
        {
            "game_id": [1],
            "team": ["NE"],
            "st_pct": [0.5],
            "st_snaps": [25],
        }
    )

    output = add_qb_features(team_games, qbr_weekly)
    output = add_pass_defense_features(output, pfr_pass)
    output = add_special_teams_features(output, weekly_stats, snap_counts)

    assert output.loc[0, "qb_qbr_total"] == 90.0
    assert output.loc[0, "qb_pts_added"] == 5.0
    assert output.loc[0, "def_sacks"] == 3.0
    assert output.loc[0, "def_blitzes"] == 6.0
    assert output.loc[0, "st_tds"] == 1.0
    assert output.loc[0, "st_snap_pct"] == 0.5
