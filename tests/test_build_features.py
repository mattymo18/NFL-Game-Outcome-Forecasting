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


def test_rolling_never_leaks_across_teams():
    df = pd.DataFrame({
        "team": ["B", "A", "B", "A"],
        "gameday": pd.to_datetime(["2025-09-08", "2025-09-08", "2025-09-15", "2025-09-15"]),
        "points_for": [30, 10, 40, 20],
    })
    result = add_team_rolling_features(df).sort_values(["team", "gameday"])
    assert pd.isna(result.iloc[0]["points_for_avg_3"])
    assert result.iloc[1]["points_for_avg_3"] == 10.0
    assert pd.isna(result.iloc[2]["points_for_avg_3"])
    assert result.iloc[3]["points_for_avg_3"] == 30.0


def test_imputation_does_not_use_future_seasons():
    from src.build_features import impute_prev_season_baselines
    base = pd.DataFrame({"season": [2024, 2024], "team": ["A", "A"], "feature": [float("nan"), 10.0]})
    expanded = pd.concat([base, pd.DataFrame({"season": [2025, 2025], "team": ["A", "B"], "feature": [float("nan"), 100.0]})], ignore_index=True)
    result = impute_prev_season_baselines(expanded)
    assert pd.isna(result.loc[0, "feature"])
    assert result.loc[1, "feature"] == 10.0
    assert result.loc[2, "feature"] == 10.0


def test_qb_replacement_scores_are_strictly_prior_week():
    from src.build_features import add_qb_availability_features
    teams = pd.DataFrame({
        "season": [2025, 2025], "week": [1, 2], "team": ["A", "A"],
        "gameday": pd.to_datetime(["2025-09-07", "2025-09-14"]),
    })
    injuries = pd.DataFrame(columns=["season", "week", "team", "position", "report_status", "practice_status"])
    snaps = pd.DataFrame({
        "season": [2025, 2025], "week": [1, 2], "team": ["A", "A"],
        "position": ["QB", "QB"], "pfr_player_id": ["QB1", "QB1"], "offense_pct": [1.0, 1.0],
    })
    qbr = pd.DataFrame({
        "season": [2025, 2025], "week_num": [1, 1],
        "player_id": [1, 2], "qbr_total": [50.0, 30.0], "qualified": [True, True],
    })
    ids = pd.DataFrame({"pfr_id": ["QB1", "QB2"], "espn_id": [1, 2]})
    future = pd.DataFrame({
        "season": [2025, 2025], "week_num": [2, 3],
        "player_id": [1, 1], "qbr_total": [100.0, 100.0], "qualified": [True, True],
    })
    expected = add_qb_availability_features(teams, injuries, snaps, qbr, ids)
    updated = add_qb_availability_features(teams, injuries, snaps, pd.concat([qbr, future]), ids)
    assert pd.isna(expected.iloc[0]["qb_replacement_score"])
    assert expected.iloc[1]["qb_replacement_score"] == 15.0
    pd.testing.assert_series_equal(expected["qb_replacement_score"], updated["qb_replacement_score"])


def test_qbr_postseason_rows_do_not_join_to_regular_season():
    from src.player_sources import normalize_qbr_weeks
    qbr = pd.DataFrame({
        "season": [2025, 2025], "nflverse_game_id": ["2025_01_NE_NYJ", "2025_19_NE_NYJ"],
        "week_num": [1, 1], "team_abb": ["NE", "NE"], "player_id": [1, 1],
        "qbr_total": [50.0, 99.0], "pts_added": [1.0, 2.0], "epa_total": [1.0, 2.0],
        "sack": [0.0, 0.0], "exp_sack": [0.0, 0.0], "qualified": [True, True],
    })
    teams = pd.DataFrame({"season": [2025, 2025], "week": [1, 19], "team": ["NE", "NE"]})
    result = add_qb_features(teams, normalize_qbr_weeks(qbr))
    assert result["qb_qbr_total"].tolist() == [50.0, 99.0]
