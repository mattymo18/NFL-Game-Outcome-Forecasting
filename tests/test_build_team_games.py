import pandas as pd

from src.build_team_games import (
    add_game_results,
    create_away_rows,
    create_home_rows,
)


def test_create_home_and_away_rows():
    raw = pd.DataFrame(
        {
            "game_id": [1],
            "season": [2025],
            "week": [1],
            "gameday": ["2025-09-10"],
            "home_team": ["NE"],
            "away_team": ["NYJ"],
            "home_score": [24],
            "away_score": [17],
        }
    )

    home = create_home_rows(raw)
    away = create_away_rows(raw)

    assert home.shape[0] == 1
    assert away.shape[0] == 1
    assert home.loc[0, "team"] == "NE"
    assert away.loc[0, "team"] == "NYJ"
    assert home.loc[0, "points_for"] == 24
    assert away.loc[0, "points_for"] == 17


def test_add_game_results_assigns_win_and_point_diff():
    data = pd.DataFrame(
        {
            "points_for": [30, 10],
            "points_against": [20, 14],
        }
    )

    result = add_game_results(data)

    assert result.loc[0, "win"] == 1
    assert result.loc[0, "point_diff"] == 10
    assert result.loc[1, "win"] == 0
    assert result.loc[1, "point_diff"] == -4


def test_unplayed_game_is_not_labeled_a_loss():
    data = pd.DataFrame({"points_for": [21.0, float("nan"), 21.0, 14.0],
                         "points_against": [14.0, float("nan"), float("nan"), 14.0]})
    result = add_game_results(data)
    assert result.loc[0, "win"] == 1
    assert pd.isna(result.loc[1, "win"])
    assert pd.isna(result.loc[2, "win"])
    assert pd.isna(result.loc[2, "point_diff"])
    assert result.loc[3, "win"] == 0  # Preserve current tie convention.
