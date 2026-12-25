import pandas as pd
import pytest

from src.data_contract import validate_dataset
from src.train_model import FEATURE_COLUMNS


def _make_valid_frame(n_games: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(n_games):
        game_id = f"2024_01_TEAM{i}_TEAM{i}B"
        for is_home, team, opponent in [(1, f"T{i}A", f"T{i}B"), (0, f"T{i}B", f"T{i}A")]:
            row = {col: 1.0 for col in FEATURE_COLUMNS}
            row.update(
                {
                    "season": 2024,
                    "week": 1,
                    "game_id": game_id,
                    "team": team,
                    "opponent": opponent,
                    "gameday": pd.Timestamp("2024-09-08"),
                    "is_home": is_home,
                    "win": is_home,
                    "point_diff": 7.0 if is_home else -7.0,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_valid_dataset_passes():
    df = _make_valid_frame()
    report = validate_dataset(df)
    assert report.is_valid
    assert report.errors == []


def test_missing_columns_flagged():
    df = _make_valid_frame().drop(columns=["elo_diff"])
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("Missing required columns" in e for e in report.errors)


def test_invalid_is_home_flagged():
    df = _make_valid_frame()
    df.loc[0, "is_home"] = 2
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("is_home" in e for e in report.errors)


def test_duplicate_game_team_flagged():
    df = _make_valid_frame()
    dup = df.iloc[[0]].copy()
    df = pd.concat([df, dup], ignore_index=True)
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("Duplicate (game_id, team)" in e for e in report.errors)


def test_non_binary_win_flagged():
    df = _make_valid_frame()
    df.loc[0, "win"] = 5
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("win contains non-binary" in e for e in report.errors)


def test_uneven_game_rows_fails():
    df = _make_valid_frame()
    # Drop one side of a game so that game_id has only 1 row instead of 2.
    df = df.drop(df.index[1]).reset_index(drop=True)
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("do not have exactly 2 team rows" in e for e in report.errors)


def test_empty_dataset_flagged():
    df = _make_valid_frame().iloc[0:0]
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("empty" in e for e in report.errors)


def test_invalid_incomplete_game_target_fails():
    df = _make_valid_frame()
    df.loc[0, "point_diff"] = float("nan")
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("both be present" in e for e in report.errors)


def test_paired_targets_must_be_symmetric():
    df = _make_valid_frame()
    df.loc[0, "point_diff"] = 10.0
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("Paired game targets" in e for e in report.errors)


@pytest.mark.parametrize("field,value", [("opponent", "wrong"), ("week", 2), ("gameday", pd.Timestamp("2024-09-09"))])
def test_paired_identifiers_must_agree(field, value):
    df = _make_valid_frame()
    df.loc[0, field] = value
    report = validate_dataset(df)
    assert not report.is_valid
    assert any("inconsistent opponent" in e for e in report.errors)
