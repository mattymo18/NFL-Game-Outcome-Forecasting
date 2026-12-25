"""Synthetic source contracts: no network or production data."""
import pandas as pd
import pytest

from src import player_sources as sources
from src import download_data


def weekly_stats(season):
    return pd.DataFrame({
        "player_id": ["test"], "player_name": ["A"], "player_display_name": ["A"],
        "position": ["QB"], "position_group": ["QB"], "team": ["NE"],
        "season": [season], "week": [1], "season_type": ["REG"],
        "opponent_team": ["NYJ"], "special_teams_tds": [0],
        "fantasy_points": [10.0], "fantasy_points_ppr": [10.0],
    })


def test_modern_player_stats_preserve_legacy_join_name(monkeypatch):
    calls = []
    def fetch(asset):
        calls.append(asset)
        return weekly_stats(int(asset.split("_")[-1].split(".")[0]))
    monkeypatch.setattr(sources, "fetch_parquet", fetch)
    result = sources.load_weekly_player_stats([2025, 2026])
    assert set(calls) == {sources.PLAYER_STATS.format(season=y) for y in [2025, 2026]}
    assert result["recent_team"].tolist() == ["NE", "NE"]
    assert result["season"].tolist() == [2025, 2026]
    assert "team" not in result


@pytest.mark.parametrize("problem", ["empty", "missing_col", "wrong_season", "invalid_week", "non_numeric"])
def test_source_contract_rejects_bad_provider_data(monkeypatch, problem):
    frame = weekly_stats(2025)
    if problem == "empty":
        frame = frame.iloc[:0]
    elif problem == "missing_col":
        frame = frame.drop(columns="team")
    elif problem == "wrong_season":
        frame["season"] = 2024
    elif problem == "invalid_week":
        frame["week"] = 0
    else:
        frame["special_teams_tds"] = "not numeric"
    monkeypatch.setattr(sources, "fetch_parquet", lambda _: frame)
    with pytest.raises(ValueError):
        sources.load_weekly_player_stats([2025])


def qbr_fixture():
    return pd.DataFrame({
        "season": [2025, 2025], "nflverse_game_id": ["2025_01_NE_NYJ", "2025_19_NE_NYJ"],
        "week_num": [1, 1], "team_abb": ["NE", "NE"], "player_id": [1, 1],
        "qbr_total": [50.0, 99.0], "pts_added": [1.0, 2.0],
        "epa_total": [2.0, 3.0], "sack": [0.0, 1.0], "exp_sack": [0.0, 1.0],
        "qualified": [True, True],
    })


def test_qbr_postseason_uses_schedule_week(monkeypatch):
    monkeypatch.setattr(sources, "fetch_parquet", lambda _: qbr_fixture())
    result = sources.load_qbr_weekly([2025])
    assert result["week_num"].tolist() == [1, 19]


def test_qbr_wrong_game_season_rejected(monkeypatch):
    frame = qbr_fixture()
    frame.loc[1, "nflverse_game_id"] = "2024_19_NE_NYJ"
    monkeypatch.setattr(sources, "fetch_parquet", lambda _: frame)
    with pytest.raises(ValueError, match="game ID/season mismatch"):
        sources.load_qbr_weekly([2025])


@pytest.mark.parametrize("problem", ["duplicate", "missing_season", "partial_score", "bad_date"])
def test_schedule_validation_fails_before_write(monkeypatch, problem):
    monkeypatch.setattr(download_data, "START_SEASON", 2025)
    monkeypatch.setattr(download_data, "END_SEASON", 2025)
    df = pd.DataFrame({"game_id": ["g"], "season": [2025], "week": [1],
                       "gameday": ["2025-09-01"], "home_team": ["A"],
                       "away_team": ["B"], "home_score": [21.0], "away_score": [14.0]})
    if problem == "duplicate":
        df = pd.concat([df, df])
    elif problem == "missing_season":
        df["season"] = 2024
    elif problem == "partial_score":
        df["away_score"] = float("nan")
    else:
        df["gameday"] = "invalid"
    with pytest.raises(ValueError):
        download_data.validate_games(df)


def test_failed_refresh_does_not_replace_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(download_data, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(download_data, "START_SEASON", 2025)
    monkeypatch.setattr(download_data, "END_SEASON", 2025)
    existing = tmp_path / "games_raw.parquet"
    existing.write_bytes(b"untouched existing snapshot")
    frame = pd.DataFrame({"game_id": ["g"], "season": [2025], "week": [1],
                          "gameday": ["2025-09-01"], "home_team": ["A"],
                          "away_team": ["B"], "home_score": [21], "away_score": [14]})
    monkeypatch.setattr(download_data, "download_games", lambda: frame)
    def fail():
        raise RuntimeError("upstream unavailable")
    monkeypatch.setattr(download_data, "download_qbr_weekly", fail)
    with pytest.raises(RuntimeError, match="upstream unavailable"):
        download_data.run()
    assert existing.read_bytes() == b"untouched existing snapshot"
    assert not (tmp_path / "source_manifest.json").exists()


def test_manifest_warns_about_lagging_source(tmp_path):
    import json
    games = pd.DataFrame({
        "season": [2025], "week": [2], "home_score": [21], "away_score": [14],
    })
    qbr = pd.DataFrame({"season": [2025], "week_num": [1]})
    download_data._write_snapshots({"games_raw.parquet": games, "qbr.parquet": qbr}, tmp_path)
    manifest = json.loads((tmp_path / "source_manifest.json").read_text())
    assert manifest["coverage_warnings"] == [
        "qbr.parquet: season 2025 through week 1; completed schedule through week 2"
    ]


@pytest.mark.parametrize("first_year,modern,historical", [(2020, "LV", "OAK"), (2016, "LA", "STL"), (2017, "LAC", "SD")])
def test_player_team_alias_respects_relocation_season(first_year, modern, historical):
    frame = pd.DataFrame({
        "season": [first_year - 1, first_year, first_year - 1],
        "team": [modern, modern, "NE"],
        "opponent_team": ["NE", "NE", modern],
    })
    converted = sources.normalize_player_team_codes(frame)
    assert converted["team"].tolist() == [historical, modern, "NE"]
    assert converted["opponent_team"].tolist() == ["NE", "NE", historical]
    assert frame["team"].tolist() == [modern, modern, "NE"]


def test_missing_historical_team_join_fails(monkeypatch):
    monkeypatch.setattr(download_data, "END_SEASON", 2026)
    games = pd.DataFrame({"season": [2019, 2026], "week": [1, 1],
                          "home_team": ["OAK", "LV"], "away_team": ["NE", "NE"],
                          "home_score": [21, 21], "away_score": [14, 14]})
    stats = pd.DataFrame({"season": [2019, 2019], "week": [1, 1], "recent_team": ["LV", "NE"]})
    with pytest.raises(ValueError, match="missing 1 historical team-game"):
        download_data.validate_historical_player_joins(games, stats)
    stats.loc[0, "recent_team"] = "OAK"
    download_data.validate_historical_player_joins(games, stats)
