"""Exercise the real main() entry point with isolated synthetic sources."""
import hashlib
import json

import pandas as pd

import main
from src import build_features, build_team_games, download_data, train_model
from src.data_contract import validate_dataset


def test_main_pipeline_from_fixture_to_models(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    models = tmp_path / "models"
    for path in (raw, processed, models):
        path.mkdir()

    monkeypatch.setattr(download_data, "START_SEASON", 2023)
    monkeypatch.setattr(download_data, "END_SEASON", 2025)
    for module in (download_data, build_features, build_team_games):
        monkeypatch.setattr(module, "RAW_DATA_DIR", raw)
    for module in (build_features, build_team_games, train_model):
        monkeypatch.setattr(module, "PROCESSED_DATA_DIR", processed)
    monkeypatch.setattr(train_model, "MODEL_DIR", models)

    games = []
    qbr = []
    stats = []
    pfr = []
    snaps = []
    injuries = []
    for season in (2023, 2024, 2025):
        for week in (1, 2, 3, 4):
            game_id = f"{season}_{week:02d}_B_A"
            played = not (season == 2025 and week == 4)
            games.append({
                "game_id": game_id, "season": season, "week": week,
                "gameday": pd.Timestamp(season, 9, week * 5),
                "home_team": "A", "away_team": "B",
                "home_score": 21.0 if played else float("nan"),
                "away_score": 14.0 if played else float("nan"),
            })
            for team, opponent, espn_id in (("A", "B", 1), ("B", "A", 2)):
                injuries.append({
                    "season": season, "week": week, "team": team, "position": "QB",
                    "report_status": "Questionable", "practice_status": "Full Participation in Practice",
                })
                if not played:
                    continue
                qbr.append({
                    "season": season, "week_num": week, "team_abb": team,
                    "player_id": espn_id, "qbr_total": 50.0 + espn_id,
                    "pts_added": 1.0, "epa_total": 2.0, "sack": 0.0,
                    "exp_sack": 0.0, "qualified": True,
                })
                stats.append({"season": season, "week": week, "recent_team": team,
                              "position": "QB", "special_teams_tds": 0.0})
                pfr.append({"season": season, "week": week, "team": team,
                            "opponent": opponent, "times_sacked": 1.0,
                            "def_times_blitzed": 2.0, "def_times_hurried": 3.0,
                            "def_times_hitqb": 1.0})
                snaps.append({"game_id": game_id, "season": season, "week": week,
                              "team": team, "position": "QB", "pfr_player_id": f"q{espn_id}",
                              "offense_pct": 1.0, "st_pct": 0.0, "st_snaps": 0.0})

    fixture_data = {
        "download_games": games,
        "download_qbr_weekly": qbr,
        "download_weekly_player_stats": stats,
        "download_pfr_pass": pfr,
        "download_snap_counts": snaps,
        "download_injuries": injuries,
        "download_player_ids": [{"pfr_id": "q1", "espn_id": 1}, {"pfr_id": "q2", "espn_id": 2}],
    }
    for function, records in fixture_data.items():
        monkeypatch.setattr(download_data, function, lambda rows=records: pd.DataFrame(rows))

    main.main()

    manifest = json.loads((raw / "source_manifest.json").read_text())
    assert manifest["requested_seasons"] == [2023, 2024, 2025]
    assert len(manifest["files"]) == 7
    for filename, info in manifest["files"].items():
        assert info["sha256"] == hashlib.sha256((raw / filename).read_bytes()).hexdigest()
    features = pd.read_parquet(processed / build_features.FEATURES_FILENAME)
    assert len(features) == 24
    assert validate_dataset(features).is_valid
    future = features.loc[(features["season"] == 2025) & (features["week"] == 4)]
    assert future[["win", "point_diff"]].isna().all().all()
    assert (models / train_model.WIN_MODEL_FILENAME).exists()
    assert (models / train_model.SPREAD_MODEL_FILENAME).exists()
    metrics = json.loads((models / train_model.METRICS_FILENAME).read_text())
    assert metrics["validation_season"] == 2025
