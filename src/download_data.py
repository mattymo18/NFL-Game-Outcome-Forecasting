"""Refresh official NFLverse snapshots with fail-fast validation.

Downloads and schema/season validation finish before any local snapshot is
replaced. Files and manifest are written to a staging directory first. A failed
network request does not leave a mixture of fresh and stale input files.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import tempfile
from typing import Callable

import pandas as pd

from src import player_sources
from src.schedule_source import load_schedules
from src.config import (
    START_SEASON, END_SEASON, RAW_DATA_DIR, QBR_WEEKLY_FILENAME,
    WEEKLY_PLAYER_STATS_FILENAME, PFR_PASS_FILENAME, SNAP_COUNTS_FILENAME,
    INJURIES_FILENAME, PLAYER_IDS_FILENAME,
)


def _years(start: int = START_SEASON) -> list[int]:
    return list(range(start, END_SEASON + 1))


def download_games() -> pd.DataFrame:
    print("Downloading NFL schedules from NFLverse...")
    return load_schedules(_years(START_SEASON))


def validate_games(df: pd.DataFrame) -> None:
    required = {
        "game_id", "season", "week", "gameday", "home_team", "away_team",
        "home_score", "away_score",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Schedule missing required columns: {sorted(missing)}")
    player_sources.validate_seasons(df, _years(START_SEASON), "schedule")
    player_sources.validate_weeks(df, "schedule")
    identifiers = ["game_id", "home_team", "away_team", "gameday"]
    if df[identifiers].isna().any().any() or df["game_id"].duplicated().any():
        raise ValueError("Schedule has missing identifiers or duplicate game IDs")
    if df["home_team"].eq(df["away_team"]).any():
        raise ValueError("Schedule contains a team playing itself")
    if pd.to_datetime(df["gameday"], errors="coerce").isna().any():
        raise ValueError("Schedule contains invalid game dates")
    scores = df[["home_score", "away_score"]]
    if any(not pd.api.types.is_numeric_dtype(scores[c]) for c in scores):
        raise ValueError("Schedule score columns must be numeric")
    if scores.isna().sum(axis=1).eq(1).any() or scores.lt(0).any().any():
        raise ValueError("Schedule contains partial or negative scores")
    print("Schedule validation passed.")


def download_qbr_weekly() -> pd.DataFrame:
    return player_sources.load_qbr_weekly(_years(START_SEASON))


def download_weekly_player_stats() -> pd.DataFrame:
    return player_sources.load_weekly_player_stats(_years(START_SEASON))


def download_pfr_pass() -> pd.DataFrame:
    return player_sources.load_pfr_pass(_years(max(START_SEASON, 2018)))


def download_snap_counts() -> pd.DataFrame:
    # The official 2012 asset is empty. 2013 is the first nonempty season.
    # Explicit lower bound avoids silently dropping any requested season.
    return player_sources.load_snap_counts(_years(max(START_SEASON, 2013)))


def download_injuries() -> pd.DataFrame:
    return player_sources.load_injuries(_years(START_SEASON))


def download_player_ids() -> pd.DataFrame:
    return player_sources.load_player_ids()


def validate_historical_player_joins(games: pd.DataFrame, stats: pd.DataFrame) -> None:
    """Catch changed team aliases or missing completed historical team-games."""
    played = games.loc[
        (games["season"] < END_SEASON)
        & games[["home_score", "away_score"]].notna().all(axis=1)
    ]
    keys = ["season", "week", "team"]
    teams = pd.concat([
        played[["season", "week", "home_team"]].rename(columns={"home_team": "team"}),
        played[["season", "week", "away_team"]].rename(columns={"away_team": "team"}),
    ], ignore_index=True)
    player_keys = stats[["season", "week", "recent_team"]].rename(columns={"recent_team": "team"})
    joined = teams.merge(player_keys.drop_duplicates(), on=keys, how="left", indicator=True)
    missing = joined.loc[joined["_merge"] == "left_only", keys]
    if not missing.empty:
        raise ValueError(
            f"Weekly player stats missing {len(missing)} historical team-game joins; "
            f"examples: {missing.head(5).to_dict('records')}"
        )


def _collect_snapshots() -> dict[str, pd.DataFrame]:
    games = download_games()
    validate_games(games)
    snapshots = {"games_raw.parquet": games}
    downloads: list[tuple[str, Callable[[], pd.DataFrame]]] = [
        (QBR_WEEKLY_FILENAME, download_qbr_weekly),
        (WEEKLY_PLAYER_STATS_FILENAME, download_weekly_player_stats),
        (PFR_PASS_FILENAME, download_pfr_pass),
        (SNAP_COUNTS_FILENAME, download_snap_counts),
        (INJURIES_FILENAME, download_injuries),
        (PLAYER_IDS_FILENAME, download_player_ids),
    ]
    for filename, fetch in downloads:
        print(f"Downloading {filename}...")
        snapshots[filename] = fetch()
    validate_historical_player_joins(games, snapshots[WEEKLY_PLAYER_STATS_FILENAME])
    return snapshots


def _write_snapshots(snapshots: dict[str, pd.DataFrame], directory: Path) -> None:
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_seasons": _years(START_SEASON),
        "known_source_limits": {"pfr_pass_start": 2018, "snap_counts_start": 2013},
        "files": {},
    }
    for filename, df in snapshots.items():
        info = {"rows": len(df)}
        if "season" in df:
            info["rows_by_season"] = {str(int(year)): int(n) for year, n in df.groupby("season").size().items()}
            week = "week_num" if "week_num" in df else "week"
            if week in df:
                info["last_week_by_season"] = {str(int(year)): int(n) for year, n in df.groupby("season")[week].max().items()}
        manifest["files"][filename] = info

    games = snapshots.get("games_raw.parquet")
    warnings = []
    if games is not None:
        completed = games.loc[games[["home_score", "away_score"]].notna().all(axis=1)]
        latest = completed.groupby("season")["week"].max()
        for filename, info in manifest["files"].items():
            if filename == "games_raw.parquet":
                continue
            for season, source_week in info.get("last_week_by_season", {}).items():
                finished_week = latest.get(int(season))
                if finished_week is not None and source_week < finished_week:
                    warnings.append(f"{filename}: season {season} through week {source_week}; completed schedule through week {int(finished_week)}")
    manifest["coverage_warnings"] = warnings
    for warning in warnings:
        print(f"Source coverage warning: {warning}")

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nfl-refresh-", dir=directory) as tmp:
        stage = Path(tmp)
        for filename, df in snapshots.items():
            df.to_parquet(stage / filename, index=False)
            with (stage / filename).open("rb") as handle:
                manifest["files"][filename]["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        manifest_name = "source_manifest.json"
        (stage / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n")
        # If a write fails during final promotion, restore existing files.
        # A process kill during the short multi-file rename cannot be atomic.
        names = [*snapshots, manifest_name]
        backup = stage / "previous"
        backup.mkdir()
        promoted: list[str] = []
        saved: list[str] = []
        try:
            for filename in names:
                target = directory / filename
                if target.exists():
                    target.replace(backup / filename)
                    saved.append(filename)
                (stage / filename).replace(target)
                promoted.append(filename)
        except OSError:
            for filename in promoted:
                (directory / filename).unlink(missing_ok=True)
            for filename in saved:
                (backup / filename).replace(directory / filename)
            raise
    print(f"Saved {len(snapshots)} validated raw snapshots and source_manifest.json")


def run() -> None:
    snapshots = _collect_snapshots()
    _write_snapshots(snapshots, RAW_DATA_DIR)
