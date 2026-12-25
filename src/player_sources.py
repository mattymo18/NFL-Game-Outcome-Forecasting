"""Maintained NFLverse Parquet adapters with explicit source contracts.

Read only official public release assets. Keep our existing downstream column
names so upgrades to source schemas fail clearly rather than quietly changing
joins. No implicit fallback to stale or missing seasons.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi
import pandas as pd


RELEASE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"
PLAYER_STATS = "stats_player/stats_player_week_{season}.parquet"
PFR_PASS = "pfr_advstats/advstats_week_pass_{season}.parquet"
SNAP_COUNTS = "snap_counts/snap_counts_{season}.parquet"
INJURIES = "injuries/injuries_{season}.parquet"
QBR = "espn_data/qbr_week_level.parquet"
PLAYERS = "players/players.parquet"

PLAYER_STATS_COLUMNS = [
    "player_id", "player_name", "player_display_name", "position",
    "position_group", "team", "season", "week", "season_type",
    "opponent_team", "special_teams_tds", "fantasy_points", "fantasy_points_ppr",
]
PFR_COLUMNS = [
    "season", "week", "team", "opponent", "times_sacked",
    "def_times_blitzed", "def_times_hurried", "def_times_hitqb",
]
SNAP_COLUMNS = [
    "game_id", "season", "week", "team", "position", "pfr_player_id",
    "offense_pct", "st_pct", "st_snaps",
]
INJURY_COLUMNS = [
    "season", "week", "team", "position", "report_status", "practice_status",
]
QBR_COLUMNS = [
    "season", "nflverse_game_id", "team_abb", "player_id", "qbr_total",
    "pts_added", "epa_total", "sack", "exp_sack", "qualified",
]
PLAYER_ID_COLUMNS = ["pfr_id", "espn_id"]

NUMERIC_COLUMNS = {
    "season", "week", "week_num", "special_teams_tds", "fantasy_points",
    "fantasy_points_ppr", "times_sacked", "def_times_blitzed",
    "def_times_hurried", "def_times_hitqb", "offense_pct", "st_pct",
    "st_snaps", "qbr_total", "pts_added", "epa_total", "sack", "exp_sack",
}


def fetch_parquet(asset: str) -> pd.DataFrame:
    """Read a release file, retrying only transient network/HTTP failures."""
    request = Request(f"{RELEASE_BASE}/{asset}", headers={"User-Agent": "nfl-outcome-forecasting"})
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60, context=context) as response:
                payload = response.read()
            return pd.read_parquet(BytesIO(payload))
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"NFLverse download failed: {asset} (HTTP {exc.code})") from exc
        except (URLError, TimeoutError) as exc:
            if attempt == 2:
                raise RuntimeError(f"NFLverse download failed: {asset}") from exc
        time.sleep(2 ** attempt)
    raise AssertionError("Unreachable")


def require_columns(frame: pd.DataFrame, columns: list[str], source: str) -> pd.DataFrame:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing required columns: {sorted(missing)}")
    for col in NUMERIC_COLUMNS.intersection(columns):
        if not pd.api.types.is_numeric_dtype(frame[col]):
            raise ValueError(f"{source}: {col} must be numeric")
    return frame


def validate_seasons(frame: pd.DataFrame, years: list[int], source: str) -> None:
    """Require nonempty results for EVERY requested season."""
    if frame.empty or frame["season"].isna().any():
        raise ValueError(f"{source}: empty data or missing season identifiers")
    observed = set(frame["season"].unique())
    expected = set(years)
    if expected != observed:
        raise ValueError(f"{source}: season coverage mismatch; missing={sorted(expected-observed)}, unexpected={sorted(observed-expected)}")


def validate_weeks(frame: pd.DataFrame, source: str, column: str = "week") -> None:
    weeks = frame[column]
    if weeks.isna().any() or not weeks.between(1, 22).all() or (weeks % 1 != 0).any():
        raise ValueError(f"{source}: invalid {column} (expected integer NFL schedule weeks 1–22)")


def _seasonal(template: str, years: list[int], columns: list[str]) -> pd.DataFrame:
    if not years:
        raise ValueError(f"{template}: no requested seasons")
    def load(year: int) -> pd.DataFrame:
        asset = template.format(season=year)
        frame = require_columns(fetch_parquet(asset), columns, asset)
        validate_seasons(frame, [year], asset)
        validate_weeks(frame, asset)
        return frame.loc[:, columns].copy()
    # Each request is independently validated; concatenation is in season order.
    with ThreadPoolExecutor(max_workers=4) as workers:
        frames = list(workers.map(load, years))
    return pd.concat(frames, ignore_index=True)


def normalize_player_team_codes(frame: pd.DataFrame) -> pd.DataFrame:
    """Map modern franchise labels to the schedule's historical team codes.

    The modern player-stat asset retroactively labels the Raiders as LV,
    Rams as LA and Chargers as LAC, even before their relocations. The
    schedule and existing team-game keys instead use OAK, STL and SD in
    those seasons. Restrict the conversion to the relevant old seasons.
    """
    frame = frame.copy()
    relocations = [(2020, "LV", "OAK"), (2016, "LA", "STL"), (2017, "LAC", "SD")]
    for first_season, modern, historical in relocations:
        for col in ("team", "opponent_team"):
            mask = (frame["season"] < first_season) & frame[col].eq(modern)
            frame.loc[mask, col] = historical
    return frame


def load_weekly_player_stats(years: list[int]) -> pd.DataFrame:
    frame = _seasonal(PLAYER_STATS, years, PLAYER_STATS_COLUMNS)
    return normalize_player_team_codes(frame).rename(columns={"team": "recent_team"})


def load_pfr_pass(years: list[int]) -> pd.DataFrame:
    return _seasonal(PFR_PASS, years, PFR_COLUMNS)


def load_snap_counts(years: list[int]) -> pd.DataFrame:
    return _seasonal(SNAP_COUNTS, years, SNAP_COLUMNS)


def load_injuries(years: list[int]) -> pd.DataFrame:
    return _seasonal(INJURIES, years, INJURY_COLUMNS)


def normalize_qbr_weeks(frame: pd.DataFrame) -> pd.DataFrame:
    """Use NFLverse game IDs for canonical season/week, including playoffs.

    ESPN's week_num starts again at 1 in the postseason, while the team-game
    schedule continues numbering through weeks 18–22. Joining the original
    ESPN week directly can put postseason information in regular-season rows.
    """
    frame = require_columns(frame, QBR_COLUMNS, QBR).copy()
    parts = frame["nflverse_game_id"].astype("string").str.extract(r"^(\d{4})_(\d{2})_[^_]+_[^_]+$")
    if parts.isna().any().any():
        raise ValueError(f"{QBR}: missing or invalid canonical NFLverse game IDs")
    if not parts[0].astype(int).eq(frame["season"]).all():
        raise ValueError(f"{QBR}: canonical game ID/season mismatch")
    frame["week_num"] = parts[1].astype(int)
    validate_weeks(frame, QBR, "week_num")
    return frame


def load_qbr_weekly(years: list[int]) -> pd.DataFrame:
    frame = require_columns(fetch_parquet(QBR), QBR_COLUMNS, QBR)
    frame = frame.loc[frame["season"].isin(years)].copy()
    validate_seasons(frame, years, QBR)
    return normalize_qbr_weeks(frame)


def load_player_ids() -> pd.DataFrame:
    frame = require_columns(fetch_parquet(PLAYERS), PLAYER_ID_COLUMNS, PLAYERS)
    if frame.empty or frame[PLAYER_ID_COLUMNS].dropna().empty:
        raise ValueError(f"{PLAYERS}: missing usable PFR/ESPN crosswalk")
    return frame.loc[:, PLAYER_ID_COLUMNS].copy()
