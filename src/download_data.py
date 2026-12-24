"""
Reliable NFL data ingestion using nfl_data_py.

This is the standard professional-grade dataset source
used in sports analytics research.
"""

import os
import urllib.error
from pathlib import Path

import certifi
import nfl_data_py as nfl
import pandas as pd

from src.config import (
    START_SEASON,
    END_SEASON,
    RAW_DATA_DIR,
    QBR_WEEKLY_FILENAME,
    WEEKLY_PLAYER_STATS_FILENAME,
    PFR_PASS_FILENAME,
    SNAP_COUNTS_FILENAME,
    INJURIES_FILENAME,
    PLAYER_IDS_FILENAME,
)


def download_games() -> pd.DataFrame:
    """
    Pull weekly NFL game data.

    Returns
    -------
    pd.DataFrame
        Clean game-level dataset.
    """

    print("Downloading NFL data via nfl_data_py...")

    _ensure_certifi()
    df = _download_nfl_data(
        nfl.import_schedules,
        years=list(range(START_SEASON, END_SEASON + 1)),
    )

    return df


def _ensure_certifi() -> None:
    """Ensure SSL certificate trust for remote nfl_data_py downloads."""
    os.environ["SSL_CERT_FILE"] = certifi.where()


def _download_nfl_data(download_func, years, *args, **kwargs):
    """Call nfl_data_py download functions and skip unavailable future seasons."""
    while years:
        try:
            return download_func(*args, years=years, **kwargs)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and len(years) > 1:
                missing_season = years[-1]
                print(
                    f"Warning: data unavailable for season {missing_season}; skipping and retrying."
                )
                years = years[:-1]
                continue
            raise


def validate_games(df: pd.DataFrame) -> None:
    """
    Basic schema validation.
    """

    required = [
        "game_id",
        "season",
        "week",
        "home_team",
        "away_team",
        "home_score",
        "away_score"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    print("Validation passed.")


def save_raw_games(df: pd.DataFrame) -> None:
    """
    Save raw snapshot locally.
    """

    path = RAW_DATA_DIR / "games_raw.parquet"

    df.to_parquet(path, index=False)

    print(f"Saved raw data → {path}")


def download_qbr_weekly() -> pd.DataFrame:
    """Download weekly NFL QBR data for each season."""
    _ensure_certifi()
    df = _download_nfl_data(
        nfl.import_qbr,
        years=list(range(START_SEASON, END_SEASON + 1)),
        level="nfl",
        frequency="weekly",
    )
    return df


def save_qbr_weekly(df: pd.DataFrame) -> None:
    path = RAW_DATA_DIR / QBR_WEEKLY_FILENAME
    df.to_parquet(path, index=False)
    print(f"Saved QBR weekly data → {path}")


def download_weekly_player_stats() -> pd.DataFrame:
    """Download weekly player stats with a narrow column set for speed."""
    _ensure_certifi()
    cols = [
        "player_id",
        "player_name",
        "player_display_name",
        "position",
        "position_group",
        "recent_team",
        "season",
        "week",
        "season_type",
        "opponent_team",
        "special_teams_tds",
        "fantasy_points",
        "fantasy_points_ppr",
    ]
    df = _download_nfl_data(
        nfl.import_weekly_data,
        years=list(range(START_SEASON, END_SEASON + 1)),
        columns=cols,
    )
    return df


def save_weekly_player_stats(df: pd.DataFrame) -> None:
    path = RAW_DATA_DIR / WEEKLY_PLAYER_STATS_FILENAME
    df.to_parquet(path, index=False)
    print(f"Saved weekly player stats → {path}")


def download_pfr_pass() -> pd.DataFrame:
    """Download weekly PFR passing stats used for defense pressure metrics."""
    _ensure_certifi()
    pfr_start = max(START_SEASON, 2018)
    df = _download_nfl_data(
        nfl.import_weekly_pfr,
        list(range(pfr_start, END_SEASON + 1)),
        "pass",
    )
    return df


def save_pfr_pass(df: pd.DataFrame) -> None:
    path = RAW_DATA_DIR / PFR_PASS_FILENAME
    df.to_parquet(path, index=False)
    print(f"Saved PFR pass data → {path}")


def download_snap_counts() -> pd.DataFrame:
    """Download weekly snap-count data for special teams features."""
    _ensure_certifi()
    snap_start = max(START_SEASON, 2012)
    df = _download_nfl_data(
        nfl.import_snap_counts,
        list(range(snap_start, END_SEASON + 1)),
    )
    return df


def save_snap_counts(df: pd.DataFrame) -> None:
    path = RAW_DATA_DIR / SNAP_COUNTS_FILENAME
    df.to_parquet(path, index=False)
    print(f"Saved snap counts → {path}")


def download_injuries() -> pd.DataFrame:
    """Download weekly injury report data used for QB availability features."""
    _ensure_certifi()
    df = _download_nfl_data(
        nfl.import_injuries,
        list(range(START_SEASON, END_SEASON + 1)),
    )
    return df


def save_injuries(df: pd.DataFrame) -> None:
    path = RAW_DATA_DIR / INJURIES_FILENAME
    df.to_parquet(path, index=False)
    print(f"Saved injuries data → {path}")


def download_player_ids() -> pd.DataFrame:
    """Download the cross-source player ID crosswalk (PFR/ESPN/GSIS ids)."""
    _ensure_certifi()
    return nfl.import_ids()


def save_player_ids(df: pd.DataFrame) -> None:
    path = RAW_DATA_DIR / PLAYER_IDS_FILENAME
    df.to_parquet(path, index=False)
    print(f"Saved player ID crosswalk → {path}")


def run():
    df = download_games()

    validate_games(df)
    save_raw_games(df)

    qbr_df = download_qbr_weekly()
    save_qbr_weekly(qbr_df)

    weekly_stats_df = download_weekly_player_stats()
    save_weekly_player_stats(weekly_stats_df)

    pfr_pass_df = download_pfr_pass()
    save_pfr_pass(pfr_pass_df)

    snap_counts_df = download_snap_counts()
    save_snap_counts(snap_counts_df)

    injuries_df = download_injuries()
    save_injuries(injuries_df)

    player_ids_df = download_player_ids()
    save_player_ids(player_ids_df)

    print(f"Completed. Rows: {len(df):,}")