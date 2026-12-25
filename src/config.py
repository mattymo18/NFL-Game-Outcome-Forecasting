"""
Project-wide configuration.

Keeping paths centralized prevents hard-coded
file locations throughout the codebase.
"""

from datetime import date
from pathlib import Path

# Root directory of project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
PREDICTIONS_DIR = PROJECT_ROOT / "predictions"

# Create folders if they don't exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

# Filenames used across the pipeline
FEATURES_FILENAME = "team_games_features.parquet"
WIN_MODEL_FILENAME = "win_model.pkl"
SPREAD_MODEL_FILENAME = "spread_model.pkl"
METRICS_FILENAME = "training_metrics.json"
QBR_WEEKLY_FILENAME = "qbr_weekly.parquet"
WEEKLY_PLAYER_STATS_FILENAME = "weekly_player_stats.parquet"
PFR_PASS_FILENAME = "weekly_pfr_pass.parquet"
SNAP_COUNTS_FILENAME = "snap_counts.parquet"
INJURIES_FILENAME = "injuries_raw.parquet"
PLAYER_IDS_FILENAME = "player_ids_crosswalk.parquet"

# Historical seasons to download
START_SEASON = 2010
# January–August are the end/offseason of the previous NFL season.
# Do not request incomplete future-year player-stat releases by default.
today = date.today()
END_SEASON = today.year if today.month >= 9 else today.year - 1
