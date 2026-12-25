"""Shared NFL schedule loader using the official NFLverse CSV.

The legacy nfl_data_py.import_schedules endpoint uses an obsolete HTTP host.
This loader keeps the same row and column shape and season-filter semantics
while retrieving the upstream schedule directly over HTTPS.
"""

import ssl
from urllib.request import Request, urlopen

import certifi
import pandas as pd


SCHEDULE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
_REQUIRED_COLUMNS = {
    "game_id", "season", "game_type", "week", "gameday", "weekday", "gametime",
    "home_team", "away_team", "home_score", "away_score", "spread_line",
    "home_moneyline", "away_moneyline",
}


def load_schedules(years: list[int] | range) -> pd.DataFrame:
    """Return the requested seasons without modifying the input schema or scores."""
    if not isinstance(years, (list, range)):
        raise ValueError("Input must be list or range.")
    if not years:
        raise ValueError("Provide at least one season.")
    if min(years) < 1999:
        raise ValueError("Data not available before 1999.")

    request = Request(SCHEDULE_URL, headers={"User-Agent": "nfl-outcome-forecasting"})
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    with urlopen(request, timeout=30, context=context) as response:
        schedules = pd.read_csv(response, low_memory=False)

    missing = _REQUIRED_COLUMNS - set(schedules.columns)
    if missing:
        raise ValueError(f"Schedule source missing required columns: {sorted(missing)}")

    result = schedules.loc[schedules["season"].isin(years)].copy()
    missing_years = set(years) - set(result["season"].unique())
    if missing_years:
        raise ValueError(f"Schedule source missing requested seasons: {sorted(missing_years)}")
    return result
