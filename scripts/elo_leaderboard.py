"""
Current ELO leaderboard for all NFL teams, as of the latest played game.

Re-runs the same ELO engine used in feature engineering (src/build_features.
compute_elo_ratings) across full history so ratings carry over between
seasons, then reports each team's post-game ELO after their most recent
completed game. Restrict to teams active in the given season.

Usage:
    .venv/bin/python3 scripts/elo_leaderboard.py --season 2026
"""

from pathlib import Path
import argparse
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR
from src.build_features import compute_elo_ratings

RESULTS_DIR = PROJECT_ROOT / "results"


def build_leaderboard(season: int) -> pd.DataFrame:
    games = pd.read_parquet(RAW_DATA_DIR / "games_raw.parquet")
    elo_games = compute_elo_ratings(games)

    played = elo_games[elo_games["home_win"].notna()].copy()
    played["gameday"] = pd.to_datetime(
        games.set_index("game_id").loc[played["game_id"], "gameday"].values
    )

    home_rows = played[["game_id", "season", "week", "gameday", "home_team", "home_elo_post"]].rename(
        columns={"home_team": "team", "home_elo_post": "elo_post"}
    )
    away_rows = played[["game_id", "season", "week", "gameday", "away_team", "away_elo_post"]].rename(
        columns={"away_team": "team", "away_elo_post": "elo_post"}
    )
    team_elo = pd.concat([home_rows, away_rows], ignore_index=True)
    team_elo = team_elo.sort_values(["team", "gameday"])

    season_teams = set(games.loc[games["season"] == season, "home_team"]) | set(
        games.loc[games["season"] == season, "away_team"]
    )

    latest = team_elo[team_elo["team"].isin(season_teams)].groupby("team").tail(1)
    latest = latest.sort_values("elo_post", ascending=False).reset_index(drop=True)
    latest.insert(0, "rank", range(1, len(latest) + 1))
    latest["elo_post"] = latest["elo_post"].round(1)
    latest = latest.rename(columns={"week": "last_week_played"})
    return latest[["rank", "team", "elo_post", "season", "last_week_played", "gameday"]]


def print_table(df: pd.DataFrame, season: int) -> None:
    print(f"\nELO LEADERBOARD — through {season} season (most recent games)")
    print("=" * 60)
    header = f"{'#':>3}  {'TEAM':<5} {'ELO':>8}   Last Played"
    print(header)
    print("-" * 60)
    for _, row in df.iterrows():
        gday = pd.to_datetime(row["gameday"]).strftime("%Y-%m-%d")
        print(f"{row['rank']:>3}  {row['team']:<5} {row['elo_post']:>8.1f}   wk{int(row['last_week_played'])} ({gday})")
    print("=" * 60)


def run(season: int):
    df = build_leaderboard(season)
    print_table(df, season)

    out_path = RESULTS_DIR / f"elo_leaderboard_{season}.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print current ELO leaderboard for a season.")
    parser.add_argument("--season", type=int, required=True)
    args = parser.parse_args()
    run(args.season)
