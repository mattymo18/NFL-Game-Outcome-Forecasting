"""
Score the primary weekly moneyline (win/loss) predictions against actual
results.

Reads predictions/weekly_<season>_week_<N>.csv for every week we've generated
reports for, joins each game_id against data/raw/games_raw.parquet for the
final score, and reports how many predicted winners we got right vs wrong -
both per week and overall.

Usage:
    .venv/bin/python3 scripts/score_predictions.py --season 2026
"""

from pathlib import Path
import argparse
import re
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR

PREDICTIONS_DIR = PROJECT_ROOT / "predictions"


def find_weekly_files(season: int) -> list[Path]:
    pattern = re.compile(rf"^weekly_{season}_week_(\d+)\.csv$")
    files = []
    for p in PREDICTIONS_DIR.glob(f"weekly_{season}_week_*.csv"):
        m = pattern.match(p.name)
        if m:
            files.append((int(m.group(1)), p))
    files.sort(key=lambda t: t[0])
    return files


def score_week(path: Path, games: pd.DataFrame) -> pd.DataFrame:
    preds = pd.read_csv(path)
    merged = preds.merge(
        games[["game_id", "home_score", "away_score"]], on="game_id", how="left"
    )
    merged = merged[merged["home_score"].notna() & merged["away_score"].notna()].copy()

    merged["predicted_winner"] = merged.apply(
        lambda r: r["home_team"] if r["predicted_win_prob"] > 0.5 else r["away_team"],
        axis=1,
    )
    merged["actual_winner"] = merged.apply(
        lambda r: r["home_team"]
        if r["home_score"] > r["away_score"]
        else (r["away_team"] if r["away_score"] > r["home_score"] else "TIE"),
        axis=1,
    )
    merged["correct"] = merged["predicted_winner"] == merged["actual_winner"]
    return merged


def run(season: int):
    games = pd.read_parquet(RAW_DATA_DIR / "games_raw.parquet")
    weekly_files = find_weekly_files(season)

    if not weekly_files:
        print(f"No weekly prediction files found for season {season}.")
        return

    all_rows = []
    week_summaries = []

    for week, path in weekly_files:
        scored = score_week(path, games)
        if scored.empty:
            continue
        scored["week"] = week
        all_rows.append(scored)
        n_correct = int(scored["correct"].sum())
        n_total = len(scored)
        week_summaries.append((week, n_correct, n_total))

    if not all_rows:
        print("No completed games found yet among the weekly prediction files.")
        return

    combined = pd.concat(all_rows, ignore_index=True)

    print(f"\nMONEYLINE PREDICTION RECORD — {season} season")
    print("=" * 56)
    print(f"{'Week':>4}  {'Correct':>7}  {'Total':>6}  {'Win %':>7}")
    print("-" * 56)
    for week, n_correct, n_total in week_summaries:
        pct = 100 * n_correct / n_total if n_total else 0.0
        print(f"{week:>4}  {n_correct:>7}  {n_total:>6}  {pct:>6.1f}%")

    total_correct = int(combined["correct"].sum())
    total_games = len(combined)
    overall_pct = 100 * total_correct / total_games if total_games else 0.0

    print("-" * 56)
    print(f"{'ALL':>4}  {total_correct:>7}  {total_games:>6}  {overall_pct:>6.1f}%")
    print("=" * 56)

    wrong = combined[~combined["correct"]]
    if not wrong.empty:
        print("\nMissed picks:")
        for _, r in wrong.iterrows():
            print(
                f"  Wk{int(r['week']):>2}: picked {r['predicted_winner']:<3} "
                f"({r['predicted_win_prob']:.1%}) but {r['actual_winner']} won "
                f"({r['home_team']} {int(r['home_score'])}-{int(r['away_score'])} {r['away_team']})"
            )

    out_path = PROJECT_ROOT / "results" / f"prediction_record_{season}.csv"
    combined[
        [
            "week",
            "game_id",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "predicted_winner",
            "predicted_win_prob",
            "actual_winner",
            "correct",
        ]
    ].to_csv(out_path, index=False)
    print(f"\nSaved full game-by-game record to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score weekly moneyline predictions against actual results.")
    parser.add_argument("--season", type=int, required=True)
    args = parser.parse_args()
    run(args.season)
