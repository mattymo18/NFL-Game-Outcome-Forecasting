from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
from src.config import PROCESSED_DATA_DIR

df = pd.read_parquet(
    PROCESSED_DATA_DIR / "team_games.parquet"
)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.head(10))

print("\nRows per game_id:")
print(
    df.groupby("game_id")
      .size()
      .value_counts()
)

print("\nUnique teams:")
print(sorted(df["team"].unique()))

game_counts = (
    df.groupby("game_id")
      .size()
)

print(
    f"Min rows per game: {game_counts.min()}"
)

print(
    f"Max rows per game: {game_counts.max()}"
)

sample_game = df["game_id"].iloc[0]

print(
    df[df["game_id"] == sample_game]
)

print(
    df["is_home"].value_counts()
)

print(
    df["win"].value_counts()
)

team = "BAL"

print(
    df[df["team"] == team]
      [["season", "week", "gameday"]]
      .head(20)
)