import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR
)


def load_games() -> pd.DataFrame:

    path = RAW_DATA_DIR / "games_raw.parquet"

    return pd.read_parquet(path)


def create_home_rows(df: pd.DataFrame) -> pd.DataFrame:

    home = pd.DataFrame()

    home["game_id"] = df["game_id"]
    home["season"] = df["season"]
    home["week"] = df["week"]
    home["gameday"] = df["gameday"]

    home["team"] = df["home_team"]
    home["opponent"] = df["away_team"]

    home["is_home"] = 1

    home["points_for"] = df["home_score"]
    home["points_against"] = df["away_score"]

    return home


def create_away_rows(df: pd.DataFrame) -> pd.DataFrame:

    away = pd.DataFrame()

    away["game_id"] = df["game_id"]
    away["season"] = df["season"]
    away["week"] = df["week"]
    away["gameday"] = df["gameday"]

    away["team"] = df["away_team"]
    away["opponent"] = df["home_team"]

    away["is_home"] = 0

    away["points_for"] = df["away_score"]
    away["points_against"] = df["home_score"]

    return away


def add_game_results(df: pd.DataFrame) -> pd.DataFrame:

    completed = df["points_for"].notna() & df["points_against"].notna()
    df["win"] = (df["points_for"] > df["points_against"]).astype(float).where(completed)

    df["point_diff"] = (
        df["points_for"]
        - df["points_against"]
    )

    return df


def build_team_games() -> pd.DataFrame:

    games = load_games()

    home = create_home_rows(games)

    away = create_away_rows(games)

    team_games = pd.concat(
        [home, away],
        ignore_index=True
    )

    team_games = add_game_results(team_games)

    team_games["gameday"] = pd.to_datetime(
        team_games["gameday"]
    )

    team_games = team_games.sort_values(
        ["team", "gameday"]
    )

    return team_games


def save_team_games(df: pd.DataFrame):

    output = (
        PROCESSED_DATA_DIR /
        "team_games.parquet"
    )

    df.to_parquet(
        output,
        index=False
    )

    print(f"Saved: {output}")


def run():

    team_games = build_team_games()

    print(team_games.head())

    print(team_games.shape)

    save_team_games(team_games)