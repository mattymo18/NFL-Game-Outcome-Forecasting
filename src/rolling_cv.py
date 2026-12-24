"""Season-forward rolling time-series cross-validation utilities.

Standard k-fold CV shuffles rows randomly, which leaks future information into
training folds for time-ordered sports data. This module builds expanding-window
folds instead: fold k always trains on every completed season strictly before
the fold's validation season, and validates only on that one (fully completed)
season. This mirrors how the models will actually be used in production -
trained on the past, scored on a season that hasn't happened yet from the
model's point of view.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Fold:
    """One season-forward CV split."""

    season: int
    train: pd.DataFrame
    val: pd.DataFrame


def completed_seasons(df: pd.DataFrame, target_cols: list[str]) -> list[int]:
    """Return seasons (sorted ascending) where every row has non-null targets.

    A season with any null target value is treated as "in progress" (e.g. the
    current season before all games have been played) and is excluded from
    being used as a validation fold.
    """
    seasons = sorted(int(s) for s in df["season"].unique())
    completed = []
    for s in seasons:
        season_df = df[df["season"] == s]
        if season_df[target_cols].isna().any().any():
            continue
        completed.append(s)
    return completed


def generate_forward_folds(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str] | tuple[str, ...] = ("win", "point_diff"),
    min_train_seasons: int = 3,
    max_folds: int = 5,
) -> list[Fold]:
    """Build expanding-window, season-forward folds.

    Fold k trains on all completed seasons strictly before validation season
    S_k and validates on season S_k. Only fully completed seasons are eligible
    as validation folds; rows missing any feature or target value are dropped
    from both splits.

    Args:
        df: The full team-game feature dataset.
        feature_cols: Feature columns required to be non-null for a row to be used.
        target_cols: Target columns required to be non-null for a row to be used.
        min_train_seasons: Minimum number of completed seasons required before
            the first eligible validation season (keeps early folds from being
            trained on a tiny, unrepresentative sample).
        max_folds: Cap on the number of most-recent folds returned.

    Returns:
        A list of Fold objects ordered from oldest to most recent validation season.
    """
    target_cols = list(target_cols)
    required_cols = list(feature_cols) + target_cols
    clean = df.dropna(subset=required_cols)

    finished = completed_seasons(df, target_cols)
    if len(finished) <= min_train_seasons:
        raise ValueError(
            f"Not enough completed seasons ({len(finished)}) for rolling CV with "
            f"min_train_seasons={min_train_seasons}."
        )

    candidate_val_seasons = finished[min_train_seasons:]
    val_seasons = candidate_val_seasons[-max_folds:]

    folds: list[Fold] = []
    for val_season in val_seasons:
        train = clean[clean["season"] < val_season]
        val = clean[clean["season"] == val_season]
        if train.empty or val.empty:
            continue
        folds.append(Fold(season=int(val_season), train=train, val=val))

    if not folds:
        raise ValueError("No valid rolling folds could be constructed from the dataset.")

    return folds
