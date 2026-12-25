"""Dataset contract and fail-fast validation checks for the modeling feature table.

This module defines the expected shape and quality bar for
`data/processed/team_games_features.parquet` (the table every training and
benchmarking script consumes). Running `validate_dataset()` before training
catches silent data problems (missing columns, bad joins, leaked nulls, out of
range values) before they quietly corrupt model comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.train_model import FEATURE_COLUMNS

REQUIRED_IDENTIFIER_COLUMNS = [
    "season",
    "week",
    "game_id",
    "team",
    "opponent",
    "gameday",
    "is_home",
]
REQUIRED_TARGET_COLUMNS = ["win", "point_diff"]
REQUIRED_COLUMNS = REQUIRED_IDENTIFIER_COLUMNS + FEATURE_COLUMNS + REQUIRED_TARGET_COLUMNS

MIN_SEASON = 2000
MAX_WEEK = 22
PLAUSIBLE_ELO_RANGE = (1000.0, 2200.0)
PLAUSIBLE_REST_DAYS_RANGE = (2, 21)


@dataclass
class ValidationReport:
    """Result of running the data contract against a dataset.

    `errors` are hard failures that should stop training/benchmarking.
    `warnings` are notable but non-fatal conditions worth surfacing.
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def raise_if_invalid(self) -> None:
        if not self.is_valid:
            details = "\n".join(f" - {e}" for e in self.errors)
            raise ValueError(f"Dataset failed schema validation:\n{details}")


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Validate the team-game feature dataset against the project's data contract."""
    report = ValidationReport()

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.errors.append(f"Missing required columns: {missing_cols}")
        # Remaining checks assume required columns exist; stop here.
        return report

    if df.empty:
        report.errors.append("Dataset is empty.")
        return report

    if df["season"].min() < MIN_SEASON:
        report.errors.append(f"season values below {MIN_SEASON} found.")
    if df["week"].max() > MAX_WEEK or df["week"].min() < 1:
        report.errors.append(f"week values outside 1-{MAX_WEEK} found.")

    for col in ["season", "week", "gameday", "game_id", "team", "opponent"]:
        if df[col].isna().any():
            report.errors.append(f"Null values found in identifier column '{col}'.")

    invalid_is_home = ~df["is_home"].isin([0, 1])
    if invalid_is_home.any():
        report.errors.append("is_home contains values other than 0/1.")

    win_non_null = df["win"].dropna()
    if not win_non_null.isin([0, 1]).all():
        report.errors.append("win contains non-binary values for completed games.")

    incomplete_targets = df[REQUIRED_TARGET_COLUMNS].isna().sum(axis=1).eq(1)
    if incomplete_targets.any():
        report.errors.append("win and point_diff must both be present or both missing.")
    completed = df[REQUIRED_TARGET_COLUMNS].notna().all(axis=1)
    if (df.loc[completed, "win"] != (df.loc[completed, "point_diff"] > 0).astype(int)).any():
        report.errors.append("Completed-game win labels disagree with point_diff.")

    dup_mask = df.duplicated(subset=["game_id", "team"], keep=False)
    if dup_mask.any():
        report.errors.append(f"Duplicate (game_id, team) rows found: {int(dup_mask.sum())} rows.")

    game_counts = df.groupby("game_id").size()
    bad_games = game_counts[game_counts != 2]
    if not bad_games.empty:
        report.errors.append(
            f"{len(bad_games)} game_id(s) do not have exactly 2 team rows "
            f"(observed row counts: {sorted(bad_games.unique().tolist())})."
        )

    pair_summary = df.groupby("game_id").agg(
        home_rows=("is_home", "sum"), target_count=("win", "count"),
        diff_sum=("point_diff", "sum"), distinct_teams=("team", "nunique")
    )
    if (pair_summary["home_rows"] != 1).any() or (pair_summary["distinct_teams"] != 2).any():
        report.errors.append("Game rows must contain one home and one away team.")
    if (pair_summary["target_count"] == 1).any() or (
        pair_summary.loc[pair_summary["target_count"] == 2, "diff_sum"].abs() > 1e-8
    ).any():
        report.errors.append("Paired game targets disagree between opponents.")

    home = df.loc[df["is_home"] == 1].set_index("game_id")
    away = df.loc[df["is_home"] == 0].set_index("game_id")
    if home.index.is_unique and away.index.is_unique:
        pairs = home.join(away, lsuffix="_home", rsuffix="_away", how="inner")
        inconsistent = (
            pairs["team_home"].ne(pairs["opponent_away"])
            | pairs["team_away"].ne(pairs["opponent_home"])
            | pairs["season_home"].ne(pairs["season_away"])
            | pairs["week_home"].ne(pairs["week_away"])
            | pairs["gameday_home"].ne(pairs["gameday_away"])
        )
        if inconsistent.any():
            report.errors.append("Game rows have inconsistent opponent, season, week or date identifiers.")

    non_numeric = [c for c in FEATURE_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        report.errors.append(f"Non-numeric feature columns found: {non_numeric}")

    if "elo_pre" in df.columns:
        elo = df["elo_pre"].dropna()
        out_of_range = elo[(elo < PLAUSIBLE_ELO_RANGE[0]) | (elo > PLAUSIBLE_ELO_RANGE[1])]
        if not out_of_range.empty:
            report.warnings.append(
                f"{len(out_of_range)} elo_pre values fall outside plausible range {PLAUSIBLE_ELO_RANGE}."
            )

    if "rest_days" in df.columns:
        rest = df["rest_days"].dropna()
        out_of_range = rest[(rest < PLAUSIBLE_REST_DAYS_RANGE[0]) | (rest > PLAUSIBLE_REST_DAYS_RANGE[1])]
        if not out_of_range.empty:
            report.warnings.append(
                f"{len(out_of_range)} rest_days values fall outside plausible range {PLAUSIBLE_REST_DAYS_RANGE}."
            )

    for season, season_df in df.groupby("season"):
        target_notna = season_df[REQUIRED_TARGET_COLUMNS].notna().all(axis=1)
        if target_notna.any() and not target_notna.all():
            report.warnings.append(
                f"Season {int(season)} has a mix of completed and incomplete games "
                "(expected for the current in-progress season)."
            )

    return report
