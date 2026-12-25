"""
Feature engineering for NFL modeling.

This module loads the team-game table, computes lagged team statistics,
ELO ratings, opponent-adjusted metrics, and saves a model-ready dataset.
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    FEATURES_FILENAME,
    QBR_WEEKLY_FILENAME,
    WEEKLY_PLAYER_STATS_FILENAME,
    PFR_PASS_FILENAME,
    SNAP_COUNTS_FILENAME,
    INJURIES_FILENAME,
    PLAYER_IDS_FILENAME,
)

# Injury report severity used for the QB availability features.
# 0 = no report / probable, 1 = Questionable, 2 = Doubtful, 3 = Out.
QB_INJURY_SEVERITY_MAP = {"Out": 3, "Doubtful": 2, "Questionable": 1}

# Fallback severity derived from the practice participation report. Used only
# when the official game-status designation (report_status) hasn't been filed
# yet - this is common early in the week (the Out/Doubtful/Questionable
# designation is typically finalized by Friday), but a player who didn't
# practice at all is still meaningful signal before that designation lands.
PRACTICE_STATUS_SEVERITY_MAP = {
    "Out (Definitely Will Not Play)": 3,
    "Did Not Participate In Practice": 1,
}


def qb_injury_severity_from_report(injuries: pd.DataFrame) -> pd.Series:
    """Compute per-row QB injury severity, falling back to practice status
    when the official report_status hasn't been filed yet for that row."""
    report_severity = injuries["report_status"].map(QB_INJURY_SEVERITY_MAP)
    practice_severity = injuries["practice_status"].map(PRACTICE_STATUS_SEVERITY_MAP)
    return report_severity.fillna(practice_severity).fillna(0)


def load_team_games() -> pd.DataFrame:
    """Load the processed team-game table."""
    path = PROCESSED_DATA_DIR / "team_games.parquet"
    return pd.read_parquet(path)


def load_raw_games() -> pd.DataFrame:
    """Load the raw game-level schedule data."""
    path = RAW_DATA_DIR / "games_raw.parquet"
    return pd.read_parquet(path)


def load_qbr_weekly() -> pd.DataFrame:
    """Load weekly QBR data for upcoming games and past performance."""
    path = RAW_DATA_DIR / QBR_WEEKLY_FILENAME
    return pd.read_parquet(path)


def load_weekly_player_stats() -> pd.DataFrame:
    """Load weekly player stats used for special teams and kicker proxies."""
    path = RAW_DATA_DIR / WEEKLY_PLAYER_STATS_FILENAME
    return pd.read_parquet(path)


def load_pfr_pass() -> pd.DataFrame:
    """Load weekly PFR pass data used for defensive pressure features."""
    path = RAW_DATA_DIR / PFR_PASS_FILENAME
    return pd.read_parquet(path)


def load_snap_counts() -> pd.DataFrame:
    """Load weekly snap count data used for special teams features."""
    path = RAW_DATA_DIR / SNAP_COUNTS_FILENAME
    return pd.read_parquet(path)


def load_injuries() -> pd.DataFrame:
    """Load weekly injury report data used for QB availability features."""
    path = RAW_DATA_DIR / INJURIES_FILENAME
    return pd.read_parquet(path)


def load_player_ids() -> pd.DataFrame:
    """Load the cross-source player ID crosswalk (PFR/ESPN/GSIS ids)."""
    path = RAW_DATA_DIR / PLAYER_IDS_FILENAME
    return pd.read_parquet(path)


def compute_elo_ratings(
    games: pd.DataFrame,
    start_rating: float = 1500.0,
    home_field_advantage: float = 55.0,
    k_factor: int = 24,
) -> pd.DataFrame:
    """Compute pre-game ELO ratings for each team on each game."""
    games = games.copy()
    games["gameday"] = pd.to_datetime(games["gameday"])
    games = games.sort_values(["gameday", "season", "week"]).reset_index(drop=True)

    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    ratings = {team: start_rating for team in teams}

    elo_rows = []

    for _, game in games.iterrows():
        home = game["home_team"]
        away = game["away_team"]
        home_rating = ratings[home]
        away_rating = ratings[away]

        expected_home = 1.0 / (
            1.0 + 10 ** (((away_rating - home_rating - home_field_advantage) / 400.0))
        )

        # If scores are missing (game hasn't happened yet), do not update ratings.
        if pd.isna(game.get("home_score")) or pd.isna(game.get("away_score")):
            # record pre ratings and keep post the same
            elo_rows.append(
                {
                    "game_id": game["game_id"],
                    "season": game["season"],
                    "week": game["week"],
                    "home_team": home,
                    "away_team": away,
                    "home_elo_pre": home_rating,
                    "away_elo_pre": away_rating,
                    "home_elo_post": home_rating,
                    "away_elo_post": away_rating,
                    "home_win": pd.NA,
                }
            )
            continue

        if game["home_score"] > game["away_score"]:
            actual_home = 1.0
        elif game["home_score"] < game["away_score"]:
            actual_home = 0.0
        else:
            actual_home = 0.5

        rating_change = k_factor * (actual_home - expected_home)

        elo_rows.append(
            {
                "game_id": game["game_id"],
                "season": game["season"],
                "week": game["week"],
                "home_team": home,
                "away_team": away,
                "home_elo_pre": home_rating,
                "away_elo_pre": away_rating,
                "home_elo_post": home_rating + rating_change,
                "away_elo_post": away_rating - rating_change,
                "home_win": int(actual_home == 1.0),
            }
        )

        ratings[home] += rating_change
        ratings[away] -= rating_change

    return pd.DataFrame(elo_rows)


def merge_elo_features(team_games: pd.DataFrame, elo_games: pd.DataFrame) -> pd.DataFrame:
    """Attach pre-game ELO ratings to each team-game row."""
    home_elo = elo_games[
        ["game_id", "home_team", "home_elo_pre", "away_elo_pre"]
    ].rename(
        columns={
            "home_team": "team",
            "home_elo_pre": "elo_pre",
            "away_elo_pre": "opp_elo_pre",
        }
    )

    away_elo = elo_games[
        ["game_id", "away_team", "away_elo_pre", "home_elo_pre"]
    ].rename(
        columns={
            "away_team": "team",
            "away_elo_pre": "elo_pre",
            "home_elo_pre": "opp_elo_pre",
        }
    )

    elo_team = pd.concat([home_elo, away_elo], ignore_index=True)

    merged = team_games.merge(
        elo_team,
        on=["game_id", "team"],
        how="left",
    )

    merged["elo_diff"] = merged["elo_pre"] - merged["opp_elo_pre"]
    return merged


def add_rest_features(team_games: pd.DataFrame) -> pd.DataFrame:
    """Create a rest-days feature from the previous game date."""
    df = team_games.sort_values(["team", "gameday"]).copy()
    df["days_since_last"] = df.groupby("team")["gameday"].diff().dt.days
    df["rest_days"] = df["days_since_last"].fillna(7).astype(int)
    return df


def add_qb_features(team_games: pd.DataFrame, qbr_weekly: pd.DataFrame) -> pd.DataFrame:
    """Add weekly QB performance metrics to each team-game row."""
    qbr = qbr_weekly.copy()
    qbr = qbr.rename(
        columns={
            "team_abb": "qbr_team",
            "qbr_total": "qb_qbr_total",
            "pts_added": "qb_pts_added",
            "epa_total": "qb_epa_total",
            "sack": "qb_sack",
            "exp_sack": "qb_exp_sack",
        }
    )
    qbr = qbr[
        ["season", "week_num", "qbr_team", "qb_qbr_total", "qb_pts_added", "qb_epa_total", "qb_sack", "qb_exp_sack"]
    ].rename(columns={"qbr_team": "team", "week_num": "week"})
    qbr = qbr.groupby(["season", "week", "team"], as_index=False).first()

    merged = team_games.merge(
        qbr,
        on=["season", "week", "team"],
        how="left",
    )
    return merged


def add_pass_defense_features(team_games: pd.DataFrame, pfr_pass: pd.DataFrame) -> pd.DataFrame:
    """Add team-level defensive pressure metrics from PFR weekly pass data."""
    defense = pfr_pass.copy()
    defense = defense.rename(
        columns={
            "team": "def_team",
            "opponent": "team",
            "times_sacked": "def_sacks",
            "def_times_blitzed": "def_blitzes",
            "def_times_hurried": "def_hurries",
            "def_times_hitqb": "def_hits",
        }
    )
    defense = defense[
        ["season", "week", "team", "def_sacks", "def_blitzes", "def_hurries", "def_hits"]
    ]
    defense = (
        defense.groupby(["season", "week", "team"], as_index=False)
        .agg(
            def_sacks=("def_sacks", "sum"),
            def_blitzes=("def_blitzes", "sum"),
            def_hurries=("def_hurries", "sum"),
            def_hits=("def_hits", "sum"),
        )
        .fillna(0)
    )

    merged = team_games.merge(
        defense,
        on=["season", "week", "team"],
        how="left",
    )
    return merged


def add_special_teams_features(
    team_games: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    snap_counts: pd.DataFrame,
) -> pd.DataFrame:
    """Add special teams and kicker proxy metrics to each team-game row."""
    stats = weekly_stats.copy()
    stats = stats.rename(columns={"recent_team": "team"})

    team_st = (
        stats.groupby(["season", "week", "team"], as_index=False)
        .agg(
            st_tds=("special_teams_tds", "sum"),
            kicker_count=("position", lambda x: (x == "K").sum()),
            punter_count=("position", lambda x: (x == "P").sum()),
        )
    )

    snap = snap_counts.copy()
    snap = snap.rename(columns={"team": "team"})
    snap = snap.groupby(["game_id", "team"], as_index=False).agg(
        st_snap_pct=("st_pct", "sum"),
        st_snap_count=("st_snaps", "sum"),
    )

    merged = team_games.merge(
        team_st,
        on=["season", "week", "team"],
        how="left",
    )
    merged = merged.merge(
        snap,
        on=["game_id", "team"],
        how="left",
    )

    merged["st_tds"] = merged["st_tds"].fillna(0.0)
    merged["kicker_count"] = merged["kicker_count"].fillna(0).astype(int)
    merged["punter_count"] = merged["punter_count"].fillna(0).astype(int)
    merged["st_snap_pct"] = merged["st_snap_pct"].fillna(0.0)
    merged["st_snap_count"] = merged["st_snap_count"].fillna(0.0)
    return merged


def qb_injury_severity_by_team_week(injuries: pd.DataFrame) -> pd.DataFrame:
    """Summarize each team's QB injury-report severity for a given week.

    severity: 0 = no report / probable, 1 = Questionable, 2 = Doubtful, 3 = Out.
    This reflects the CURRENT week's report, which is legitimately known
    before kickoff (no leakage).
    """
    inj = injuries[injuries["position"] == "QB"].copy()
    inj["severity"] = qb_injury_severity_from_report(inj)
    return (
        inj.groupby(["season", "week", "team"], as_index=False)
        .agg(
            qb_injury_severity=("severity", "max"),
            qb_out_count=("report_status", lambda s: int((s == "Out").sum())),
        )
    )


def qb_starter_by_team_week(snap_counts: pd.DataFrame) -> pd.DataFrame:
    """Identify each team's leading-snap-share QB for each week they played."""
    qb_snaps = snap_counts[snap_counts["position"] == "QB"].copy()
    qb_snaps = qb_snaps.sort_values(["season", "week", "team", "offense_pct"])
    starter = (
        qb_snaps.groupby(["season", "week", "team"], as_index=False)
        .tail(1)[["season", "week", "team", "pfr_player_id", "offense_pct"]]
        .rename(columns={"pfr_player_id": "starter_pfr_id", "offense_pct": "starter_snap_pct"})
    )
    return starter


def qb_replacement_baseline(
    qbr_weekly: pd.DataFrame, player_ids: pd.DataFrame
) -> tuple[pd.DataFrame, float, float]:
    """Build a career-QBR lookup (by PFR id) plus replacement-level baselines.

    Returns (lookup_df with columns [pfr_id, career_qbr_avg], replacement_level,
    below_replacement_default). `replacement_level` is the 25th percentile of
    qualified-starter QBR (a "backup/fringe-starter" level of play).
    `below_replacement_default` is the score assigned to QBs with no QBR
    history on file (e.g. emergency/rarely-used backups) or when the presumed
    starter is ruled Out and the actual replacement is unknown.
    """
    if "qualified" in qbr_weekly.columns and qbr_weekly["qualified"].notna().any():
        qualified_qbr = qbr_weekly.loc[qbr_weekly["qualified"] == True, "qbr_total"]
    else:
        qualified_qbr = qbr_weekly["qbr_total"]
    qualified_qbr = qualified_qbr.dropna()

    replacement_level = float(qualified_qbr.quantile(0.25))
    below_replacement_default = float(qualified_qbr.quantile(0.05)) - replacement_level

    player_qbr = (
        qbr_weekly.groupby("player_id", as_index=False)["qbr_total"]
        .mean()
        .rename(columns={"player_id": "espn_id", "qbr_total": "career_qbr_avg"})
    )
    player_qbr["espn_id"] = player_qbr["espn_id"].astype("Int64")

    ids = player_ids[["pfr_id", "espn_id"]].dropna().copy()
    ids["espn_id"] = ids["espn_id"].astype("Int64")

    lookup = ids.merge(player_qbr, on="espn_id", how="inner")[["pfr_id", "career_qbr_avg"]]
    lookup = lookup.drop_duplicates("pfr_id")

    return lookup, replacement_level, below_replacement_default


def add_qb_availability_features(
    team_games: pd.DataFrame,
    injuries: pd.DataFrame,
    snap_counts: pd.DataFrame,
    qbr_weekly: pd.DataFrame,
    player_ids: pd.DataFrame,
) -> pd.DataFrame:
    """Add QB injury-severity and QB-value-over-replacement features.

    - qb_injury_severity / qb_out_count: this week's own injury report (no lag,
      this information is available pre-game).
    - qb_starter_stability: the snap share of the team's presumed starter
      entering this game, based on the PRIOR game's leading-snap QB (lagged to
      avoid leakage for not-yet-played games).
    - qb_replacement_score: the presumed starter's career QBR vs a
      replacement-level baseline. Falls back to a below-replacement default
      when the player has no QBR history, or when this week's injury report
      lists them (or another QB on the roster) as Out, since the true
      replacement is unknown.
    """
    df = team_games.copy()

    severity = qb_injury_severity_by_team_week(injuries)
    df = df.merge(severity, on=["season", "week", "team"], how="left")
    df["qb_injury_severity"] = df["qb_injury_severity"].fillna(0.0)
    df["qb_out_count"] = df["qb_out_count"].fillna(0.0)

    starter = qb_starter_by_team_week(snap_counts)
    df = df.merge(starter, on=["season", "week", "team"], how="left")

    df = df.sort_values(["team", "gameday"])
    df["qb_prior_starter_id"] = df.groupby("team")["starter_pfr_id"].shift(1)
    df["qb_starter_stability"] = df.groupby("team")["starter_snap_pct"].shift(1)
    df["qb_starter_stability"] = df["qb_starter_stability"].fillna(0.0)
    df = df.drop(columns=["starter_pfr_id", "starter_snap_pct"])

    # QBR history is point-in-time by canonical season/week; the current
    # week and all later games must not affect any pregame feature.
    df["qb_replacement_score"] = float("nan")
    for (season, week), rows in df.groupby(["season", "week"], sort=False):
        history = qbr_weekly.loc[
            (qbr_weekly["season"] < season)
            | ((qbr_weekly["season"] == season) & (qbr_weekly["week_num"] < week))
        ]
        if history.empty:
            continue
        lookup, replacement_level, below_replacement_default = qb_replacement_baseline(
            history, player_ids
        )
        score = rows["qb_prior_starter_id"].map(
            lookup.set_index("pfr_id")["career_qbr_avg"]
        ) - replacement_level
        score = score.fillna(below_replacement_default)
        forced_change = rows["qb_injury_severity"] >= 3
        score.loc[forced_change] = score.loc[forced_change].clip(upper=below_replacement_default)
        df.loc[rows.index, "qb_replacement_score"] = score

    df = df.drop(columns=["qb_prior_starter_id"])
    return df


def add_team_rolling_features(team_games: pd.DataFrame) -> pd.DataFrame:
    """Add lagged rolling statistics for each team before each game."""
    df = team_games.sort_values(["team", "gameday"]).copy()
    windows = [3, 5, 10]

    numeric_columns = [
        "points_for",
        "points_against",
        "point_diff",
        "win",
        "qb_qbr_total",
        "qb_pts_added",
        "qb_epa_total",
        "def_sacks",
        "def_blitzes",
        "def_hurries",
        "def_hits",
        "st_tds",
        "st_snap_pct",
        "kicker_count",
        "punter_count",
    ]

    for window in windows:
        for column in numeric_columns:
            if column not in df.columns:
                continue
            target = f"win_pct_{window}" if column == "win" else f"{column}_avg_{window}"
            df[target] = (
                df.groupby("team")[column]
                .rolling(window, min_periods=1)
                .mean()
                .groupby(level=0)
                .shift(1)
                .reset_index(level=0, drop=True)
            )

    return df


def add_opponent_features(team_games: pd.DataFrame) -> pd.DataFrame:
    """Join opponent pre-game metrics for each team-game row."""
    available = [
        "game_id",
        "team",
        "elo_pre",
        "win_pct_3",
        "point_diff_avg_3",
        "qb_qbr_total_avg_3",
        "def_sacks_avg_3",
        "st_tds_avg_3",
        "st_snap_pct_avg_3",
        "qb_injury_severity",
        "qb_out_count",
        "qb_replacement_score",
        "qb_starter_stability",
    ]
    opponent_columns = [c for c in available if c in team_games.columns]
    opponent_metrics = team_games[opponent_columns].rename(
        columns={
            "team": "opponent",
            "elo_pre": "opp_elo_pre",
            "win_pct_3": "opp_win_pct_3",
            "point_diff_avg_3": "opp_point_diff_avg_3",
            "qb_qbr_total_avg_3": "opp_qb_qbr_avg_3",
            "def_sacks_avg_3": "opp_def_sacks_avg_3",
            "st_tds_avg_3": "opp_st_tds_avg_3",
            "st_snap_pct_avg_3": "opp_st_snap_pct_avg_3",
            "qb_injury_severity": "opp_qb_injury_severity",
            "qb_out_count": "opp_qb_out_count",
            "qb_replacement_score": "opp_qb_replacement_score",
            "qb_starter_stability": "opp_qb_starter_stability",
        }
    )

    merged = team_games.merge(
        opponent_metrics,
        on=["game_id", "opponent"],
        how="left",
    )
    # Handle duplicated column names created by merge (e.g., opp_elo_pre_x, opp_elo_pre_y)
    # Coalesce duplicates into a single column and drop the originals.
    for base in [
        "opp_elo_pre",
        "opp_win_pct_3",
        "opp_point_diff_avg_3",
        "opp_qb_qbr_avg_3",
        "opp_def_sacks_avg_3",
        "opp_st_tds_avg_3",
        "opp_st_snap_pct_avg_3",
        "opp_qb_injury_severity",
        "opp_qb_out_count",
        "opp_qb_replacement_score",
        "opp_qb_starter_stability",
    ]:
        x = f"{base}_x"
        y = f"{base}_y"
        if base not in merged.columns and x in merged.columns and y in merged.columns:
            merged[base] = merged[x].fillna(merged[y])
            merged = merged.drop(columns=[x, y])

    return merged


def impute_prev_season_baselines(team_games: pd.DataFrame) -> pd.DataFrame:
    """Impute early-season missing numeric features using season baselines.

    For each numeric feature column, if a team's value is missing for the current
    season, fill it with that team's average from the previous season. If the
    previous season is missing, fall back to the league average from the same
    previous-season frame.
    """
    df = team_games.copy()

    exclude_columns = {
        "season",
        "week",
        "game_id",
        "team",
        "opponent",
        "gameday",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "points_for",
        "points_against",
        "point_diff",
        "win",
        "is_home",
        "season_type",
        "opponent_team",
        "position",
        "position_group",
        "player_id",
        "player_name",
        "player_display_name",
    }

    numeric_cols = [
        c
        for c in df.select_dtypes(include=["number"]).columns
        if c not in exclude_columns
    ]

    seasons = sorted(df["season"].unique())

    for s in seasons:
        prev = s - 1

        if prev in seasons:
            prev_df = df[df["season"] == prev]
        else:
            prev_df = df[df["season"] < s]

        # No earlier season: leave the cold-start values missing rather than
        # using future observations. Training excludes incomplete warm-up rows.
        if prev_df.empty:
            continue

        cols_present = [c for c in numeric_cols if c in prev_df.columns]
        if not cols_present:
            continue

        team_means = prev_df.groupby("team")[cols_present].mean()
        league_means = prev_df[cols_present].mean()

        mask = df["season"] == s
        df_sub = df.loc[mask]

        for col in cols_present:
            mapping = team_means[col].to_dict()
            fill_vals = df_sub["team"].map(mapping).fillna(league_means[col])
            na_idx = df_sub[df_sub[col].isna()].index
            df.loc[na_idx, col] = fill_vals.loc[na_idx]

    return df


def build_features() -> pd.DataFrame:
    """Build the full feature dataset for modeling."""
    team_games = load_team_games()
    raw_games = load_raw_games()

    team_games["gameday"] = pd.to_datetime(team_games["gameday"])
    raw_games["gameday"] = pd.to_datetime(raw_games["gameday"])

    elo_games = compute_elo_ratings(raw_games)
    team_games = merge_elo_features(team_games, elo_games)
    team_games = add_rest_features(team_games)

    qbr_weekly = load_qbr_weekly()
    weekly_stats = load_weekly_player_stats()
    pfr_pass = load_pfr_pass()
    snap_counts = load_snap_counts()
    injuries = load_injuries()
    player_ids = load_player_ids()

    team_games = add_qb_features(team_games, qbr_weekly)
    team_games = add_pass_defense_features(team_games, pfr_pass)
    team_games = add_special_teams_features(team_games, weekly_stats, snap_counts)
    team_games = add_qb_availability_features(
        team_games, injuries, snap_counts, qbr_weekly, player_ids
    )

    team_games = add_team_rolling_features(team_games)
    team_games = add_opponent_features(team_games)

    # Impute early-season missing numeric feature values using previous-season averages
    team_games = impute_prev_season_baselines(team_games)

    return team_games


def save_features(features: pd.DataFrame) -> None:
    """Save the engineered feature dataset to disk."""
    output_path = PROCESSED_DATA_DIR / FEATURES_FILENAME
    features.to_parquet(output_path, index=False)
    print(f"Saved features → {output_path}")


def run() -> None:
    features = build_features()
    print("Sample engineered features:")
    print(features.head(3))
    print(features.shape)
    save_features(features)
