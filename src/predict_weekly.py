"""
Weekly prediction utility for upcoming NFL games.

This module loads the latest model and the most recent team features,
then applies the trained pipeline to a target week of schedule data.
"""

from __future__ import annotations

import pickle

import pandas as pd
from src.player_sources import load_injuries
import warnings

from src.schedule_source import load_schedules
from src.config import (
    FEATURES_FILENAME,
    MODEL_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DATA_DIR,
    SPREAD_MODEL_FILENAME,
    WIN_MODEL_FILENAME,
)
from src.build_features import (
    impute_prev_season_baselines,
    load_player_ids,
    load_qbr_weekly,
    load_snap_counts,
    qb_injury_severity_from_report,
    qb_replacement_baseline,
    qb_starter_by_team_week,
)

FEATURE_COLUMNS = [
    "is_home",
    "elo_diff",
    "points_for_avg_3",
    "points_against_avg_3",
    "point_diff_avg_3",
    "win_pct_3",
    "points_for_avg_5",
    "points_against_avg_5",
    "point_diff_avg_5",
    "win_pct_5",
    "rest_days",
    "opp_elo_pre",
    "opp_win_pct_3",
    "opp_point_diff_avg_3",
    "qb_qbr_total_avg_3",
    "qb_pts_added_avg_3",
    "def_sacks_avg_3",
    "def_hurries_avg_3",
    "st_tds_avg_3",
    "st_snap_pct_avg_3",
    "opp_qb_qbr_avg_3",
    "opp_def_sacks_avg_3",
    "opp_st_tds_avg_3",
    "opp_st_snap_pct_avg_3",
    "qb_injury_severity",
    "qb_out_count",
    "qb_replacement_score",
    "qb_starter_stability",
    "opp_qb_injury_severity",
    "opp_qb_out_count",
    "opp_qb_replacement_score",
    "opp_qb_starter_stability",
]


def load_models() -> tuple[object, object]:
    """Load the saved win probability and spread models."""
    win_model_path = MODEL_DIR / WIN_MODEL_FILENAME
    spread_model_path = MODEL_DIR / SPREAD_MODEL_FILENAME

    with open(win_model_path, "rb") as handle:
        win_model = pickle.load(handle)
    with open(spread_model_path, "rb") as handle:
        spread_model = pickle.load(handle)
    return win_model, spread_model


def load_all_models() -> dict:
    """Discover and load all available model pairs from MODEL_DIR.

    Returns a dict mapping label -> {'win': model_obj, 'spread': model_obj, 'features': [cols], 'scaler': scaler_or_None}
    """
    models = {}
    # baseline
    try:
        with open(MODEL_DIR / WIN_MODEL_FILENAME, 'rb') as f:
            win_blob = pickle.load(f)
    except FileNotFoundError:
        win_blob = None
    try:
        with open(MODEL_DIR / SPREAD_MODEL_FILENAME, 'rb') as f:
            spread_blob = pickle.load(f)
    except FileNotFoundError:
        spread_blob = None

    def _unpack(blob):
        if isinstance(blob, dict) and 'model' in blob:
            return blob['model'], blob.get('features'), blob.get('scaler')
        return blob, None, None

    win_model_obj, win_features, win_scaler = _unpack(win_blob)
    spread_model_obj, spread_features, spread_scaler = _unpack(spread_blob)
    if win_model_obj is not None and spread_model_obj is not None:
        models['baseline'] = {
            'win': win_model_obj,
            'spread': spread_model_obj,
            'features': win_features or FEATURE_COLUMNS,
            'scaler': win_scaler,
        }

    # discover other models by suffix
    suffixes = ['lgbm', 'xgb', 'rf', 'et', 'penalized', 'nn']
    for s in suffixes:
        wpath = MODEL_DIR / f"{s}_win.pkl"
        spath = MODEL_DIR / f"{s}_spread.pkl"
        if wpath.exists() and spath.exists():
            with open(wpath, 'rb') as f:
                wb = pickle.load(f)
            with open(spath, 'rb') as f:
                sb = pickle.load(f)
            wmod, wfeat, wscaler = _unpack(wb)
            smod, sfeat, sscaler = _unpack(sb)
            features = wfeat or sfeat or FEATURE_COLUMNS
            scaler = wscaler or sscaler
            models[s] = {'win': wmod, 'spread': smod, 'features': features, 'scaler': scaler}

    return models


def load_features() -> pd.DataFrame:
    """Load the engineered feature dataset."""
    return pd.read_parquet(PROCESSED_DATA_DIR / FEATURES_FILENAME)


def load_schedule(season: int, week: int) -> pd.DataFrame:
    """Load schedule data for the requested season and week.

    Excludes games that have already been played (final score posted) - a
    week's games are spread across Thursday/Sunday/Monday, so predicting
    mid-week can otherwise include an already-completed early game.
    """
    schedule = load_schedules(years=[season])
    schedule["gameday"] = pd.to_datetime(schedule["gameday"])
    week_games = schedule[schedule["week"] == week].copy()
    return week_games[week_games["home_score"].isna()].copy()


def load_live_qb_injury_status(season: int, week: int) -> pd.DataFrame:
    """Fetch a fresh QB injury report for the target week being predicted.

    Unlike the other rolling features (which are carried forward from the
    team's most recent completed game), injury-report severity for the
    upcoming game is legitimately known before kickoff and should reflect
    the CURRENT week, not the last game played. Returns an empty frame
    (no override) if the report hasn't been filed yet for that week.
    """
    try:
        injuries = load_injuries([season])
    except (ValueError, RuntimeError) as exc:
        warnings.warn(f"Live injury data unavailable for season {season}; no override applied: {exc}", RuntimeWarning)
        return pd.DataFrame(columns=["qb_injury_severity", "qb_out_count"])

    inj = injuries[
        (injuries["week"] == week) & (injuries["position"] == "QB")
    ].copy()
    if inj.empty:
        return pd.DataFrame(columns=["qb_injury_severity", "qb_out_count"])

    inj["severity"] = qb_injury_severity_from_report(inj)
    return (
        inj.groupby("team", as_index=False)
        .agg(
            qb_injury_severity=("severity", "max"),
            qb_out_count=("report_status", lambda s: int((s == "Out").sum())),
        )
        .set_index("team")
    )


def latest_team_profiles(features: pd.DataFrame) -> pd.DataFrame:
    """Get the most recently PLAYED feature row for every team.

    The features table includes placeholder rows for future scheduled games
    (no score yet), so we must filter to games that have actually been played
    before taking the most recent one. Otherwise this silently grabs the
    season's last scheduled row (e.g. week 18) instead of the last completed
    game.
    """
    played = features[features["points_for"].notna()]
    profiles = (
        played.sort_values(["team", "gameday"])
        .groupby("team", as_index=False)
        .tail(1)
        .set_index("team")
    )
    return profiles


def latest_qb_starters(features: pd.DataFrame, snap_counts: pd.DataFrame) -> pd.DataFrame:
    """Identify each team's most recent ACTUAL starting QB (by snap share).

    Uses the last completed game (real snap-count data), not a carried-forward
    profile value, so the projection for the next week reflects whoever
    actually played most recently (e.g. an emergency backup who took over).
    """
    played = features.loc[features["points_for"].notna(), ["season", "week", "team", "gameday"]]
    starter_info = qb_starter_by_team_week(snap_counts)
    merged = played.merge(starter_info, on=["season", "week", "team"], how="left")
    latest = (
        merged.sort_values(["team", "gameday"])
        .groupby("team", as_index=False)
        .tail(1)
        .set_index("team")
    )
    return latest


def build_match_rows(
    schedule: pd.DataFrame,
    profiles: pd.DataFrame,
    starter_profiles: pd.DataFrame | None = None,
    live_injuries: pd.DataFrame | None = None,
    replacement_lookup: pd.DataFrame | None = None,
    replacement_level: float = 0.0,
    below_replacement_default: float = 0.0,
) -> pd.DataFrame:
    """Create one row per upcoming team-game for prediction."""
    rows = []

    if starter_profiles is None:
        starter_profiles = pd.DataFrame(columns=["starter_pfr_id", "starter_snap_pct"])
    if live_injuries is None:
        live_injuries = pd.DataFrame(columns=["qb_injury_severity", "qb_out_count"])
    if replacement_lookup is None:
        replacement_lookup = pd.DataFrame(columns=["career_qbr_avg"]).set_index(
            pd.Index([], name="pfr_id")
        )
    elif replacement_lookup.index.name != "pfr_id":
        replacement_lookup = replacement_lookup.set_index("pfr_id")

    def _qb_availability(team: str) -> tuple[float, float, float, float]:
        """Derive injury severity + QB-value-over-replacement for a team
        entering the target week, using the most recently played game's
        actual starter (via snap counts) and a fresh injury-report check."""
        pfr_id = None
        stability = 0.0
        if team in starter_profiles.index:
            pfr_id = starter_profiles.loc[team, "starter_pfr_id"]
            snap_pct = starter_profiles.loc[team, "starter_snap_pct"]
            stability = float(snap_pct) if pd.notna(snap_pct) else 0.0

        if pd.notna(pfr_id) and pfr_id in replacement_lookup.index:
            replacement_score = float(replacement_lookup.loc[pfr_id, "career_qbr_avg"]) - replacement_level
        else:
            replacement_score = below_replacement_default

        if team in live_injuries.index:
            severity = float(live_injuries.loc[team, "qb_injury_severity"])
            out_count = float(live_injuries.loc[team, "qb_out_count"])
        else:
            # No report filed yet for the target week: assume no known issue
            # rather than carrying a stale severity forward from last week.
            severity = 0.0
            out_count = 0.0

        if severity >= 3:
            replacement_score = min(replacement_score, below_replacement_default)

        return severity, out_count, replacement_score, stability

    for _, game in schedule.iterrows():
        for is_home, team_key, opp_key in [
            (1, "home_team", "away_team"),
            (0, "away_team", "home_team"),
        ]:
            team = game[team_key]
            opponent = game[opp_key]

            if team not in profiles.index or opponent not in profiles.index:
                continue

            team_profile = profiles.loc[team]
            opponent_profile = profiles.loc[opponent]

            (
                qb_injury_severity,
                qb_out_count,
                qb_replacement_score,
                qb_starter_stability,
            ) = _qb_availability(team)
            (
                opp_qb_injury_severity,
                opp_qb_out_count,
                opp_qb_replacement_score,
                opp_qb_starter_stability,
            ) = _qb_availability(opponent)

            row = {
                "season": game["season"],
                "week": game["week"],
                "game_id": game["game_id"],
                "team": team,
                "opponent": opponent,
                "is_home": is_home,
                "elo_diff": float(team_profile["elo_pre"] - opponent_profile["elo_pre"]),
                "points_for_avg_3": float(team_profile["points_for_avg_3"]),
                "points_against_avg_3": float(team_profile["points_against_avg_3"]),
                "point_diff_avg_3": float(team_profile["point_diff_avg_3"]),
                "win_pct_3": float(team_profile["win_pct_3"]),
                "points_for_avg_5": float(team_profile["points_for_avg_5"]),
                "points_against_avg_5": float(team_profile["points_against_avg_5"]),
                "point_diff_avg_5": float(team_profile["point_diff_avg_5"]),
                "win_pct_5": float(team_profile["win_pct_5"]),
                "rest_days": int(team_profile["rest_days"]),
                "qb_qbr_total_avg_3": float(team_profile["qb_qbr_total_avg_3"]),
                "qb_pts_added_avg_3": float(team_profile["qb_pts_added_avg_3"]),
                "def_sacks_avg_3": float(team_profile["def_sacks_avg_3"]),
                "def_hurries_avg_3": float(team_profile["def_hurries_avg_3"]),
                "st_tds_avg_3": float(team_profile["st_tds_avg_3"]),
                "st_snap_pct_avg_3": float(team_profile["st_snap_pct_avg_3"]),
                "opp_elo_pre": float(opponent_profile["elo_pre"]),
                "opp_win_pct_3": float(opponent_profile["win_pct_3"]),
                "opp_point_diff_avg_3": float(opponent_profile["point_diff_avg_3"]),
                "opp_qb_qbr_avg_3": float(opponent_profile["qb_qbr_total_avg_3"]),
                "opp_def_sacks_avg_3": float(opponent_profile["def_sacks_avg_3"]),
                "opp_st_tds_avg_3": float(opponent_profile["st_tds_avg_3"]),
                "opp_st_snap_pct_avg_3": float(opponent_profile["st_snap_pct_avg_3"]),
                "qb_injury_severity": qb_injury_severity,
                "qb_out_count": qb_out_count,
                "qb_replacement_score": qb_replacement_score,
                "qb_starter_stability": qb_starter_stability,
                "opp_qb_injury_severity": opp_qb_injury_severity,
                "opp_qb_out_count": opp_qb_out_count,
                "opp_qb_replacement_score": opp_qb_replacement_score,
                "opp_qb_starter_stability": opp_qb_starter_stability,
            }
            rows.append(row)

    return pd.DataFrame(rows)


def predict_weekly(season: int, week: int) -> pd.DataFrame:
    """Run the weekly prediction pipeline and save the results."""
    features = load_features()
    # Ensure features have early-season imputation applied (idempotent)
    features = impute_prev_season_baselines(features)
    schedule = load_schedule(season, week)

    # Do not use completed games from the target or later weeks when a
    # historical week is requested. This is not a full as-of snapshot replay.
    history = features.loc[
        (features["season"] < season)
        | ((features["season"] == season) & (features["week"] < week))
    ]
    profiles = latest_team_profiles(history)

    # QB availability inputs: the most recent ACTUAL starter (from snap
    # counts), a fresh injury-report pull for the target week, and the
    # replacement-level QBR baseline used to score/degrade that starter.
    snap_counts = load_snap_counts()
    starter_profiles = latest_qb_starters(history, snap_counts)
    live_injuries = load_live_qb_injury_status(season, week)
    qbr = load_qbr_weekly()
    qbr_history = qbr.loc[
        (qbr["season"] < season)
        | ((qbr["season"] == season) & (qbr["week_num"] < week))
    ]
    replacement_lookup, replacement_level, below_replacement_default = qb_replacement_baseline(
        qbr_history, load_player_ids()
    )

    match_rows = build_match_rows(
        schedule,
        profiles,
        starter_profiles,
        live_injuries,
        replacement_lookup,
        replacement_level,
        below_replacement_default,
    )

    if match_rows.empty:
        raise ValueError(f"No upcoming games found for season={season}, week={week}.")

    # For each model, create X subset according to its expected features
    models = load_all_models()
    if not models:
        raise RuntimeError('No models available in MODEL_DIR')

    for label, blob in models.items():
        feat_cols = blob.get('features') or FEATURE_COLUMNS
        Xm = match_rows[feat_cols].copy()
        if Xm.isna().any().any():
            missing = Xm.isna().sum()
            warnings.warn(f"Imputing missing feature values for model {label}: {missing[missing>0].to_dict()}")
            Xm = Xm.fillna(0)

        scaler = blob.get('scaler')
        if scaler is not None:
            Xm_input = pd.DataFrame(scaler.transform(Xm), columns=feat_cols, index=Xm.index)
        else:
            Xm_input = Xm

        win_m = blob['win']
        spread_m = blob['spread']

        # win probability
        if hasattr(win_m, 'predict_proba'):
            match_rows[f'pred_win_{label}'] = win_m.predict_proba(Xm_input)[:,1]
        else:
            match_rows[f'pred_win_{label}'] = win_m.predict(Xm_input)

        # spread
        match_rows[f'pred_spread_{label}'] = spread_m.predict(Xm_input)

    home_rows = match_rows[match_rows['is_home'] == 1].copy()
    if 'et' in models:
        home_rows['predicted_win_prob'] = home_rows['pred_win_et']
        home_rows['predicted_point_diff'] = home_rows['pred_spread_et']
    elif 'baseline' in models:
        home_rows['predicted_win_prob'] = home_rows['pred_win_baseline']
        home_rows['predicted_point_diff'] = home_rows['pred_spread_baseline']
    else:
        first_model = next(iter(models))
        home_rows['predicted_win_prob'] = home_rows[f'pred_win_{first_model}']
        home_rows['predicted_point_diff'] = home_rows[f'pred_spread_{first_model}']

    # build columns for output: baseline prediction data and all-model comparisons
    baseline_cols = [
        'season',
        'week',
        'game_id',
        'team',
        'opponent',
        'predicted_win_prob',
        'predicted_point_diff',
    ]
    predictions = home_rows[baseline_cols].rename(columns={'team':'home_team','opponent':'away_team','predicted_point_diff':'predicted_home_point_diff'})

    output_path = PREDICTIONS_DIR / f"weekly_{season}_week_{week}.csv"
    predictions.to_csv(output_path, index=False)
    print(f"Saved weekly predictions → {output_path}")

    multi_cols = ['season','week','game_id','team','opponent']
    for label in models.keys():
        multi_cols += [f'pred_win_{label}', f'pred_spread_{label}']
    multi_predictions = home_rows[multi_cols].rename(columns={'team':'home_team','opponent':'away_team'})
    multi_output_path = PREDICTIONS_DIR / f"weekly_{season}_week_{week}_multi.csv"
    multi_predictions.to_csv(multi_output_path, index=False)
    print(f"Saved multi-model weekly predictions → {multi_output_path}")
    
    # Print nice console table showing all model predictions
    print('\n' + '='*140)
    print(f'WEEK {week} PREDICTIONS - MODEL COMPARISON')
    print('='*140)
    display_df = multi_predictions.copy()
    display_df = display_df.drop(columns=['season', 'week', 'game_id'])
    # Show compact view with short model names
    display_table = display_df[['home_team', 'away_team']].copy()
    for label in models.keys():
        win_col = f'pred_win_{label}'
        spread_col = f'pred_spread_{label}'
        if win_col in display_df.columns and spread_col in display_df.columns:
            display_table[f'{label} (W)'] = display_df[win_col].round(3)
            display_table[f'{label} (S)'] = display_df[spread_col].round(2)
    
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 200, 'display.max_colwidth', 10):
        print(display_table.to_string(index=False))
    print('\nLegend: (W) = Win Probability, (S) = Spread Prediction')
    print('='*140 + '\n')
    
    # Save comparison table to CSV
    comparison_output_path = PREDICTIONS_DIR / f"weekly_{season}_week_{week}_comparison.csv"
    display_table.to_csv(comparison_output_path, index=False)
    print(f"Saved model comparison → {comparison_output_path}")
    
    return predictions


def run(season: int, week: int) -> pd.DataFrame:
    """Entrypoint for command-line usage or direct execution."""
    return predict_weekly(season, week)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run weekly NFL predictions using the latest saved model."
    )
    parser.add_argument("--season", type=int, required=True, help="Season year")
    parser.add_argument("--week", type=int, required=True, help="Week number")
    args = parser.parse_args()

    predict_weekly(args.season, args.week)
