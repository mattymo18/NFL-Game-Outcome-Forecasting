"""
Exploratory analysis: is travel distance (miles between the away team's home
city and the game site) a statistically meaningful predictor of game outcome?

Generates:
  - results/travel_distance_analysis.json  (machine-readable stats)
  - results/travel_distance_analysis.txt   (human-readable summary)
  - results/figures/travel_distance_*.png  (supporting plots)

Run with: .venv/bin/python3 scripts/analyze_travel_distance.py
"""

from pathlib import Path
import json
import sys
from math import radians, sin, cos, asin, sqrt

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

OUT_DIR = PROJECT_ROOT / "results"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

EARTH_RADIUS_MILES = 3958.8

# ---------------------------------------------------------------------------
# Stadium / home-city coordinates (lat, lon), one entry per team abbreviation
# as it appears in games_raw.parquet. Relocated franchises (STL/LA, SD/LAC,
# OAK/LV) already use distinct abbreviations in the data per era, so no
# season-based overrides are needed.
# ---------------------------------------------------------------------------
TEAM_HOME_COORDS = {
    "ARI": (33.5276, -112.2626),
    "ATL": (33.7554, -84.4008),
    "BAL": (39.2780, -76.6227),
    "BUF": (42.7738, -78.7870),
    "CAR": (35.2258, -80.8528),
    "CHI": (41.8623, -87.6167),
    "CIN": (39.0955, -84.5160),
    "CLE": (41.5061, -81.6995),
    "DAL": (32.7473, -97.0945),
    "DEN": (39.7439, -105.0201),
    "DET": (42.3400, -83.0456),
    "GB": (44.5013, -88.0622),
    "HOU": (29.6847, -95.4107),
    "IND": (39.7601, -86.1639),
    "JAX": (30.3239, -81.6373),
    "KC": (39.0489, -94.4839),
    "LA": (33.9535, -118.3392),
    "LAC": (33.9535, -118.3392),
    "LV": (36.0909, -115.1833),
    "MIA": (25.9580, -80.2389),
    "MIN": (44.9735, -93.2575),
    "NE": (42.0909, -71.2643),
    "NO": (29.9511, -90.0812),
    "NYG": (40.8135, -74.0744),
    "NYJ": (40.8135, -74.0744),
    "OAK": (37.7516, -122.2005),
    "PHI": (39.9008, -75.1675),
    "PIT": (40.4468, -80.0158),
    "SD": (32.7831, -117.1196),
    "SEA": (47.5952, -122.3316),
    "SF": (37.4030, -121.9700),
    "STL": (38.6329, -90.1886),
    "TB": (27.9759, -82.5033),
    "TEN": (36.1665, -86.7713),
    "WAS": (38.9077, -76.8645),
}

# International / neutral-site venues, keyed by the exact `stadium` string
# used in games_raw.parquet. Games played at these venues use the venue's
# own coordinates as the "game location" rather than the nominal home team's
# city, since both teams traveled there.
NEUTRAL_VENUE_COORDS = {
    "Wembley Stadium": (51.5560, -0.2795),
    "Tottenham Hotspur Stadium": (51.6043, -0.0664),
    "Tottenham Stadium": (51.6043, -0.0664),
    "Twickenham Stadium": (51.4548, -0.3406),
    "Azteca Stadium": (19.3029, -99.1505),
    "Estadio Banorte": (25.6667, -100.2458),
    "Allianz Arena": (48.2188, 11.6247),
    "FC Bayern Munich Stadium": (48.2188, 11.6247),
    "Deutsche Bank Park": (50.0686, 8.6455),
    "Arena Corinthians": (-23.5453, -46.4731),
    "Maracana Stadium": (-22.9122, -43.2302),
    "Bernabeu": (40.4531, -3.6883),
    "Melbourne Cricket Ground": (-37.8199, 144.9834),
    "Stade de France": (48.9244, 2.3601),
    "Rogers Centre": (43.6414, -79.3894),
}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * asin(sqrt(a))


def game_location_coords(row: pd.Series) -> tuple[float, float]:
    """Actual game-site coordinates: neutral venue if applicable, else the
    nominal home team's home city."""
    neutral = NEUTRAL_VENUE_COORDS.get(row["stadium"])
    if neutral is not None:
        return neutral
    return TEAM_HOME_COORDS[row["home_team"]]


def load_games() -> pd.DataFrame:
    games = pd.read_parquet(RAW_DATA_DIR / "games_raw.parquet")
    games = games[games["home_score"].notna() & games["away_score"].notna()].copy()
    games = games[games["home_team"].isin(TEAM_HOME_COORDS) & games["away_team"].isin(TEAM_HOME_COORDS)].copy()
    return games


def add_distance_and_outcomes(games: pd.DataFrame) -> pd.DataFrame:
    game_lat, game_lon = zip(*games.apply(game_location_coords, axis=1))
    games = games.assign(game_lat=game_lat, game_lon=game_lon)

    away_lat = games["away_team"].map(lambda t: TEAM_HOME_COORDS[t][0])
    away_lon = games["away_team"].map(lambda t: TEAM_HOME_COORDS[t][1])

    games["distance_miles"] = [
        haversine_miles(alat, alon, glat, glon)
        for alat, alon, glat, glon in zip(away_lat, away_lon, games["game_lat"], games["game_lon"])
    ]

    games["point_diff_home"] = games["home_score"] - games["away_score"]
    games["home_win"] = (games["home_score"] > games["away_score"]).astype(int)
    games["rest_diff"] = games["home_rest"] - games["away_rest"]
    return games


def load_elo_diff(games: pd.DataFrame) -> pd.DataFrame:
    """Merge in elo_diff (home_elo - away_elo) from the engineered feature
    table, purely as a reference baseline to contextualize distance's effect
    size against a feature already known to matter."""
    try:
        feats = pd.read_parquet(PROCESSED_DATA_DIR / "team_games_features.parquet")
    except FileNotFoundError:
        return games
    home_feats = feats[feats["is_home"] == 1][["game_id", "elo_diff"]]
    return games.merge(home_feats, on="game_id", how="left")


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (center - margin, center + margin)


def run_statistical_tests(games: pd.DataFrame) -> dict:
    results: dict = {}

    distance = games["distance_miles"].values
    point_diff = games["point_diff_home"].values
    win = games["home_win"].values

    # --- Correlation: distance vs point differential and vs win ---
    r_pd, p_pd = stats.pearsonr(distance, point_diff)
    r_win, p_win = stats.pearsonr(distance, win)  # equivalent to point-biserial for binary win
    results["pearson_distance_vs_point_diff"] = {"r": float(r_pd), "p_value": float(p_pd)}
    results["pearson_distance_vs_home_win"] = {"r": float(r_win), "p_value": float(p_win)}

    # --- Simple linear regression: point_diff ~ distance ---
    lin = stats.linregress(distance, point_diff)
    results["ols_point_diff_on_distance"] = {
        "slope_per_mile": float(lin.slope),
        "slope_per_1000mi": float(lin.slope * 1000),
        "intercept": float(lin.intercept),
        "r_value": float(lin.rvalue),
        "r_squared": float(lin.rvalue**2),
        "p_value": float(lin.pvalue),
        "stderr": float(lin.stderr),
    }

    # --- Distance quartile bins for ANOVA / chi-square / group comparisons ---
    games = games.copy()
    games["distance_bin"] = pd.qcut(games["distance_miles"], 4, duplicates="drop")
    bin_labels = [str(b) for b in games["distance_bin"].cat.categories]
    groups_point_diff = [g["point_diff_home"].values for _, g in games.groupby("distance_bin", observed=True)]

    f_stat, anova_p = stats.f_oneway(*groups_point_diff)
    grand_mean = point_diff.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups_point_diff)
    ss_total = sum((point_diff - grand_mean) ** 2)
    eta_squared = float(ss_between / ss_total)
    results["anova_point_diff_by_distance_quartile"] = {
        "bin_labels": bin_labels,
        "group_means": [float(g.mean()) for g in groups_point_diff],
        "group_ns": [int(len(g)) for g in groups_point_diff],
        "f_statistic": float(f_stat),
        "p_value": float(anova_p),
        "eta_squared": eta_squared,
    }

    h_stat, kw_p = stats.kruskal(*groups_point_diff)
    results["kruskal_wallis_point_diff_by_distance_quartile"] = {
        "h_statistic": float(h_stat),
        "p_value": float(kw_p),
    }

    # --- Chi-square: distance bin x win/loss ---
    contingency = pd.crosstab(games["distance_bin"], games["home_win"])
    chi2, chi2_p, dof, _ = stats.chi2_contingency(contingency)
    contingency.index = contingency.index.astype(str)
    results["chi_square_winloss_by_distance_quartile"] = {
        "chi2": float(chi2),
        "p_value": float(chi2_p),
        "dof": int(dof),
        "contingency_table": {str(k): v for k, v in contingency.to_dict().items()},
    }

    # --- Home win rate per bin, with 95% Wilson CI ---
    winrate_rows = []
    for label, g in games.groupby("distance_bin", observed=True):
        n = len(g)
        wins = int(g["home_win"].sum())
        lo, hi = wilson_ci(wins, n)
        winrate_rows.append(
            {
                "bin": str(label),
                "n": n,
                "win_rate": wins / n,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    results["home_win_rate_by_distance_quartile"] = winrate_rows

    # --- Logistic regression: win ~ distance, with likelihood-ratio p-value ---
    X = distance.reshape(-1, 1)
    logit = LogisticRegression()
    logit.fit(X, win)
    p_hat = logit.predict_proba(X)[:, 1]
    eps = 1e-12
    ll_full = float(np.sum(win * np.log(p_hat + eps) + (1 - win) * np.log(1 - p_hat + eps)))

    null_p = win.mean()
    ll_null = float(np.sum(win * np.log(null_p + eps) + (1 - win) * np.log(1 - null_p + eps)))

    lr_stat = 2 * (ll_full - ll_null)
    lr_p = float(stats.chi2.sf(lr_stat, df=1))
    mcfadden_r2 = float(1 - ll_full / ll_null) if ll_null != 0 else float("nan")

    results["logistic_regression_win_on_distance"] = {
        "coef_per_mile": float(logit.coef_[0][0]),
        "coef_per_1000mi": float(logit.coef_[0][0] * 1000),
        "intercept": float(logit.intercept_[0]),
        "likelihood_ratio_stat": float(lr_stat),
        "likelihood_ratio_p_value": lr_p,
        "mcfadden_pseudo_r2": mcfadden_r2,
    }

    # --- Context comparison: same tests against an established predictor ---
    context = {}
    r_rest, p_rest = stats.pearsonr(games["rest_diff"].values, point_diff)
    context["rest_diff_vs_point_diff"] = {"r": float(r_rest), "p_value": float(p_rest)}

    if "elo_diff" in games.columns and games["elo_diff"].notna().any():
        mask = games["elo_diff"].notna()
        r_elo, p_elo = stats.pearsonr(games.loc[mask, "elo_diff"], games.loc[mask, "point_diff_home"])
        context["elo_diff_vs_point_diff"] = {"r": float(r_elo), "p_value": float(p_elo), "n": int(mask.sum())}
    results["context_comparison"] = context

    results["n_games"] = int(len(games))
    results["distance_descriptives"] = {
        "mean": float(distance.mean()),
        "median": float(np.median(distance)),
        "std": float(distance.std()),
        "min": float(distance.min()),
        "max": float(distance.max()),
    }

    return results, games


def make_plots(games: pd.DataFrame, results: dict) -> None:
    distance = games["distance_miles"]
    point_diff = games["point_diff_home"]

    # 1. Histogram of travel distance
    plt.figure(figsize=(8, 5))
    plt.hist(distance, bins=40, color="#2b6cb0", edgecolor="white")
    plt.axvline(distance.mean(), color="firebrick", linestyle="--", label=f"Mean = {distance.mean():.0f} mi")
    plt.axvline(distance.median(), color="darkorange", linestyle="--", label=f"Median = {distance.median():.0f} mi")
    plt.xlabel("Away team travel distance (miles)")
    plt.ylabel("Number of games")
    plt.title("Distribution of Away-Team Travel Distance (2010-present)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "travel_distance_histogram.png", dpi=150)
    plt.close()

    # 2. Scatter: distance vs point diff with regression line
    ols = results["ols_point_diff_on_distance"]
    plt.figure(figsize=(8, 5))
    plt.scatter(distance, point_diff, alpha=0.15, s=12, color="#2b6cb0")
    xs = np.linspace(distance.min(), distance.max(), 100)
    ys = ols["intercept"] + ols["slope_per_mile"] * xs
    plt.plot(xs, ys, color="firebrick", linewidth=2, label="OLS fit")
    plt.xlabel("Away team travel distance (miles)")
    plt.ylabel("Home point differential (home - away score)")
    plt.title(
        f"Travel Distance vs. Point Differential\n"
        f"r = {ols['r_value']:.3f}, p = {ols['p_value']:.3g}, R\u00b2 = {ols['r_squared']:.4f}"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "travel_distance_vs_point_diff_scatter.png", dpi=150)
    plt.close()

    # 3. Boxplot: point diff by distance quartile
    anova = results["anova_point_diff_by_distance_quartile"]
    groups = [g["point_diff_home"].values for _, g in games.groupby("distance_bin", observed=True)]
    labels = anova["bin_labels"]
    plt.figure(figsize=(9, 5))
    plt.boxplot(groups, tick_labels=[f"Q{i+1}\n{lbl}" for i, lbl in enumerate(labels)], showmeans=True)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.ylabel("Home point differential")
    plt.xlabel("Away team travel distance quartile")
    plt.title(
        f"Point Differential by Travel-Distance Quartile\n"
        f"ANOVA F = {anova['f_statistic']:.2f}, p = {anova['p_value']:.3g}, "
        f"eta\u00b2 = {anova['eta_squared']:.4f}"
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "point_diff_by_distance_quartile_boxplot.png", dpi=150)
    plt.close()

    # 4. Bar chart: home win rate by distance quartile with 95% CI
    wr = results["home_win_rate_by_distance_quartile"]
    bins = [row["bin"] for row in wr]
    rates = [row["win_rate"] for row in wr]
    err_low = [row["win_rate"] - row["ci_low"] for row in wr]
    err_high = [row["ci_high"] - row["win_rate"] for row in wr]
    chi2res = results["chi_square_winloss_by_distance_quartile"]

    plt.figure(figsize=(9, 5))
    x = np.arange(len(bins))
    plt.bar(x, rates, yerr=[err_low, err_high], capsize=5, color="#2b6cb0")
    plt.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="50% baseline")
    plt.xticks(x, [f"Q{i+1}\n{b}" for i, b in enumerate(bins)])
    plt.ylabel("Home win rate")
    plt.xlabel("Away team travel distance quartile")
    plt.title(
        f"Home Win Rate by Travel-Distance Quartile (95% CI)\n"
        f"Chi-square p = {chi2res['p_value']:.3g}"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "home_winrate_by_distance_quartile_bar.png", dpi=150)
    plt.close()

    # 5. Context comparison: |r| of distance vs. established predictors
    context = results["context_comparison"]
    names = ["distance_miles"]
    values = [abs(results["pearson_distance_vs_point_diff"]["r"])]
    if "rest_diff_vs_point_diff" in context:
        names.append("rest_diff")
        values.append(abs(context["rest_diff_vs_point_diff"]["r"]))
    if "elo_diff_vs_point_diff" in context:
        names.append("elo_diff")
        values.append(abs(context["elo_diff_vs_point_diff"]["r"]))

    plt.figure(figsize=(7, 5))
    plt.bar(names, values, color=["#c05621", "#2b6cb0", "#2f855a"][: len(names)])
    plt.ylabel("|Pearson r| vs. home point differential")
    plt.title("Travel Distance vs. Established Predictors\n(effect size context)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "distance_vs_established_predictors_context.png", dpi=150)
    plt.close()


def write_reports(results: dict) -> None:
    with open(OUT_DIR / "travel_distance_analysis.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    lines = []
    lines.append("TRAVEL DISTANCE FEATURE ANALYSIS")
    lines.append("=" * 60)
    lines.append(f"Games analyzed: {results['n_games']}")
    d = results["distance_descriptives"]
    lines.append(
        f"Distance (mi): mean={d['mean']:.0f}, median={d['median']:.0f}, "
        f"std={d['std']:.0f}, min={d['min']:.0f}, max={d['max']:.0f}"
    )
    lines.append("")

    pdc = results["pearson_distance_vs_point_diff"]
    lines.append(f"Pearson r (distance vs point_diff): r={pdc['r']:.4f}, p={pdc['p_value']:.4g}")
    wc = results["pearson_distance_vs_home_win"]
    lines.append(f"Pearson r (distance vs home_win):   r={wc['r']:.4f}, p={wc['p_value']:.4g}")
    lines.append("")

    ols = results["ols_point_diff_on_distance"]
    lines.append(
        f"OLS point_diff ~ distance: slope={ols['slope_per_1000mi']:.4f} pts per 1000mi, "
        f"R2={ols['r_squared']:.5f}, p={ols['p_value']:.4g}"
    )
    lines.append("")

    anova = results["anova_point_diff_by_distance_quartile"]
    lines.append("One-way ANOVA: point_diff across distance quartiles")
    for lbl, mean, n in zip(anova["bin_labels"], anova["group_means"], anova["group_ns"]):
        lines.append(f"    {lbl}: n={n}, mean point_diff={mean:.3f}")
    lines.append(f"    F={anova['f_statistic']:.4f}, p={anova['p_value']:.4g}, eta2={anova['eta_squared']:.5f}")
    lines.append("")

    kw = results["kruskal_wallis_point_diff_by_distance_quartile"]
    lines.append(f"Kruskal-Wallis (non-parametric check): H={kw['h_statistic']:.4f}, p={kw['p_value']:.4g}")
    lines.append("")

    chi2res = results["chi_square_winloss_by_distance_quartile"]
    lines.append(f"Chi-square (win/loss x distance quartile): chi2={chi2res['chi2']:.4f}, "
                 f"dof={chi2res['dof']}, p={chi2res['p_value']:.4g}")
    lines.append("")

    lines.append("Home win rate by distance quartile (95% Wilson CI):")
    for row in results["home_win_rate_by_distance_quartile"]:
        lines.append(
            f"    {row['bin']}: n={row['n']}, win_rate={row['win_rate']:.3f} "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
        )
    lines.append("")

    logit = results["logistic_regression_win_on_distance"]
    lines.append(
        f"Logistic regression win ~ distance: coef={logit['coef_per_1000mi']:.4f} per 1000mi, "
        f"LR p={logit['likelihood_ratio_p_value']:.4g}, McFadden R2={logit['mcfadden_pseudo_r2']:.5f}"
    )
    lines.append("")

    context = results["context_comparison"]
    lines.append("Context comparison (|r| vs point_diff):")
    lines.append(f"    distance_miles: r={pdc['r']:.4f}")
    if "rest_diff_vs_point_diff" in context:
        lines.append(f"    rest_diff:      r={context['rest_diff_vs_point_diff']['r']:.4f}")
    if "elo_diff_vs_point_diff" in context:
        lines.append(f"    elo_diff:       r={context['elo_diff_vs_point_diff']['r']:.4f} "
                     f"(n={context['elo_diff_vs_point_diff']['n']})")

    with open(OUT_DIR / "travel_distance_analysis.txt", "w") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))


def run():
    games = load_games()
    games = add_distance_and_outcomes(games)
    games = load_elo_diff(games)

    results, games_binned = run_statistical_tests(games)
    make_plots(games_binned, results)
    write_reports(results)

    print(f"\nSaved figures to {FIG_DIR}")
    print(f"Saved results to {OUT_DIR / 'travel_distance_analysis.json'} and .txt")


if __name__ == "__main__":
    run()
