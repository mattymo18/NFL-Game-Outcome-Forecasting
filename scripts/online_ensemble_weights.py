"""
Online gradient-descent-learned ensemble blend weights.

Currently generate_weekly_report.py blends the 6 models (baseline, lgbm,
xgb, rf, et, penalized) with a plain unweighted mean of win probabilities
(see ENSEMBLE_MODELS / ensemble_win_prob there). This script tests whether
learning per-model blend weights with one online SGD step per week - using
only results already known at that point in the season, never looking
ahead - beats the static mean, and lets weights adapt as team/model
performance shifts.

Model:  ensemble_logit = bias + sum_i w_i * logit(p_i)
        ensemble_prob  = sigmoid(ensemble_logit)
This is logistic-regression stacking; the online update after each week's
results land is the standard log-loss gradient step:
    grad_w_i = mean((pred - actual) * logit(p_i))
    grad_b   = mean(pred - actual)
    w_i -= lr * grad_w_i ;  b -= lr * grad_b

Evaluation is "prequential": each week is scored with the CURRENT weights
(learned only from prior weeks) before that week's results are used to
update the weights for the next week - this means the reported accuracy is
genuinely out-of-sample, just like real weekly report usage.

Usage:
    .venv/bin/python3 scripts/online_ensemble_weights.py --season 2026
"""

from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR

PREDICTIONS_DIR = PROJECT_ROOT / "predictions"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Mirrors ENSEMBLE_MODELS in scripts/generate_weekly_report.py (nn excluded -
# unreliable per results/nn_prototype.txt).
ENSEMBLE_MODELS = ["baseline", "lgbm", "xgb", "rf", "et", "penalized"]
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def find_multi_files(season: int) -> list[tuple[int, Path]]:
    pattern = re.compile(rf"^weekly_{season}_week_(\d+)_multi\.csv$")
    files = []
    for p in PREDICTIONS_DIR.glob(f"weekly_{season}_week_*_multi.csv"):
        m = pattern.match(p.name)
        if m:
            files.append((int(m.group(1)), p))
    files.sort(key=lambda t: t[0])
    return files


def load_week(path: Path, games: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.merge(games[["game_id", "home_score", "away_score"]], on="game_id", how="left")
    df = df[df["home_score"].notna() & df["away_score"].notna()].copy()
    df = df[df["home_score"] != df["away_score"]]  # drop ties - ambiguous binary target
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    return df


def run(season: int, lr: float = 0.05, epochs_per_week: int = 20):
    games = pd.read_parquet(RAW_DATA_DIR / "games_raw.parquet")
    weekly_files = find_multi_files(season)
    if not weekly_files:
        print(f"No *_multi.csv files found for season {season}.")
        return

    n_models = len(ENSEMBLE_MODELS)
    # Start at 1/n_models each (approximates the current plain-mean ensemble
    # in logit space) rather than 1.0 each, which would start wildly
    # overconfident (summing 6 full-strength logits) before SGD has a chance
    # to correct it - a bad cold start that previously wrecked early log-loss.
    w = np.full(n_models, 1.0 / n_models)
    b = 0.0

    weight_history = []
    eval_rows = []

    for week, path in weekly_files:
        df = load_week(path, games)
        if df.empty:
            continue

        X = np.column_stack([logit(df[f"pred_win_{m}"].values) for m in ENSEMBLE_MODELS])
        y = df["home_win"].values.astype(float)

        # --- Evaluate with CURRENT weights BEFORE learning from this week ---
        mean_prob = df[[f"pred_win_{m}" for m in ENSEMBLE_MODELS]].mean(axis=1).values
        mean_acc = float(((mean_prob > 0.5).astype(int) == y).mean())
        mean_ll = log_loss(y, mean_prob)

        online_prob = sigmoid(b + X @ w)
        online_acc = float(((online_prob > 0.5).astype(int) == y).mean())
        online_ll = log_loss(y, online_prob)

        eval_rows.append(
            {
                "week": week,
                "n_games": len(df),
                "mean_ensemble_acc": mean_acc,
                "mean_ensemble_logloss": mean_ll,
                "online_ensemble_acc": online_acc,
                "online_ensemble_logloss": online_ll,
            }
        )

        # --- Online SGD update using this week's now-known results ---
        for _ in range(epochs_per_week):
            pred = sigmoid(b + X @ w)
            grad_w = X.T @ (pred - y) / len(y)
            grad_b = float(np.mean(pred - y))
            w -= lr * grad_w
            b -= lr * grad_b

        snapshot = {"week": week, "bias": float(b)}
        snapshot.update({m: float(wi) for m, wi in zip(ENSEMBLE_MODELS, w)})
        weight_history.append(snapshot)

    eval_df = pd.DataFrame(eval_rows)
    weight_df = pd.DataFrame(weight_history)

    total_games = int(eval_df["n_games"].sum())
    overall_mean_acc = float((eval_df["mean_ensemble_acc"] * eval_df["n_games"]).sum() / total_games)
    overall_online_acc = float((eval_df["online_ensemble_acc"] * eval_df["n_games"]).sum() / total_games)
    overall_mean_ll = float((eval_df["mean_ensemble_logloss"] * eval_df["n_games"]).sum() / total_games)
    overall_online_ll = float((eval_df["online_ensemble_logloss"] * eval_df["n_games"]).sum() / total_games)

    print(f"\nONLINE GRADIENT-LEARNED ENSEMBLE WEIGHTS — {season} season (prequential, out-of-sample)")
    print("=" * 84)
    print(f"{'Week':>4}  {'N':>3}  {'Mean Acc':>9}  {'Online Acc':>11}  {'Mean LL':>9}  {'Online LL':>10}")
    print("-" * 84)
    for _, r in eval_df.iterrows():
        print(
            f"{int(r['week']):>4}  {int(r['n_games']):>3}  {r['mean_ensemble_acc']:>8.1%}  "
            f"{r['online_ensemble_acc']:>10.1%}  {r['mean_ensemble_logloss']:>9.4f}  "
            f"{r['online_ensemble_logloss']:>10.4f}"
        )
    print("-" * 84)
    print(
        f"{'ALL':>4}  {total_games:>3}  {overall_mean_acc:>8.1%}  {overall_online_acc:>10.1%}  "
        f"{overall_mean_ll:>9.4f}  {overall_online_ll:>10.4f}"
    )
    print("=" * 84)

    final = weight_history[-1]
    print("\nFinal learned model weights (logit-space; >1 = trusted more than equal-weight, <1 = less):")
    for m in ENSEMBLE_MODELS:
        print(f"    {m:<10} w={final[m]:+.4f}")
    print(f"    {'bias':<10} b={final['bias']:+.4f}")

    eval_df.to_csv(RESULTS_DIR / f"ensemble_weight_backtest_{season}.csv", index=False)
    weight_df.to_csv(RESULTS_DIR / f"ensemble_weights_history_{season}.csv", index=False)
    with open(RESULTS_DIR / f"ensemble_weights_latest_{season}.json", "w") as f:
        json.dump(final, f, indent=2)

    plt.figure(figsize=(9, 5))
    for m in ENSEMBLE_MODELS:
        plt.plot(weight_df["week"], weight_df[m], marker="o", label=m)
    plt.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="equal-weight start")
    plt.xlabel("Week")
    plt.ylabel("Learned weight (logit space)")
    plt.title(f"Online Ensemble Weight Evolution — {season}")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"ensemble_weight_evolution_{season}.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(eval_df["week"], eval_df["mean_ensemble_acc"], marker="o", label="Static mean ensemble (current)")
    plt.plot(eval_df["week"], eval_df["online_ensemble_acc"], marker="o", label="Online gradient-learned")
    plt.ylabel("Weekly accuracy (out-of-sample)")
    plt.xlabel("Week")
    plt.title(f"Prequential Accuracy: Static Mean vs Online-Learned Ensemble — {season}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"ensemble_accuracy_comparison_{season}.png", dpi=150)
    plt.close()

    print(f"\nSaved backtest to results/ensemble_weight_backtest_{season}.csv")
    print(f"Saved weight history to results/ensemble_weights_history_{season}.csv")
    print(f"Saved latest weights to results/ensemble_weights_latest_{season}.json")
    print(f"Saved plots to {FIG_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest an online gradient-learned ensemble blend.")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--epochs-per-week", type=int, default=20)
    args = parser.parse_args()
    run(args.season, lr=args.lr, epochs_per_week=args.epochs_per_week)
