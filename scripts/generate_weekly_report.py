"""Generate a professional weekly betting recommendations PDF.

Reads the weekly multi-model predictions CSV (produced by
``scripts/predict_weekly.py``), blends the tree/linear model family into a
single ensemble (the NN prototype is excluded — see results/nn_prototype.txt),
and picks the projected winner of each game as whichever team the ensemble
gives >50% win probability to (never based on Vegas price). Games are ranked
by that win probability, most confident first. Every predicted winner gets a
recommended stake sized purely by its confidence tier (Caution/Slight/Lean/
Strong/Bet, based on win probability) — the more confident the model is, the
more is wagered, full stop. Edge over Vegas is computed and still shown for
reference, but it never influences stake size or which games get bet;
sizing is driven only by how sure the model is that a team wins.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import PREDICTIONS_DIR, RAW_DATA_DIR

# Models blended into the ensemble used for staking decisions. The NN
# prototype is intentionally excluded — results/nn_prototype.txt notes it is
# materially weaker/experimental.
ENSEMBLE_MODELS = ["baseline", "lgbm", "xgb", "rf", "et", "penalized"]

HEADER_COLOR = colors.HexColor("#102a43")
ROW_ALT_COLOR = colors.HexColor("#f0f4f8")
GRID_COLOR = colors.HexColor("#bcccdc")

# Stake (fraction of bankroll) for each confidence tier — this is the sole
# driver of stake size. Higher confidence always means a bigger stake,
# regardless of edge over Vegas: a heavy favorite the market already prices
# correctly still gets the biggest bet, and a near-coin-flip pick gets the
# smallest, never the other way around.
CONFIDENCE_STAKE_PCT = {
    "Caution": 0.005,
    "Slight": 0.01,
    "Lean": 0.015,
    "Strong": 0.025,
    "Bet": 0.04,
}


def moneyline_to_implied_prob(moneyline: float) -> float:
    """Convert American odds to raw (vig-included) implied probability."""
    if moneyline < 0:
        return -moneyline / (-moneyline + 100)
    return 100 / (moneyline + 100)


def moneyline_to_decimal_b(moneyline: float) -> float:
    """Net decimal odds ``b`` (profit per unit staked) used in the Kelly formula."""
    if moneyline < 0:
        return 100 / -moneyline
    return moneyline / 100


def kelly_fraction(prob: float, b: float) -> float:
    """Full Kelly stake fraction of bankroll. Negative values mean no edge."""
    if b <= 0:
        return 0.0
    return (prob * (b + 1) - 1) / b


def win_prob_confidence_label(prob: float) -> str:
    """Label the model's confidence in its projected winner, based on win probability."""
    if prob >= 0.80:
        return "Bet"
    if prob >= 0.65:
        return "Strong"
    if prob >= 0.55:
        return "Lean"
    if prob >= 0.52:
        return "Slight"
    return "Caution"


def format_moneyline(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    value = int(round(value))
    return f"+{value}" if value > 0 else str(value)


def load_predictions(season: int, week: int) -> pd.DataFrame:
    multi_path = PREDICTIONS_DIR / f"weekly_{season}_week_{week}_multi.csv"
    if not multi_path.exists():
        raise FileNotFoundError(
            f"{multi_path} not found. Run `make predict season={season} week={week}` first."
        )
    return pd.read_csv(multi_path)


def load_odds(season: int, week: int) -> pd.DataFrame:
    games_path = RAW_DATA_DIR / "games_raw.parquet"
    games = pd.read_parquet(games_path)
    sub = games[(games["season"] == season) & (games["week"] == week)].copy()
    cols = [
        "game_id",
        "gameday",
        "weekday",
        "gametime",
        "spread_line",
        "home_moneyline",
        "away_moneyline",
    ]
    return sub[cols]


def build_report_data(season: int, week: int) -> pd.DataFrame:
    """Merge predictions with sportsbook lines and compute picks/edges/stakes."""
    preds = load_predictions(season, week)
    odds = load_odds(season, week)
    df = preds.merge(odds, on="game_id", how="left")

    win_cols = [f"pred_win_{m}" for m in ENSEMBLE_MODELS]
    spread_cols = [f"pred_spread_{m}" for m in ENSEMBLE_MODELS]
    df["ensemble_win_prob"] = df[win_cols].mean(axis=1)
    df["ensemble_spread"] = df[spread_cols].mean(axis=1)
    df["model_consensus"] = (df[win_cols] > 0.5).sum(axis=1)

    df["home_implied_raw"] = df["home_moneyline"].apply(
        lambda x: moneyline_to_implied_prob(x) if pd.notna(x) else pd.NA
    )
    df["away_implied_raw"] = df["away_moneyline"].apply(
        lambda x: moneyline_to_implied_prob(x) if pd.notna(x) else pd.NA
    )
    vig_sum = df["home_implied_raw"] + df["away_implied_raw"]
    df["home_implied_novig"] = df["home_implied_raw"] / vig_sum
    df["ml_edge_home"] = df["ensemble_win_prob"] - df["home_implied_novig"]

    def pick_row(row: pd.Series) -> pd.Series:
        """Pick whichever team the ensemble gives >50% win probability to.

        The pick is driven purely by the model's own win probability, never by
        which side has the better price relative to Vegas — that previously
        let a team with a losing model win probability (but a very cheap
        Vegas price) get selected as a "value" bet, which is not what "who do
        we think wins" should mean.
        """
        model_prob_home = row["ensemble_win_prob"]
        if pd.isna(model_prob_home):
            return pd.Series(
                {
                    "ml_pick": None,
                    "ml_pick_prob": None,
                    "ml_pick_vegas_prob": None,
                    "ml_pick_moneyline": None,
                    "ml_edge": None,
                    "ml_full_kelly": None,
                }
            )
        if model_prob_home >= 0.5:
            team, model_prob, vegas_prob, moneyline = (
                row["home_team"],
                model_prob_home,
                row["home_implied_novig"],
                row["home_moneyline"],
            )
        else:
            team, model_prob, vegas_prob, moneyline = (
                row["away_team"],
                1 - model_prob_home,
                1 - row["home_implied_novig"] if pd.notna(row["home_implied_novig"]) else pd.NA,
                row["away_moneyline"],
            )

        if pd.isna(vegas_prob) or pd.isna(moneyline):
            edge = None
            full_kelly = None
        else:
            edge = model_prob - vegas_prob
            b = moneyline_to_decimal_b(moneyline)
            full_kelly = max(kelly_fraction(model_prob, b), 0.0)

        return pd.Series(
            {
                "ml_pick": team,
                "ml_pick_prob": model_prob,
                "ml_pick_vegas_prob": vegas_prob if pd.notna(vegas_prob) else None,
                "ml_pick_moneyline": moneyline if pd.notna(moneyline) else None,
                "ml_edge": edge,
                "ml_full_kelly": full_kelly,
            }
        )

    df = df.join(df.apply(pick_row, axis=1))

    # Internal convention: spread_line/ensemble_spread > 0 means the home team
    # is favored (verified empirically against completed-game home margins).
    # Standard sportsbook display convention is the opposite sign: the
    # favorite is shown as a negative number (e.g. "-3.5"), the underdog as
    # positive (e.g. "+3.5"). We keep the internal sign for the edge/pick math
    # below and only flip the sign when rendering for display.
    df["ats_edge_home"] = df["ensemble_spread"] - df["spread_line"]
    df["ats_pick"] = df.apply(
        lambda r: (
            None
            if pd.isna(r["spread_line"])
            else (r["home_team"] if r["ats_edge_home"] >= 0 else r["away_team"])
        ),
        axis=1,
    )
    df["vegas_spread_home_display"] = -df["spread_line"]
    df["model_spread_home_display"] = -df["ensemble_spread"]
    df["ats_edge_pts"] = df["ats_edge_home"].abs()

    return df


def apply_staking(
    df: pd.DataFrame,
    bankroll: float,
    max_bet_pct: float,
    min_win_prob: float = 0.50,
) -> pd.DataFrame:
    """Recommend a stake for every predicted winner, sized purely by
    confidence tier (``CONFIDENCE_STAKE_PCT``) — never by edge/Kelly. This
    guarantees stronger picks always get a bigger stake than weaker ones,
    regardless of how the game is priced at the sportsbook.
    """
    df = df.copy()
    df["ml_confidence"] = df["ml_pick_prob"].apply(
        lambda p: win_prob_confidence_label(p) if pd.notna(p) else "N/A"
    )
    qualifies = df["ml_pick_prob"].notna() & (df["ml_pick_prob"] >= min_win_prob)

    stake_fraction = df["ml_confidence"].map(CONFIDENCE_STAKE_PCT).fillna(0.0).clip(
        upper=max_bet_pct
    )

    df["ml_recommended_fraction"] = 0.0
    df.loc[qualifies, "ml_recommended_fraction"] = stake_fraction[qualifies]
    df["ml_recommended_stake"] = df["ml_recommended_fraction"] * bankroll
    return df


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, spaceAfter=6
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubtitleCenter",
            parent=styles["Normal"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#334e68"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=HEADER_COLOR,
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(name="BodyCompact", parent=styles["BodyText"], leading=13, spaceAfter=6)
    )
    styles.add(
        ParagraphStyle(
            name="Disclaimer",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#627d98"),
        )
    )
    return styles


def _table(data: list, col_widths: list) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HEADER_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, ROW_ALT_COLOR]),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def build_pdf(
    df: pd.DataFrame,
    season: int,
    week: int,
    bankroll: float,
    max_bet_pct: float,
    min_win_prob: float,
    output_path: Path,
) -> Path:
    styles = _styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    story: list = []
    story.append(Paragraph(f"NFL Week {week} ({season}) Betting Recommendations", styles["TitleCenter"]))
    story.append(
        Paragraph(
            f"Ensemble model: baseline, LightGBM, XGBoost, RandomForest, ExtraTrees, Penalized GLM "
            f"&middot; Bankroll assumption: ${bankroll:,.0f}",
            styles["SubtitleCenter"],
        )
    )
    story.append(
        Paragraph(
            "For entertainment and informational purposes only. Model probabilities are estimates, "
            "not guarantees — sports outcomes are inherently uncertain. Bet only what you can afford "
            "to lose, and never more than the suggested stake sizes below.",
            styles["Disclaimer"],
        )
    )
    story.append(Spacer(1, 0.12 * inch))

    predicted = df[df["ml_pick_prob"].notna()].copy()
    top_plays = predicted[predicted["ml_pick_prob"] > 0.5].sort_values(
        "ml_pick_prob", ascending=False
    )

    story.append(Paragraph("Predicted Winners &mdash; Ranked by Model Confidence", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Ranked purely by the ensemble's win probability for its projected winner, highest "
            "confidence first &mdash; not by edge over Vegas. Stake size is driven only by that same "
            "confidence tier (Caution/Slight/Lean/Strong/Bet): the more sure the model is, the more is "
            "wagered, regardless of how much (or little) edge there is over the Vegas price. "
            "<b>Vegas Win%</b> is the same team's no-vig market-implied probability, shown alongside "
            "for comparison only.",
            styles["BodyCompact"],
        )
    )
    if top_plays.empty:
        story.append(
            Paragraph(
                "No predictions were available for this slate.",
                styles["BodyCompact"],
            )
        )
    else:
        top_data = [["Matchup", "Predicted Winner", "Model Win%", "Vegas Win%", "Edge", "Confidence", "Stake"]]
        for _, r in top_plays.iterrows():
            vegas_str = f"{r['ml_pick_vegas_prob'] * 100:.1f}%" if pd.notna(r["ml_pick_vegas_prob"]) else "N/A"
            edge_str = f"{r['ml_edge'] * 100:+.1f}%" if pd.notna(r["ml_edge"]) else "N/A"
            stake_str = (
                f"${r['ml_recommended_stake']:,.0f} ({r['ml_recommended_fraction'] * 100:.1f}%)"
                if r["ml_recommended_fraction"] > 0
                else "Pass"
            )
            top_data.append(
                [
                    f"{r['away_team']} @ {r['home_team']}",
                    r["ml_pick"],
                    f"{r['ml_pick_prob'] * 100:.1f}%",
                    vegas_str,
                    edge_str,
                    r["ml_confidence"],
                    stake_str,
                ]
            )
        story.append(
            _table(
                top_data,
                [1.0 * inch, 1.15 * inch, 0.8 * inch, 0.8 * inch, 0.6 * inch, 0.75 * inch, 1.1 * inch],
            )
        )

    story.append(Spacer(1, 0.16 * inch))
    story.append(Paragraph("Full Slate &mdash; Moneyline", styles["SectionHeading"]))
    ml_data = [["Matchup", "Predicted Winner", "Model Win%", "Vegas Win%", "Edge", "Confidence", "Stake"]]
    for _, r in df.sort_values("game_id").iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        if pd.isna(r["ml_pick"]):
            ml_data.append([matchup, "N/A", "N/A", "N/A", "N/A", "N/A", "$0"])
            continue
        vegas_str = f"{r['ml_pick_vegas_prob'] * 100:.1f}%" if pd.notna(r["ml_pick_vegas_prob"]) else "N/A"
        edge_str = f"{r['ml_edge'] * 100:+.1f}%" if pd.notna(r["ml_edge"]) else "N/A"
        ml_data.append(
            [
                matchup,
                r["ml_pick"],
                f"{r['ml_pick_prob'] * 100:.1f}%",
                vegas_str,
                edge_str,
                r["ml_confidence"],
                f"${r['ml_recommended_stake']:,.0f}" if r["ml_recommended_fraction"] > 0 else "Pass",
            ]
        )
    story.append(
        _table(
            ml_data,
            [1.0 * inch, 1.15 * inch, 0.8 * inch, 0.8 * inch, 0.6 * inch, 0.75 * inch, 1.1 * inch],
        )
    )

    story.append(Spacer(1, 0.16 * inch))
    story.append(Paragraph("Against The Spread (ATS) Board", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Spreads below use standard sportsbook notation: a <b>negative</b> number is the "
            "points that team is favored to win by; a <b>positive</b> number is the points that "
            "team is expected to lose by (i.e. the points it \"gets\" against the spread). "
            "<b>ATS Pick</b> is the side the model favors to cover that line.",
            styles["BodyCompact"],
        )
    )
    ats_data = [["Matchup", "Vegas Line (Home)", "Model Line (Home)", "Edge", "ATS Pick"]]
    for _, r in df.sort_values("game_id").iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        if pd.isna(r["spread_line"]):
            ats_data.append([matchup, "N/A", f"{r['model_spread_home_display']:+.1f}", "N/A", "N/A"])
            continue
        ats_data.append(
            [
                matchup,
                f"{r['vegas_spread_home_display']:+.1f}",
                f"{r['model_spread_home_display']:+.1f}",
                f"{r['ats_edge_pts']:.1f} pts",
                r["ats_pick"],
            ]
        )
    story.append(
        _table(ats_data, [1.3 * inch, 1.35 * inch, 1.35 * inch, 1.0 * inch, 0.9 * inch])
    )

    story.append(Spacer(1, 0.16 * inch))
    story.append(Paragraph("Methodology", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Model win probability and predicted margin are the average across six trained models "
            "(baseline logistic, LightGBM, XGBoost, RandomForest, ExtraTrees, penalized GLM). The "
            "<b>predicted winner</b> for each game is simply whichever team the ensemble gives a "
            "win probability above 50% &mdash; the ranking and pick never depend on the Vegas price. "
            "Vegas win probability removes the sportsbook vig by normalizing both moneylines' implied "
            "probabilities to sum to 100%, and is shown next to the model's number purely for "
            "comparison. Edge = model probability minus no-vig Vegas probability for the predicted "
            "winner, shown for reference only &mdash; it plays no role in the pick or the stake. "
            "Every predicted winner gets a stake sized only by its confidence tier (Caution 50-52% win "
            "probability, Slight 52-55%, Lean 55-65%, Strong 65-80%, Bet 80%+), so more confident picks "
            f"always get more money than less confident ones &mdash; capped at {max_bet_pct * 100:.0f}% "
            "of bankroll per game.",
            styles["BodyCompact"],
        )
    )

    doc.build(story)
    return output_path


def run(
    season: int,
    week: int,
    bankroll: float = 1000.0,
    max_bet_pct: float = 0.05,
    min_win_prob: float = 0.50,
    output: Path | None = None,
) -> Path:
    df = build_report_data(season, week)
    df = apply_staking(df, bankroll, max_bet_pct, min_win_prob)
    output_path = output or (PREDICTIONS_DIR / f"weekly_{season}_week_{week}_report.pdf")
    return build_pdf(df, season, week, bankroll, max_bet_pct, min_win_prob, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a professional weekly betting recommendations PDF."
    )
    parser.add_argument("--season", type=int, required=True, help="Season year")
    parser.add_argument("--week", type=int, required=True, help="Week number")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Total weekly bankroll in dollars")
    parser.add_argument(
        "--max-bet-pct",
        type=float,
        default=0.05,
        help="Maximum stake as a fraction of bankroll for any single game (default 0.05 = 5%%)",
    )
    parser.add_argument(
        "--min-win-prob",
        type=float,
        default=0.50,
        help=(
            "Minimum model win probability required to include a game's stake recommendation "
            "(default 0.50 includes every predicted winner, since picks already require >=50%%)"
        ),
    )
    parser.add_argument("--output", type=str, default=None, help="Optional output PDF path override")
    args = parser.parse_args()

    out = run(
        args.season,
        args.week,
        bankroll=args.bankroll,
        max_bet_pct=args.max_bet_pct,
        min_win_prob=args.min_win_prob,
        output=Path(args.output) if args.output else None,
    )
    print(f"Saved weekly betting report → {out}")
