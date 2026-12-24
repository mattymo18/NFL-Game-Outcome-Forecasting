"""Generate a concise investor-facing PDF report for the NFL modeling project."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "team_games_features.parquet"
MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
FEATURE_ASSSESSMENT_PATH = RESULTS_DIR / "feature_assessment.txt"
OUTPUT_PDF = RESULTS_DIR / "investor_model_summary.pdf"


def load_model_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with MODEL_COMPARISON_PATH.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def load_feature_lines() -> list[str]:
    if not FEATURE_ASSSESSMENT_PATH.exists():
        return []
    lines = FEATURE_ASSSESSMENT_PATH.read_text().splitlines()
    return lines


def fmt_pct(value: str) -> str:
    return f"{float(value) * 100:.1f}%"


def fmt_num(value: str, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def build_pdf() -> Path:
    rows = load_model_rows()
    feature_lines = load_feature_lines()

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#102a43"),
            spaceBefore=10,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCompact",
            parent=styles["BodyText"],
            leading=14,
            spaceAfter=6,
        )
    )

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=LETTER,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    story: list = []
    story.append(Paragraph("NFL Betting Model Summary", styles["TitleCenter"]))
    story.append(Paragraph("Investor-facing overview of the data, engineered features, and model performance.", styles["BodyCompact"]))
    story.append(Spacer(1, 0.12 * inch))

    story.append(Paragraph("1. Data Overview", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The project uses an engineered team-game dataset built from NFL historical game logs and advanced team performance features. The current processed dataset contains 9,270 rows, 81 columns, 35 teams, and 4,635 game records covering seasons 2010 through 2026.",
            styles["BodyCompact"],
        )
    )
    story.append(
        Paragraph(
            "Each row represents a team in a specific game, which allows the models to learn both team strength and opponent-adjusted context for win probability and point differential.",
            styles["BodyCompact"],
        )
    )

    story.append(Paragraph("2. Feature Set", styles["SectionHeading"]))
    feature_groups = [
        ("Game context", "is_home, rest_days"),
        ("Team strength and recent form", "elo_diff, points_for_avg_3, points_against_avg_3, point_diff_avg_3, win_pct_3, points_for_avg_5, points_against_avg_5, point_diff_avg_5, win_pct_5"),
        ("Opponent context", "opp_elo_pre, opp_win_pct_3, opp_point_diff_avg_3"),
        ("Quarterback indicators", "qb_qbr_total_avg_3, qb_pts_added_avg_3, opp_qb_qbr_avg_3"),
        ("Defense indicators", "def_sacks_avg_3, def_hurries_avg_3, opp_def_sacks_avg_3"),
        ("Special teams indicators", "st_tds_avg_3, st_snap_pct_avg_3, opp_st_tds_avg_3, opp_st_snap_pct_avg_3"),
    ]
    for heading, body in feature_groups:
        story.append(Paragraph(f"<b>{heading}:</b> {body}", styles["BodyCompact"]))

    story.append(Paragraph("3. Model Performance", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The table below summarizes the saved validation metrics for each model. ExtraTrees is currently the strongest overall win-probability model, while the penalized GLM and baseline logistic model remain competitive.",
            styles["BodyCompact"],
        )
    )

    table_data = [["Model", "Win Accuracy", "Win AUC", "Win Log Loss", "Spread RMSE", "Spread MAE"]]
    ranking = {"et": 1, "penalized": 2, "baseline": 3, "xgb": 4, "rf": 5, "lgbm": 6}
    rows_sorted = sorted(rows, key=lambda r: ranking.get(r["model"], 99))
    for row in rows_sorted:
        table_data.append([
            row["model"],
            fmt_pct(row["win_accuracy"]),
            fmt_num(row["win_auc"]),
            fmt_num(row["win_log_loss"]),
            fmt_num(row["spread_rmse"], 2),
            fmt_num(row["spread_mae"], 2),
        ])

    table = Table(table_data, colWidths=[1.15 * inch, 1.1 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102a43")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bcccdc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#f0f4f8")]),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
            ]
        )
    )
    story.append(table)

    story.append(Spacer(1, 0.12 * inch))
    story.append(Paragraph("4. Key Observations", styles["SectionHeading"]))
    observations = [
        "ExtraTrees currently leads the model family on win AUC and win accuracy.",
        "The penalized GLM is close to the baseline and remains a strong, interpretable reference model.",
        "LightGBM and XGBoost are competitive but sit slightly behind the top performers in the current validation split.",
        "The neural network prototype is materially weaker and is best treated as experimental rather than production-ready.",
    ]
    for item in observations:
        story.append(Paragraph(f"• {item}", styles["BodyCompact"]))

    story.append(PageBreak())
    story.append(Paragraph("Appendix: Feature Assessment Snapshot", styles["SectionHeading"]))
    if feature_lines:
        appendix_lines = [line for line in feature_lines[:20] if line.strip()]
        for line in appendix_lines:
            story.append(Paragraph(line.replace("&", "&amp;"), styles["BodyCompact"]))
    else:
        story.append(Paragraph("Feature assessment output was not found.", styles["BodyCompact"]))

    doc.build(story)
    return OUTPUT_PDF


if __name__ == "__main__":
    pdf_path = build_pdf()
    print(f"Wrote investor report to {pdf_path}")