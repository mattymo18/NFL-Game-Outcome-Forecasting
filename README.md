# NFL Game Outcome Forecasting

> A Python research project for forecasting NFL game outcomes and point differentials, evaluating predictions against historical results, and producing reproducible weekly analytics reports.

This project combines data engineering, statistical modeling, machine learning, and automated reporting. It compares interpretable baselines with tree-based models and chronological validation. It is an analytical research demonstration, not a guarantee of future performance or an instruction to place wagers.

## At a glance

| Component | Approach |
|---|---|
| Data | NFL schedules, weekly player stats, QBR, PFR passing, snap counts, injuries, and player-ID crosswalk |
| Scope | Seasons from 2010 through the current season, subject to each upstream source's coverage |
| Forecast targets | Win probability and point differential |
| Features | 32 selected model inputs, including pregame Elo, trailing team performance, rest, quarterback availability and opponent indicators |
| Evaluation | Expanding-window, season-based validation |
| Outputs | Prediction CSVs, benchmark metrics, and weekly PDF reports |

The feature pipeline includes quarterback availability and injuries, prior snap-share and starter stability, career QBR relative to replacement, pass pressure, special teams, and opponent indicators. The team-game dataset represents each game as two records, one from each team's perspective.

## Architecture

```mermaid
flowchart LR
    A["NFL data sources"] --> B["Raw Parquet snapshots"]
    B --> C["Team-game table"]
    C --> D["Feature engineering"]
    D --> E["Training & chronological benchmark"]
    E --> F["Saved model artifacts"]
    D --> G["Weekly inference"]
    F --> G
    A --> G
    G --> H["Prediction CSVs"]
    H --> I["Weekly PDF report"]
    B --> I
```

The project entry point, `main.py`, handles ingestion, table construction, feature engineering and baseline model training. Additional model families, validation, research experiments and reporting are exposed through scripts and the Makefile.

## Quick start

### 1. Clone the repository

This repository is public: anyone can review and clone the source. Authentication is required only when making changes to a GitHub repository.

```bash
git clone https://github.com/mattymo18/NFL-Game-Outcome-Forecasting.git
cd NFL-Game-Outcome-Forecasting
```

### 2. Install dependencies and build the pipeline

**Prerequisites:** Python, GNU Make, internet access for source data, and dependencies in `requirements.txt`. The existing local environment was exercised on Python 3.14.5; other versions and clean-install reproducibility have not yet been verified. Dependencies are not fully pinned. LightGBM/XGBoost may require additional system libraries (such as `libomp` on macOS).

> **Data availability:** schedule ingestion and weekly prediction now use the official [NFLverse schedule CSV](https://github.com/nflverse/nfldata/blob/master/data/games.csv) over HTTPS, replacing the obsolete `nfl_data_py.import_schedules` endpoint. The replacement was verified against the existing 46-column schedule cache. **Full clean rebuild still has a separate upstream blocker:** the legacy weekly player-stat parquet URLs returned HTTP 404 for 2025 and 2026, while NFLverse's newer weekly player-stat asset exists. Its input schema/coverage must be adapted and validated before the full pipeline can reliably rebuild. Other provider URLs checked on December 24, 2026 responded to lightweight availability probes; their full datasets and schemas were not revalidated.

```bash
make install     # create/update the local virtual environment
make run         # ingest data, build features, train the baseline
make validate    # check the processed dataset contract
make train_all   # train the additional model families needed for the ensemble
make benchmark   # optional: rolling time-series validation
make tests       # run the test suite
```

The repository contains source code only. The training pipeline must successfully complete before running inference on a clean clone. Run the baseline first, then train the additional model families before generating the six-family weekly report. Do not expect pre-trained models or historical data to be present in a fresh clone.

Most Makefile targets depend on `install`, so they may refresh the local virtual environment. An already configured environment can run the corresponding Python script directly.

**Test snapshot (December 24, 2026):** 29 tests passed, including the schedule source replacement and offline fixture tests. Updated the weekly prediction fixtures to match the current input schemas, isolate auxiliary data sources, and cover exclusion of completed games. The production model logic is unchanged.

## Models and evaluation

| Model family | Classification (win) | Regression (margin) |
|---|---|---|
| Baseline | Logistic regression | Gradient boosting |
| RandomForest | RandomForest classifier | RandomForest regressor |
| ExtraTrees | ExtraTrees classifier | ExtraTrees regressor |
| Penalized GLM | Elastic-net logistic regression | Elastic Net |
| XGBoost | XGBoost classifier | XGBoost regressor |
| LightGBM | LightGBM classifier | LightGBM regressor |

The rolling benchmark trains fresh estimators on earlier seasons, using up to five completed seasons as validation windows. Reported classification metrics include accuracy, ROC AUC, log loss, and Brier score; margin models are compared using RMSE and MAE. See generated `results/leaderboard.csv` and `results/leaderboard_summary.csv` after a successful run.

Experiments record configuration, feature selection, a dataset-shape fingerprint (not a full content hash), and fold metadata. Neural network prototypes, ablation, travel-distance analysis, calibration, and online ensemble weighting are exploratory.

## Weekly forecasting and reporting

### 3. Generate predictions and reports

After the data and required model artifacts have been generated, run:

```bash
make predict season=2026 week=16
make weekly_report season=2026 week=16
make score_predictions season=2026
```

The prediction workflow loads saved models and the latest completed team profiles, excludes games with final scores, and attempts to incorporate current-week quarterback injury information. The standalone output prefers ExtraTrees when available (otherwise the baseline/fallback model). The PDF report blends six model families with equal weight, using the saved predictions to summarize projected winners and margins.

When both sides' market odds are available, no-vig implied probabilities are derived by normalizing the moneyline probabilities; the report also compares the model's projected spread against the recorded market spread. Any confidence-based stake sizing in the existing report is hypothetical, is not optimized for expected returns, and does not place bets.

Example optional report parameters:

```bash
make weekly_report season=2026 week=16 bankroll=1000 max_bet_pct=0.05 min_win_prob=0.50
```

| Artifact | Description |
|---|---|
| `predictions/weekly_<season>_week_<week>.csv` | Primary weekly predictions |
| `predictions/weekly_<season>_week_<week>_multi.csv` | Model-family predictions |
| `predictions/weekly_<season>_week_<week>_comparison.csv` | Price/model comparison |
| `predictions/weekly_<season>_week_<week>_report.pdf` | Weekly PDF summary |
| `results/prediction_record_<season>.csv` | Recorded predictions scored against available results |

The weekly PDF consumes existing prediction CSVs and a schedule snapshot; generating a report does not by itself refresh model features or retrain models. Preserve the input and report timestamps for each weekly run.

## Repository structure

```text
NFL-Game-Outcome-Forecasting/
├── main.py          # baseline pipeline orchestration
├── Makefile         # convenience entry points
├── requirements.txt # Python dependencies
├── src/             # data ingestion, features, training, inference, validation
├── scripts/         # benchmarks, model families, utilities, and reporting
├── tests/           # automated tests
├── .gitignore
└── README.md
```

Generated `data/`, `models/`, `predictions/`, `results/`, and temporary model or prediction artifacts are intentionally excluded from Git. Rebuild those artifacts where upstream datasets are available. Review upstream licensing before redistributing data.

## Limitations and next steps

- The historical feature pipeline requires a stricter point-in-time audit. Career QBR aggregates use the loaded dataset; early-season imputation has a full-data fallback; and rolling lag construction needs a team-isolated shift review.
- Weekly inference uses the latest completed profiles rather than date-stamped historical snapshots. Preserve contemporaneous prediction files for honest out-of-sample evaluation.
- Upstream data can be stale or revised, and market-odds and injury-report coverage vary. The old schedule endpoint has been replaced; the separate legacy weekly player-stat endpoint needs migration, and dependencies should be pinned for reproducibility.
- Probability calibration is not equivalent to demonstrated positive betting returns. Performance depends on the availability, timing, and integrity of input data.
- Further work: fix point-in-time feature construction, add deterministic data snapshots, validate source fallbacks, pin dependencies, and automate tests.

---

**Matt Johnson** · Data Science & Statistical Modeling
