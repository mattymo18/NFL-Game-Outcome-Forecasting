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

**Prerequisites:** Python 3.12 (the tested CI runtime), GNU Make, internet access for source data, and the direct dependency versions pinned in `requirements.txt`. Transitive dependencies are resolved by pip; this is not a fully locked cross-platform environment. LightGBM/XGBoost may require additional system libraries (such as `libomp` on macOS). The Makefile creates environments with `python3.12` and rejects an incompatible existing environment without modifying or deleting it. If your existing `.venv` uses another Python version, run `make install VENV=.venv312` and pass the same `VENV=.venv312` to later Make commands. You can specify a Python 3.12 executable with `PYTHON_BOOTSTRAP=/path/to/python3.12`.

**Data sources:** official [NFLverse schedule CSV](https://github.com/nflverse/nfldata/blob/master/data/games.csv) and [NFLverse public data release Parquets](https://github.com/nflverse/nflverse-data/releases) for weekly player stats, advanced PFR passing, snap counts, injuries, ESPN QBR, and the player crosswalk. The maintained weekly player assets use `team`; ingestion adapts it to the existing `recent_team` field and maps modern franchise labels to historical schedule codes only before the Raiders (2020), Rams (2016) and Chargers (2017) relocations. Historical completed team-game joins must be present in player stats or the refresh fails. The QBR adapter uses canonical NFLverse game weeks rather than ESPN's resetting postseason week number. The source schemas and requested season coverage are validated. PFR starts in 2018 and snap data in 2013 (the official 2012 snap asset was empty). The default final season follows the NFL season calendar, not January 1.

All source downloads and Parquet serialization must succeed before replacing the existing raw snapshots. `data/raw/source_manifest.json` records the refresh UTC time, season/row/week coverage and hashes of the generated local Parquet files. It stays out of Git along with the files it describes. The official assets are mutable; retain dated manifests and snapshots privately if exact historical reproducibility matters. A failure stops the refresh instead of silently dropping a season, and a multi-file promotion is not power-loss atomic. The manifest warns if a source’s last reported week precedes the latest week with completed games. It does not certify every game or player row, and current-week publication delays are expected. Check source status before interpreting current predictions.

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

### Automated quality gates

`.github/workflows/quality-gates.yml` runs on PRs, branch pushes and manual dispatch. The stable `nfl-quality-gates` check installs the pinned direct dependencies in Python 3.12, checks their consistency, compiles the source, and runs the offline unit/integration suite. The tests use synthetic inputs and temporary directories, forbid network calls, and run the real `main.py` pipeline entry point through feature validation and small test-model fits. No external datasets or trained model files are required in CI. The GitHub workflow is not a data freshness monitor; live provider health still needs the separate actual refresh.

After verifying a successful run, repository administrators can require `nfl-quality-gates` in a branch protection rule/ruleset for `main` and require recent successful checks before merge. The workflow file alone does not enforce branch protection.

To run the same checks locally from a fresh Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m compileall -q main.py src scripts tests
python -m pytest -q tests
```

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

- The quality-gate update corrects cross-team rolling leakage, missing scores mislabeled as losses, QBR postseason week alignment, QBR replacement calculations restricted to prior weeks, and the global cold-start imputation fallback. Use a fresh checkout (or archive the previous generated directories privately first) and retrain every model family before comparing metrics or making new forecasts. Existing pickles do not encode the changed feature semantics and must not be mixed with the new feature pipeline; this is not a proven accuracy improvement. QBR source row composition and player-stat coverage differ from the retired provider. Cold-start feature rows with no historical baseline remain missing and are excluded from training. Same-week injury reports and historical revisions still need a true point-in-time snapshot audit.
- Weekly inference now restricts historical profiles to weeks preceding the target week, but still copies pregame rolling/Elo features from the most recently completed row rather than rebuilding a feature profile using that game’s result. Injury reports and source revisions are not frozen as of the original kickoff. A shared point-in-time training/inference feature builder and a retrained, chronology-safe holdout evaluation are the next model research priorities.
- Upstream data can be stale or revised, and market-odds and injury-report coverage vary. Season/schema checks and the source manifest detect missing files and whole seasons, not every player or partially absent week.
- Probability calibration is not equivalent to demonstrated positive betting returns. Performance depends on the availability, timing, and integrity of input data.
- Further work: shared as-of feature construction, timestamped injury/odds snapshots, full dependency lock, validation of week-level source completeness, model calibration and honest forward-fold baseline comparisons.

---

**Matt Johnson** · Data Science & Statistical Modeling
