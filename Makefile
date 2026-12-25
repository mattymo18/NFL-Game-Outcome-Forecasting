VENV ?= .venv
PYTHON_BOOTSTRAP ?= python3.12
PYTHON := $(VENV)/bin/python3
PIP := $(PYTHON) -m pip
REQ := requirements.txt

.PHONY: all install venv requirements run predict weekly_report backtest tests assess clean help \
	score_predictions elo_leaderboard travel_distance ensemble_weights

all: install

help:
	@echo "Usage: make <target>"
	@echo "Targets:"
	@echo "  install        Create the virtualenv and install dependencies"
	@echo "  venv           Create or verify a Python 3.12 virtual environment"
	@echo "  requirements   Freeze current venv packages to requirements.txt"
	@echo "  run            Run the full pipeline: download, build, features, train"
	@echo "  predict        Run weekly predictions (use season and week variables)"
	@echo "  weekly_report  Generate the client-facing weekly betting PDF (use season and week variables; optional bankroll, max_bet_pct, min_win_prob)"
	@echo "  backtest       Run the backtest script"
	@echo "  assess         Run feature assessment"
	@echo "  prototype      Run neural network prototype"
	@echo "  calibrate      Run probability calibration analysis"
	@echo "  report         Generate investor PDF summary"
	@echo "  validate       Validate the processed dataset against the data contract"
	@echo "  benchmark      Run rolling time-series CV benchmark across all models"
	@echo "  train_lgbm     Train LightGBM baseline models"
	@echo "  train_xgb      Train XGBoost baseline models"
	@echo "  train_rf       Train RandomForest and ExtraTrees baseline models"
	@echo "  train_penalized Train penalized GLM baseline models"
	@echo "  train_all      Train all new baseline models"
	@echo "  compare_models Compare saved model metrics"
	@echo "  score_predictions Score weekly moneyline predictions vs actual results (use season variable)"
	@echo "  elo_leaderboard   Print current ELO rankings for all teams (use season variable)"
	@echo "  travel_distance   Run the travel-distance feature statistical analysis"
	@echo "  ensemble_weights  Backtest online gradient-learned ensemble blend weights (use season variable; optional lr, epochs_per_week)"
	@echo "  tests          Run the project test suite"
	@echo "  clean          Remove Python cache files"

venv:
	@if [ ! -e "$(VENV)" ]; then \
	  "$(PYTHON_BOOTSTRAP)" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { \
	    echo "Python 3.12 is required. Install it or set PYTHON_BOOTSTRAP=/path/to/python3.12."; exit 1; }; \
	  "$(PYTHON_BOOTSTRAP)" -m venv "$(VENV)" || exit 1; \
	fi
	@if [ ! -x "$(PYTHON)" ] || ! "$(PYTHON)" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then \
	  echo "Existing $(VENV) is not a working Python 3.12 environment."; \
	  echo "Keep it intact: use make install VENV=.venv312 or archive it before creating a new one."; \
	  exit 1; \
	fi

install: venv
	$(PIP) install -r $(REQ)

requirements:
	$(PIP) freeze | sort > $(REQ)

run: install
	$(PYTHON) main.py

predict: install
	if [ -z "$(season)" ] || [ -z "$(week)" ]; then \
	  echo "Please provide season and week: make predict season=2025 week=1"; exit 1; \
	fi
	$(PYTHON) scripts/predict_weekly.py --season $(season) --week $(week)

weekly_report: install
	if [ -z "$(season)" ] || [ -z "$(week)" ]; then \
	  echo "Please provide season and week: make weekly_report season=2025 week=1"; exit 1; \
	fi
	$(PYTHON) scripts/generate_weekly_report.py --season $(season) --week $(week) \
	  $(if $(bankroll),--bankroll $(bankroll),) \
	  $(if $(max_bet_pct),--max-bet-pct $(max_bet_pct),) \
	  $(if $(min_win_prob),--min-win-prob $(min_win_prob),)

backtest: install
	$(PYTHON) scripts/backtest.py

assess: install
	$(PYTHON) scripts/assess_features.py

prototype: install
	$(PYTHON) scripts/prototype_nn.py

calibrate: install
	$(PYTHON) scripts/calibrate_models.py

report: install
	$(PYTHON) scripts/generate_investor_report.py

validate: install
	$(PYTHON) scripts/validate_dataset.py

benchmark: install
	$(PYTHON) scripts/run_benchmark.py

train_lgbm: install
	$(PYTHON) scripts/train_lightgbm.py

train_rf: install
	$(PYTHON) scripts/train_rf.py

train_xgb: install
	$(PYTHON) scripts/train_xgboost.py

train_penalized: install
	$(PYTHON) scripts/train_penalized.py

train_all: train_lgbm train_xgb train_rf train_penalized

compare_models: install
	$(PYTHON) scripts/compare_models.py

score_predictions: install
	if [ -z "$(season)" ]; then \
	  echo "Please provide season: make score_predictions season=2026"; exit 1; \
	fi
	$(PYTHON) scripts/score_predictions.py --season $(season)

elo_leaderboard: install
	if [ -z "$(season)" ]; then \
	  echo "Please provide season: make elo_leaderboard season=2026"; exit 1; \
	fi
	$(PYTHON) scripts/elo_leaderboard.py --season $(season)

travel_distance: install
	$(PYTHON) scripts/analyze_travel_distance.py

ensemble_weights: install
	if [ -z "$(season)" ]; then \
	  echo "Please provide season: make ensemble_weights season=2026"; exit 1; \
	fi
	$(PYTHON) scripts/online_ensemble_weights.py --season $(season) \
	  $(if $(lr),--lr $(lr),) \
	  $(if $(epochs_per_week),--epochs-per-week $(epochs_per_week),)

tests: install
	$(PYTHON) -m pytest -q tests

clean:
	find . -name "*.pyc" -o -name "*.pyo" -o -name "__pycache__" | xargs rm -rf
