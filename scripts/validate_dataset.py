"""CLI entry point to validate the processed feature dataset against the data contract.

Run this before training or benchmarking to fail fast on data quality issues:

    .venv/bin/python3 scripts/validate_dataset.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd

from src.config import PROCESSED_DATA_DIR, FEATURES_FILENAME
from src.data_contract import validate_dataset


def main() -> None:
    df = pd.read_parquet(PROCESSED_DATA_DIR / FEATURES_FILENAME)
    report = validate_dataset(df)

    print(f"Validated {len(df)} rows across {df['season'].nunique()} seasons.")
    for w in report.warnings:
        print(f"WARNING: {w}")

    if not report.is_valid:
        for e in report.errors:
            print(f"ERROR: {e}")
        raise SystemExit(1)

    print("Dataset passed all schema and quality checks.")


if __name__ == "__main__":
    main()
