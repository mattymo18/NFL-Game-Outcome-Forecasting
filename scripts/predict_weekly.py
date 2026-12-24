from pathlib import Path
import sys
import argparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict_weekly import run as predict_weekly_run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run weekly NFL predictions using the trained model."
    )
    parser.add_argument(
        "--season",
        type=int,
        required=True,
        help="Season year to predict (e.g. 2025).",
    )
    parser.add_argument(
        "--week",
        type=int,
        required=True,
        help="Week number to predict (e.g. 1).",
    )

    args = parser.parse_args()
    predictions = predict_weekly_run(args.season, args.week)

    print("\nWeekly predictions")
    print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
