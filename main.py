"""
Project entry point.

Run this file to execute the pipeline.
"""

from src.download_data import run as download_run
from src.build_team_games import run as build_team_run
from src.build_features import run as build_features_run
from src.train_model import run as train_model_run


def main():

    print("Downloading data...")
    download_run()

    print("Building team-game table...")
    build_team_run()

    print("Building features...")
    build_features_run()

    print("Training models...")
    train_model_run()


if __name__ == "__main__":
    main()
