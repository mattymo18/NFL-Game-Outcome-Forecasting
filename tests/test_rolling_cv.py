import numpy as np
import pandas as pd
import pytest

from src.rolling_cv import completed_seasons, generate_forward_folds

FEATURE_COLS = ["f1", "f2"]
TARGET_COLS = ["win", "point_diff"]


def _make_season(season: int, n_rows: int = 10, complete: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(season)
    df = pd.DataFrame(
        {
            "season": season,
            "week": (np.arange(n_rows) % 17) + 1,
            "f1": rng.normal(size=n_rows),
            "f2": rng.normal(size=n_rows),
            "win": rng.integers(0, 2, size=n_rows).astype(float),
            "point_diff": rng.normal(size=n_rows),
        }
    )
    if not complete:
        # Simulate an in-progress season: some games haven't been played yet.
        df.loc[df.index[-2:], ["win", "point_diff"]] = np.nan
    return df


def _make_multi_season_df(seasons: list[int], incomplete_last: bool = True) -> pd.DataFrame:
    frames = []
    for i, s in enumerate(seasons):
        is_last = i == len(seasons) - 1
        frames.append(_make_season(s, complete=not (incomplete_last and is_last)))
    return pd.concat(frames, ignore_index=True)


def test_completed_seasons_excludes_in_progress_season():
    df = _make_multi_season_df([2021, 2022, 2023], incomplete_last=True)
    finished = completed_seasons(df, TARGET_COLS)
    assert finished == [2021, 2022]


def test_generate_forward_folds_basic_expanding_window():
    seasons = [2020, 2021, 2022, 2023, 2024, 2025]
    df = _make_multi_season_df(seasons, incomplete_last=False)
    folds = generate_forward_folds(df, FEATURE_COLS, TARGET_COLS, min_train_seasons=3, max_folds=5)

    val_seasons = [f.season for f in folds]
    assert val_seasons == [2023, 2024, 2025]

    for fold in folds:
        assert fold.train["season"].max() < fold.season
        assert (fold.val["season"] == fold.season).all()


def test_generate_forward_folds_excludes_in_progress_season_from_validation():
    seasons = [2020, 2021, 2022, 2023, 2024, 2026]
    df = _make_multi_season_df(seasons, incomplete_last=True)
    folds = generate_forward_folds(df, FEATURE_COLS, TARGET_COLS, min_train_seasons=3, max_folds=5)

    val_seasons = [f.season for f in folds]
    assert 2026 not in val_seasons
    assert val_seasons == [2023, 2024]


def test_generate_forward_folds_respects_max_folds():
    seasons = list(range(2015, 2026))
    df = _make_multi_season_df(seasons, incomplete_last=False)
    folds = generate_forward_folds(df, FEATURE_COLS, TARGET_COLS, min_train_seasons=3, max_folds=2)
    assert len(folds) == 2
    assert [f.season for f in folds] == [2024, 2025]


def test_generate_forward_folds_raises_when_not_enough_seasons():
    seasons = [2023, 2024]
    df = _make_multi_season_df(seasons, incomplete_last=False)
    with pytest.raises(ValueError):
        generate_forward_folds(df, FEATURE_COLS, TARGET_COLS, min_train_seasons=3, max_folds=5)


def test_generate_forward_folds_drops_rows_with_missing_features():
    seasons = [2020, 2021, 2022, 2023]
    df = _make_multi_season_df(seasons, incomplete_last=False)
    df.loc[df.index[0], "f1"] = np.nan

    folds = generate_forward_folds(df, FEATURE_COLS, TARGET_COLS, min_train_seasons=3, max_folds=5)
    for fold in folds:
        combined = pd.concat([fold.train, fold.val])
        assert not combined["f1"].isna().any()
