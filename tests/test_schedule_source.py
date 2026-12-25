"""Offline fixture coverage for the upstream schedule-source replacement."""
from io import BytesIO

import pandas as pd
import pytest

from src import download_data, schedule_source


CSV = b"""game_id,season,game_type,week,gameday,weekday,gametime,home_team,away_team,home_score,away_score,spread_line,home_moneyline,away_moneyline,extra
2025_01_A_B,2025,REG,1,2025-09-07,Sunday,13:00,B,A,24,17,3,-125,110,keep
2026_16_C_D,2026,REG,16,2026-12-24,Thursday,20:15,D,C,,,2.5,-140,120,keep
2026_16_E_F,2026,REG,16,2026-12-25,Friday,16:30,F,E,21,28,-3,125,-145,keep
2027_01_G_H,2027,REG,1,2027-09-12,Sunday,13:00,H,G,,,,,,keep
"""


def fake_response(monkeypatch, content=CSV):
    requests = []

    def fetch(request, *, timeout, context):
        requests.append(request.full_url)
        assert timeout == 30
        assert context.check_hostname
        return BytesIO(content)

    monkeypatch.setattr(schedule_source, "urlopen", fetch)
    return requests


def test_schedule_uses_official_https_preserves_schema_and_season_filter(monkeypatch):
    requests = fake_response(monkeypatch)
    result = schedule_source.load_schedules([2026])

    assert requests == [schedule_source.SCHEDULE_URL]
    assert schedule_source.SCHEDULE_URL.startswith("https://raw.githubusercontent.com/nflverse/nfldata/")
    assert list(result.columns) == list(pd.read_csv(BytesIO(CSV)).columns)
    assert result.index.tolist() == [1, 2]
    assert result["game_id"].tolist() == ["2026_16_C_D", "2026_16_E_F"]
    assert pd.isna(result.iloc[0]["home_score"])
    assert result.iloc[1]["home_score"] == 21
    assert result.iloc[0]["home_moneyline"] == -140
    assert result["extra"].tolist() == ["keep", "keep"]


def test_schedule_accepts_range_and_unavailable_season(monkeypatch):
    fake_response(monkeypatch)
    assert len(schedule_source.load_schedules(range(2025, 2027))) == 3
    with pytest.raises(ValueError, match="missing requested seasons"):
        schedule_source.load_schedules([2028])


@pytest.mark.parametrize("years", [[], [1998], "2026"])
def test_invalid_season_input_is_rejected_before_network(monkeypatch, years):
    requests = fake_response(monkeypatch)
    with pytest.raises(ValueError):
        schedule_source.load_schedules(years)
    assert not requests


def test_invalid_provider_schema_fails_clearly(monkeypatch):
    fake_response(monkeypatch, b"season,week\n2026,16\n")
    with pytest.raises(ValueError, match="missing required columns"):
        schedule_source.load_schedules([2026])


def test_pipeline_schedule_ingestion_uses_shared_loader(monkeypatch):
    expected = pd.DataFrame({"season": [2026]})
    calls = []

    def load(years):
        calls.append(years)
        return expected

    monkeypatch.setattr(download_data, "START_SEASON", 2025)
    monkeypatch.setattr(download_data, "END_SEASON", 2026)
    monkeypatch.setattr(download_data, "load_schedules", load)
    assert download_data.download_games() is expected
    assert calls == [[2025, 2026]]
