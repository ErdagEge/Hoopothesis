"""Run every page the way a browser would and fail on any error."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app"
VIEWS = sorted(path.name for path in (APP / "views").glob("*.py"))


def open_page(view: str) -> AppTest:
    page = AppTest.from_file(str(APP / "main.py"), default_timeout=60).run()
    return page.switch_page(f"views/{view}").run()


def test_first_run_without_data_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path))
    page = AppTest.from_file(str(APP / "main.py"), default_timeout=60).run()
    assert not page.exception
    assert page.title[0].value == "No data yet"
    assert page.code[0].value == "uv run hoopothesis refresh"


@pytest.mark.realdata
@pytest.mark.parametrize("view", VIEWS)
def test_page_opens(tables, view):
    assert not open_page(view).exception


@pytest.mark.realdata
@pytest.mark.parametrize("season", [2003, 2018, 2020, 2026])
@pytest.mark.parametrize("phase", ["Regular season", "Playoffs"])
def test_team_ratings_for_unusual_seasons(tables, season, phase):
    page = open_page("teams.py")
    page.selectbox[0].set_value(season)
    page.segmented_control[0].set_value(phase)
    assert not page.run().exception


@pytest.mark.realdata
@pytest.mark.parametrize("seasons", [(2003, 2026), (2020, 2020), (2021, 2021), (2026, 2026)])
@pytest.mark.parametrize("phase", ["Regular season", "Playoffs"])
def test_trends_for_unusual_ranges(tables, seasons, phase):
    page = open_page("trends.py")
    page.slider[0].set_value(seasons)
    page.segmented_control[0].set_value(phase)
    assert not page.run().exception


@pytest.mark.realdata
def test_every_franchise_has_a_history(tables):
    page = open_page("franchises.py")
    assert len(page.selectbox[0].options) == tables["teams"]["franchise_id"].nunique()
    for option in page.selectbox[0].options:
        assert not page.selectbox[0].set_value(option).run().exception


@pytest.mark.realdata
def test_standings_for_every_season(tables):
    page = open_page("standings.py")
    for season in page.selectbox[0].options:
        page = page.selectbox[0].set_value(int(season)).run()
        assert not page.exception


@pytest.mark.realdata
@pytest.mark.parametrize("season", [2027, 2026, 2020, 2006])
def test_matchup_probabilities_add_up(tables, season):
    page = open_page("matchup.py")
    page.selectbox[0].set_value(season).run()
    assert not page.exception
    home, away = (int(tile.value.rstrip("%")) for tile in page.metric[:2])
    assert home + away in (99, 100, 101)  # rounding
    page.toggle[0].set_value(True).run()
    assert not page.exception
    assert int(page.metric[0].value.rstrip("%")) <= home


@pytest.mark.realdata
def test_model_lab_for_every_model_and_period(tables):
    page = open_page("model_lab.py")
    reference, closer = page.selectbox
    for name in reference.options:
        page = page.selectbox[0].set_value(name).run()
        page = page.selectbox[1].set_value(name).run()
        assert not page.exception
