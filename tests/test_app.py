"""Run every page the way a browser would and fail on any error."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from backtests import load_backtests, simulated
from streamlit.testing.v1 import AppTest
from tables import load_tables

from hoopothesis.config import UPCOMING_SEASON, data_dir
from hoopothesis.data import store
from hoopothesis.forecast import make_forecast
from hoopothesis.models import MODELS, PREFERRED

APP = Path(__file__).parents[1] / "app"
VIEWS = sorted(path.name for path in (APP / "views").glob("*.py"))


def open_page(view: str) -> AppTest:
    page = AppTest.from_file(str(APP / "main.py"), default_timeout=60).run()
    return page.switch_page(f"views/{view}").run()


def test_first_run_without_data_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path))
    monkeypatch.setenv("HOOPOTHESIS_PUBLISHED", str(tmp_path / "published"))
    page = AppTest.from_file(str(APP / "main.py"), default_timeout=60).run()
    assert not page.exception
    assert page.title[0].value == "No data yet"
    assert page.code[0].value == "uv run hoopothesis refresh"


@pytest.mark.realdata
@pytest.mark.parametrize("view", VIEWS)
def test_page_opens_online(tables, view, tmp_path, monkeypatch):
    """An online host has no `data` folder, only the tables published in the repository."""
    source = data_dir().resolve()
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path / "missing"))
    monkeypatch.setenv("HOOPOTHESIS_PUBLISHED", str(tmp_path / "published"))
    if (source / "clean").exists():
        store.publish(source)
    else:
        monkeypatch.delenv("HOOPOTHESIS_PUBLISHED")
    page = open_page(view)
    assert not page.exception
    assert page.title[0].value != "No data yet"


@pytest.mark.realdata
def test_no_page_changes_the_tables_that_visitors_share(tables):
    for view in VIEWS:
        assert not open_page(view).exception
    for name, table in load_tables().items():
        pd.testing.assert_frame_equal(table, tables[name])


def test_the_package_is_found_even_if_it_is_not_installed():
    """Online hosts may only install the dependencies."""
    code = (
        "import sys; sys.path = [p for p in sys.path if not p.endswith('src')]; "
        f"sys.path.insert(0, {str(APP)!r}); import find_package, hoopothesis"
    )
    without = "sys.path = [p for p in sys.path if not p.endswith('src')]; import hoopothesis"
    assert subprocess.run([sys.executable, "-c", f"import sys; {without}"]).returncode != 0
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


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
@pytest.mark.parametrize("season", [2027, 2026, 2006])
def test_matchup_lists_the_players_behind_a_rating(tables, season):
    page = open_page("matchup.py")
    page.selectbox[0].set_value(season).run()
    assert not page.exception
    home, away = (frame.value for frame in page.dataframe[:2])
    for team in (home, away):
        assert team["player"].notna().all()
        assert 5 <= len(team) <= 12
        assert team["minutes"].sum() == pytest.approx(200, abs=20)
    # The other models don't follow players, so they have nothing to list.
    page.selectbox[1].set_value("Elo").run()
    assert not page.exception
    assert "The players behind it" not in [heading.value for heading in page.subheader]


@pytest.mark.realdata
@pytest.mark.parametrize("name", MODELS)
def test_model_lab_for_every_model(tables, name):
    page = open_page("model_lab.py")
    for box in range(2):
        page = page.selectbox[box].set_value(name).run()
        assert not page.exception


@pytest.mark.realdata
def test_backtests_rerun_when_a_score_is_corrected(tables, tmp_path, monkeypatch):
    (tmp_path / "clean").mkdir()
    for name, table in tables.items():
        table.to_parquet(tmp_path / "clean" / f"{name}.parquet", index=False)
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path))
    before = load_backtests()[1]["Efficiency"].final.strength.copy()

    # The same games on the same dates, with one corrected result.
    games = tables["games"].copy()
    last = games[games["season"].eq(2026) & games["phase"].eq("regular")].index[-1]
    games.loc[last, ["home_score", "away_score"]] = [150, 50]
    path = tmp_path / "clean" / "games.parquet"
    games.to_parquet(path, index=False)
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))
    assert not np.allclose(load_backtests()[1]["Efficiency"].final.strength, before)


@pytest.mark.realdata
@pytest.mark.parametrize("season", [2027, 2026, 2020, 2016])
def test_simulator_opens_for_every_kind_of_season(tables, season):
    page = open_page("simulator.py")
    page.selectbox(key="season").set_value(season).run()
    assert not page.exception


@pytest.mark.realdata
def test_simulator_replays_a_season_to_its_real_end(tables):
    page = open_page("simulator.py")
    page.selectbox(key="season").set_value(2026).run()
    last = tables["games"].query("season == 2026")["date"].max()
    page.select_slider(key="date-2026").set_value(last).run()
    assert not page.exception
    # Only game 7 of the Finals is left, so two teams still have a chance.
    assert (page.dataframe[0].value["title"] > 0).sum() == 2


@pytest.mark.realdata
def test_simulator_what_if_controls(tables):
    page = open_page("simulator.py")
    unchanged = page.dataframe[0].value
    assert "title_change" not in unchanged

    page.multiselect(key="teams-2027").set_value(["dream"]).run()
    assert not page.exception
    changed = page.dataframe[0].value
    # Three points worse per game, by default.
    assert changed.loc["dream", "title_change"] < -3
    assert changed.loc["dream", "playoffs_change"] < -3
    assert changed["title_change"].sum() == pytest.approx(0, abs=0.01)

    page.multiselect(key="teams-2027").set_value([])
    page.slider(key="sensitivity").set_value(2.0).run()
    assert not page.exception
    locked = page.multiselect(key="locked-2027-None")
    both = [label for label in locked.options if label.endswith("May 7")][:2]
    locked.set_value(both).run()
    assert not page.exception
    assert page.warning


@pytest.mark.realdata
def test_the_simulator_page_and_the_saved_forecast_agree(tables):
    forecast = make_forecast(**tables, season=UPCOMING_SEASON)
    page = simulated(UPCOMING_SEASON, None, PREFERRED.name, forecast.about["simulated_seasons"])
    odds = page.odds().set_index("team").loc[forecast.teams["team"]]
    for column in ("wins", "playoffs", "finals", "title"):
        assert forecast.teams[column].to_numpy() == pytest.approx(odds[column], abs=1e-4)
