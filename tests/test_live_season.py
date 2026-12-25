"""Rehearse the middle of the upcoming season, from ESPN's files to the finished pages."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hoopothesis import cli
from hoopothesis.config import UPCOMING_SEASON, data_dir
from hoopothesis.data import archive, store, validate
from hoopothesis.data.download import latest_files
from hoopothesis.data.sources import SCHEDULES, TEAM_BOXES, UPCOMING_SCHEDULE
from hoopothesis.evaluate.backtest import prepare

from .test_app import VIEWS, open_page

pytestmark = pytest.mark.realdata

TODAY = pd.Timestamp("2027-07-15")


def finish(event: dict, rng: np.random.Generator) -> None:
    event["status"]["type"] |= {"name": "STATUS_FINAL", "completed": True}
    event["status"]["period"] = 4
    home, away = rng.choice(np.arange(60, 110), 2, replace=False)
    for team in event["competitions"][0]["competitors"]:
        team["score"] = str(home if team["homeAway"] == "home" else away)


def undecided(event: dict) -> dict:
    """A playoff game whose teams aren't known yet, as ESPN lists them."""
    event = json.loads(json.dumps(event))
    event["id"], event["season"]["type"] = "1", 3
    for number, team in enumerate(event["competitions"][0]["competitors"], 1):
        team["team"] = {"id": str(-number), "displayName": "TBD"}
    return event


@pytest.fixture(scope="module")
def midseason(tmp_path_factory, tables):
    """A data folder in which games before today are over, and so is one of today's."""
    root, real = tmp_path_factory.mktemp("live"), data_dir().resolve() / "raw"
    (root / "raw").mkdir()
    for dataset in (SCHEDULES, TEAM_BOXES):
        (root / "raw" / dataset.name).symlink_to(real / dataset.name)
    rng = np.random.default_rng(0)
    today = []
    for path in latest_files(real, UPCOMING_SCHEDULE, date(2027, 4, 1)):
        payload = json.loads(path.read_text())
        for event in payload["events"]:
            tipoff = pd.Timestamp(event["date"]).tz_convert("America/New_York").tz_localize(None)
            if tipoff.normalize() < TODAY:
                finish(event, rng)
            elif tipoff.normalize() == TODAY:
                today.append(event)
        month = path.parent.name
        if month == "202707":
            finish(today[0], rng)
            # Postponed, and without a new date yet.
            payload["events"][-1]["status"]["type"]["name"] = "STATUS_POSTPONED"
        if month == "202709":
            payload["events"].append(undecided(payload["events"][-1]))
        target = root / "raw" / UPCOMING_SCHEDULE.name / month / f"{TODAY:%Y-%m-%d}.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(payload))
    assert len(today) > 1
    store.build(root)
    return root


@pytest.fixture
def live(midseason, tmp_path, monkeypatch):
    """Point the project at the rehearsal, with an empty forecast folder."""
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(midseason))
    monkeypatch.setenv("HOOPOTHESIS_FORECASTS", str(tmp_path))
    return tmp_path


def on(monkeypatch, day: pd.Timestamp) -> None:
    """Set the clock to the evening of a day in New York, when UTC is already on the next."""
    evening = (day + pd.Timedelta(hours=21)).tz_localize("America/New_York")
    monkeypatch.setattr(cli, "_now", lambda: evening.tz_convert("UTC"))


def test_postponed_and_undecided_games_wait_their_turn(midseason):
    games = store.load("games", midseason).query("season == @UPCOMING_SEASON")
    assert len(games) == 374
    assert set(games["phase"]) == {"regular"}
    with pytest.raises(validate.DataError, match="374 regular-season games, expected 375"):
        validate.check_games(games)


def test_dates_on_offer_stop_at_the_next_game_day(midseason):
    log = prepare(**{name: store.load(name, midseason) for name in store.TABLES})
    dates = [day.date for day in log.days if day.season == UPCOMING_SEASON]
    assert log.mornings(UPCOMING_SEASON) == dates[: dates.index(TODAY) + 2]
    assert log.mornings(2026)[-1] == log.games.query("season == 2026")["date"].max()


def test_daily_forecasts_build_up_and_are_never_replaced(live, midseason, monkeypatch, capsys):
    on(monkeypatch, TODAY)
    cli.main(["daily", "--no-download"])
    about, tables = archive.load(live, UPCOMING_SEASON, TODAY)
    games = store.load("games", midseason).query("season == @UPCOMING_SEASON")
    played = games["home_win"].notna()
    assert about["made_at"] == "2027-07-16T01:00:00Z"
    assert about["games_played"] == played.sum()
    assert about["results_through"] == "2027-07-15"
    assert set(tables["games"]["game_id"]) == set(games.loc[~played, "game_id"])

    saved = {path: path.read_bytes() for path in live.rglob("*.*") if path.is_file()}
    cli.main(["daily", "--no-download"])
    assert "already saved" in capsys.readouterr().out
    on(monkeypatch, TODAY + pd.Timedelta(days=1))
    cli.main(["daily", "--no-download"])
    assert "Nothing has changed since the forecast of 2027-07-15" in capsys.readouterr().out
    assert saved == {path: path.read_bytes() for path in live.rglob("*.*") if path.is_file()}


@pytest.mark.parametrize("view", VIEWS)
def test_every_page_opens_in_the_middle_of_a_season(live, view):
    assert not open_page(view).exception


def test_the_forecast_page_scores_saved_forecasts(live, midseason, monkeypatch):
    # A forecast from before the season, and one from today.
    tables = {name: store.load(name, midseason) for name in store.TABLES}
    before = cli.make_forecast(**tables, season=UPCOMING_SEASON, as_of=pd.Timestamp("2027-05-01"))
    archive.save(
        live,
        UPCOMING_SEASON,
        pd.Timestamp("2027-05-01"),
        {"made_at": "2027-05-01T12:00:00Z", **before.about},
        {"teams": before.teams, "games": before.games},
    )
    on(monkeypatch, TODAY)
    cli.main(["daily", "--no-download"])
    page = open_page("forecast.py")
    assert not page.exception
    assert [box.label for box in page.selectbox] == ["Forecast saved on", "Team"]
    games = tables["games"].query("season == @UPCOMING_SEASON")
    scored = f"each of {games['home_win'].notna().sum()} finished games"
    assert any(scored in caption.value for caption in page.caption)
    assert len(page.metric) == 3

    page.selectbox[0].set_value(pd.Timestamp("2027-05-01")).run()
    assert not page.exception
