"""Rehearse the middle of the upcoming season, from ESPN's files to the finished pages."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hoopothesis import cli
from hoopothesis.config import UPCOMING_SEASON, data_dir
from hoopothesis.data import archive, clean, store, validate
from hoopothesis.data.download import latest_files
from hoopothesis.data.sources import (
    PLAYER_BOXES,
    ROSTERS,
    SCHEDULES,
    TEAM_BOXES,
    UPCOMING_SCHEDULE,
)
from hoopothesis.data.teams import team_seasons
from hoopothesis.evaluate.backtest import prepare, walk_forward
from hoopothesis.forecast import make_forecast, model_for
from hoopothesis.models import PREFERRED
from hoopothesis.sim import season_state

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


def postpone(event: dict) -> None:
    event["status"]["type"] |= {"name": "STATUS_POSTPONED", "completed": False}
    for team in event["competitions"][0]["competitors"]:
        team["score"] = "0"


@pytest.fixture(scope="module")
def midseason(tmp_path_factory, tables):
    """A data folder in which games before today are over, and so is one of today's."""
    root, real = tmp_path_factory.mktemp("live"), data_dir().resolve() / "raw"
    try:
        schedule = latest_files(real, UPCOMING_SCHEDULE, date(2027, 4, 1))
    except FileNotFoundError:
        pytest.skip("needs raw files from before the season (`uv run hoopothesis refresh`)")
    (root / "raw").mkdir()
    for dataset in (SCHEDULES, TEAM_BOXES, ROSTERS):
        (root / "raw" / dataset.name).symlink_to(real / dataset.name)
    boxes = root / "raw" / PLAYER_BOXES.name
    boxes.mkdir()
    for folder in (real / PLAYER_BOXES.name).iterdir():
        if folder.name != str(UPCOMING_SEASON):
            (boxes / folder.name).symlink_to(folder)
    rng = np.random.default_rng(0)
    today = []
    for path in schedule:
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
            waiting, moved, forfeited = payload["events"][:3]
            # Postponed, and without a new date yet.
            postpone(waiting)
            # Postponed, with a new date. ESPN adds a new game and keeps the old one.
            replacement = json.loads(json.dumps(moved))
            replacement |= {"id": "2", "date": "2027-08-01T23:00Z"}
            replacement["status"]["type"] |= {"name": "STATUS_SCHEDULED", "completed": False}
            postpone(moved)
            payload["events"].append(replacement)
            forfeited["status"]["type"]["name"] = "STATUS_FORFEIT"
        if month == "202709":
            payload["events"].append(undecided(payload["events"][-1]))
        target = root / "raw" / UPCOMING_SCHEDULE.name / month / f"{TODAY:%Y-%m-%d}.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(payload))
    assert len(today) > 1
    # Results come from ESPN and can be a few days ahead of the box scores, which start later too.
    tables = store.build(root)
    target = boxes / str(UPCOMING_SEASON) / f"{TODAY:%Y-%m-%d}.parquet"
    target.parent.mkdir()
    player_boxes(tables, TODAY - pd.Timedelta(days=3)).to_parquet(target)
    store.build(root)
    return root


def leaver(tables: dict[str, pd.DataFrame]) -> pd.Series:
    """The player who leaves the Lynx after their first ten games."""
    return tables["rosters"].query("franchise_id == 'lynx'").iloc[0]


def player_boxes(tables: dict[str, pd.DataFrame], before: pd.Timestamp) -> pd.DataFrame:
    """Raw box scores in which everyone on today's rosters plays the same, except the leaver."""
    games = tables["games"].query("season == @UPCOMING_SEASON and status == 'final'")
    games = games[games["date"] < before]
    sides = [games.assign(franchise_id=games[side]) for side in ("home", "away")]
    listed = pd.concat(sides).sort_values("date")[["game_id", "franchise_id"]]
    listed["game_number"] = listed.groupby("franchise_id").cumcount()
    listed = listed.merge(tables["rosters"], on="franchise_id")
    left = listed["player_id"].eq(leaver(tables)["player_id"]) & listed["game_number"].ge(10)
    listed = listed[~left]
    teams = team_seasons().query("season == @UPCOMING_SEASON").set_index("franchise_id")
    raw = pd.DataFrame(0, index=listed.index, columns=clean.RAW_PLAYER_COLUMNS)
    size = listed.groupby(["game_id", "franchise_id"])["player_id"].transform("size")
    return raw.assign(
        game_id=listed["game_id"].astype(int),
        team_id=listed["franchise_id"].map(teams["source_id"]).astype(int),
        athlete_id=listed["player_id"],
        athlete_display_name=listed["name"],
        minutes=200 / size,
        points=8,
    ).reset_index(drop=True)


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


def test_a_postponed_game_counts_once_and_undecided_ones_not_at_all(midseason):
    games = store.load("games", midseason).query("season == @UPCOMING_SEASON")
    assert len(games) == 375
    assert set(games["phase"]) == {"regular"}
    assert games["status"].value_counts()[["postponed", "forfeit"]].tolist() == [1, 1]
    assert "2" in set(games["game_id"])
    per_team = pd.concat([games["home"], games["away"]]).value_counts()
    assert set(per_team) == {50}
    with pytest.raises(validate.DataError, match="374 regular-season games, expected 375"):
        validate.check_games(games[games["status"] != "postponed"])


def test_late_box_scores_do_not_stop_a_forecast(midseason):
    tables = {name: store.load(name, midseason) for name in store.TABLES}
    final = tables["games"].query("season == @UPCOMING_SEASON and status == 'final'")
    boxes = tables["player_games"]
    assert 0 < (~final["game_id"].isin(boxes["game_id"])).sum() < len(final) / 2
    made = [
        make_forecast(**{**tables, "player_games": b}, season=UPCOMING_SEASON, count=200)
        for b in (boxes, boxes[boxes["season"] < UPCOMING_SEASON])
    ]
    assert [f.about["games_played"] for f in made] == [made[0].about["games_played"]] * 2
    # Teams that have started aren't given the extra doubt of the winter.
    assert made[1].teams["strength_sd"].max() < model_for(UPCOMING_SEASON, PREFERRED.name).roster_sd


def test_a_player_who_left_no_longer_counts(midseason):
    tables = {name: store.load(name, midseason) for name in store.TABLES}
    log = prepare(**tables)
    backtest = walk_forward(model_for(UPCOMING_SEASON, PREFERRED.name), log)
    boxes = tables["player_games"].query("season == @UPCOMING_SEASON")
    left = leaver(tables)["player_id"]
    number = log.players.searchsorted(left)
    last = boxes.loc[boxes["player_id"] == left, "date"].max()
    assert number in backtest.ratings_on(UPCOMING_SEASON, last).players.player
    assert number not in backtest.ratings_on(UPCOMING_SEASON, None).players.player


def test_a_forecast_plays_the_postponed_game(midseason):
    tables = {name: store.load(name, midseason) for name in store.TABLES}
    games = tables["games"].query("season == @UPCOMING_SEASON")
    forecast = make_forecast(**tables, season=UPCOMING_SEASON, count=200)
    assert forecast.about["games_scheduled"] == 375
    assert forecast.teams["wins"].sum() == pytest.approx(375, abs=0.01)
    # Its old date has passed, so it goes last, without a date.
    assert forecast.games["date"].isna().sum() == 1
    last = forecast.games.iloc[-1]
    assert last["game_id"] == games.loc[games["status"] == "postponed", "game_id"].item()
    assert forecast.games["date"].min() == TODAY


def test_the_simulator_page_offers_the_postponed_game_without_a_date(live, midseason):
    games = store.load("games", midseason).query("season == @UPCOMING_SEASON")
    state = season_state(games)
    waiting = games.loc[games["status"] == "postponed", "game_id"].item()
    assert (state.date[state.game_id == waiting] == state.date.max()).tolist() == [True]
    page = open_page("simulator.py")
    labels = next(box for box in page.multiselect if box.label == "Decide games in advance").options
    assert len(labels) == 2 * games["home_win"].isna().sum()
    assert sum(label.endswith(", postponed") for label in labels) == 2


def test_dates_on_offer_stop_at_the_next_game_day(midseason):
    log = prepare(**{name: store.load(name, midseason) for name in store.TABLES})
    # A postponed game has no day, so it must not add one.
    assert set(log.games["status"]) == {"final", "scheduled"}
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
    listed = tables["players"].groupby("team")["player_id"].agg(set)
    assert set(listed.index) == set(games["home"])
    left = leaver({"rosters": store.load("rosters", midseason)})["player_id"]
    assert left not in listed["lynx"]

    saved = {path: path.read_bytes() for path in live.rglob("*.*") if path.is_file()}
    cli.main(["daily", "--no-download"])
    assert "already saved" in capsys.readouterr().out
    on(monkeypatch, TODAY + pd.Timedelta(days=1))
    cli.main(["daily", "--no-download"])
    assert "Nothing has changed since the forecast of 2027-07-15" in capsys.readouterr().out
    assert saved == {path: path.read_bytes() for path in live.rglob("*.*") if path.is_file()}


def test_rebuilt_tables_can_be_published(live, midseason, monkeypatch):
    monkeypatch.setenv("HOOPOTHESIS_PUBLISHED", str(live / "published"))
    cli.main(["build", "--publish"])
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(live / "missing"))
    for name in store.TABLES:
        pd.testing.assert_frame_equal(store.load(name), store.load(name, midseason))


@pytest.mark.parametrize("view", VIEWS)
def test_every_page_opens_in_the_middle_of_a_season(live, view):
    assert not open_page(view).exception


def test_the_forecast_page_scores_saved_forecasts(live, midseason, monkeypatch):
    # A forecast from before the season, and one from today.
    tables = {name: store.load(name, midseason) for name in store.TABLES}
    before = make_forecast(**tables, season=UPCOMING_SEASON, as_of=pd.Timestamp("2027-05-01"))
    archive.save(
        live,
        UPCOMING_SEASON,
        pd.Timestamp("2027-05-01"),
        {"made_at": "2027-05-01T12:00:00Z", **before.about},
        before.tables,
    )
    on(monkeypatch, TODAY)
    cli.main(["daily", "--no-download"])
    page = open_page("forecast.py")
    assert not page.exception
    assert [box.label for box in page.selectbox] == ["Forecast saved on", "Team"]
    games = tables["games"].query("season == @UPCOMING_SEASON")
    scored = f"each of {games['status'].eq('final').sum()} finished games"  # not the forfeit
    assert any(scored in caption.value for caption in page.caption)
    assert len(page.metric) == 3

    page.selectbox[0].set_value(pd.Timestamp("2027-05-01")).run()
    assert not page.exception
