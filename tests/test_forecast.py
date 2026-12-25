import json

import numpy as np
import pandas as pd
import pytest

from hoopothesis import cli
from hoopothesis.data import archive
from hoopothesis.evaluate import metrics
from hoopothesis.evaluate.backtest import prepare, walk_forward
from hoopothesis.forecast import (
    FITTED_THROUGH,
    last_predictions,
    make_forecast,
    model_for,
    season_change_for,
)
from hoopothesis.models import MODELS, PREFERRED
from hoopothesis.sim import SEASON_CHANGE_SD

MONDAY, TUESDAY, WEDNESDAY = pd.date_range("2027-05-10", periods=3)


def predicted(**chances: float) -> pd.DataFrame:
    """A saved `games` table. Dates are when the game was expected at the time."""
    return pd.DataFrame(
        {
            "game_id": list(chances),
            "date": TUESDAY,
            "expected_margin": 0.0,
            "spread": 12.0,
            "home_win_probability": list(chances.values()),
        }
    )


def played(**days: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
        {"game_id": list(days), "season": 2027, "date": list(days.values()), "home_margin": 5}
    ).assign(home_win=True, status="final")


def test_the_last_prediction_before_each_game_counts():
    saved = {
        MONDAY: predicted(a=0.1, b=0.1),
        TUESDAY: predicted(a=0.2, b=0.2),
        WEDNESDAY: predicted(a=0.9, b=0.3),
    }
    # Game a was played on Tuesday, so Wednesday's forecast came too late. Game b was moved.
    table = last_predictions(saved, played(a=TUESDAY, b=WEDNESDAY)).set_index("game_id")
    assert table["home_win_probability"].to_dict() == {"a": 0.2, "b": 0.3}
    assert table["date"].to_dict() == {"a": TUESDAY, "b": WEDNESDAY}


def test_games_without_a_result_or_a_forecast_are_left_out():
    games = played(a=TUESDAY, unseen=TUESDAY, later=WEDNESDAY, forfeited=TUESDAY)
    games["status"] = ["final", "final", "scheduled", "forfeit"]
    games["home_win"] = games["home_win"].astype("boolean").where(games["game_id"] != "later")
    table = last_predictions({MONDAY: predicted(a=0.6, later=0.6, forfeited=0.6)}, games)
    assert table["game_id"].tolist() == ["a"]
    assert metrics.summary(table)["brier"] == pytest.approx(0.16)
    assert last_predictions({WEDNESDAY: predicted(a=0.6)}, games).empty


def test_a_saved_forecast_reads_back_and_is_never_replaced(tmp_path):
    tables = {"games": predicted(**{"0401": 0.25}), "teams": pd.DataFrame({"team": ["aces"]})}
    path = archive.save(tmp_path, 2027, MONDAY, {"season": 2027}, tables)
    assert path == tmp_path / "2027" / "2027-05-10"
    about, read = archive.load(tmp_path, 2027, MONDAY)
    assert about == {"season": 2027}
    pd.testing.assert_frame_equal(read["games"], tables["games"], check_dtype=False)

    with pytest.raises(FileExistsError):
        archive.save(tmp_path, 2027, MONDAY, {"season": 0}, {})
    assert archive.load(tmp_path, 2027, MONDAY)[0] == {"season": 2027}


def test_days_are_listed_in_order_and_half_written_ones_are_ignored(tmp_path):
    for day in (WEDNESDAY, MONDAY):
        archive.save(tmp_path, 2027, day, {}, {})
    (tmp_path / "2027" / ".2027-05-11.partial").mkdir()
    (tmp_path / "2027" / ".2027-05-11.partial" / "about.json").write_text(json.dumps({}))
    assert archive.saved_days(tmp_path, 2027) == [MONDAY, WEDNESDAY]
    assert archive.saved_days(tmp_path, 2028) == []


@pytest.mark.parametrize("name", MODELS)
def test_past_seasons_never_use_the_settings_that_learned_from_them(name):
    assert model_for(FITTED_THROUGH, name) == MODELS[name]()
    assert model_for(FITTED_THROUGH + 1, name) != MODELS[name]()
    assert season_change_for(FITTED_THROUGH) == SEASON_CHANGE_SD
    assert season_change_for(FITTED_THROUGH + 1) != SEASON_CHANGE_SD


@pytest.mark.realdata
def test_saving_every_morning_reproduces_the_backtest(tables):
    """The track record must score the live forecasts exactly as the backtest scores the past."""
    log = prepare(**tables)
    backtest = walk_forward(PREFERRED(), log)
    mornings = log.mornings(2026)[::25]
    saved = {
        day: make_forecast(**tables, season=2026, as_of=day, count=50).games for day in mornings
    }
    table = last_predictions(saved, tables["games"])
    same_day = table[table["saved"] == table["date"]].set_index("game_id")
    assert set(same_day["date"]) == set(mornings)
    expected = backtest.predictions.set_index("game_id").loc[same_day.index]
    for column in ("expected_margin", "spread", "home_win_probability", "margin"):
        assert same_day[column].to_numpy() == pytest.approx(expected[column].to_numpy(), abs=1e-4)


@pytest.mark.realdata
def test_a_forecast_ignores_everything_after_its_date(tables):
    day = pd.Timestamp("2026-07-01")
    games = tables["games"].copy()
    later = games["date"].ge(day) & games["home_win"].notna()
    games.loc[later, ["home_score", "away_score"]] = [150, 50]
    games.loc[later, "home_margin"] = 100
    games.loc[later, "home_win"] = True
    real = make_forecast(**tables, season=2026, as_of=day, count=200)
    changed = make_forecast(**{**tables, "games": games}, season=2026, as_of=day, count=200)
    pd.testing.assert_frame_equal(real.games, changed.games)
    pd.testing.assert_frame_equal(real.teams, changed.teams)
    assert real.about == changed.about
    assert real.about["results_through"] == "2026-06-30"


@pytest.mark.realdata
def test_the_preseason_forecast_covers_every_game(preseason):
    forecast = make_forecast(**preseason, season=2027)
    assert forecast.about["games_played"] == 0
    assert len(forecast.games) == forecast.about["games_scheduled"] == 375
    assert forecast.teams["title"].sum() == pytest.approx(1, abs=0.001)
    assert forecast.teams["playoffs"].sum() == pytest.approx(8, abs=0.001)
    assert np.isclose(forecast.teams["strength"].sum(), 0, atol=0.001)


@pytest.mark.realdata
def test_a_trade_before_the_season_changes_the_forecast(preseason):
    """The best player in the league moves to the weakest team, and nothing else happens."""
    forecast = make_forecast(**preseason, season=2027, count=500)
    before, players = forecast.teams.set_index("team"), forecast.players
    star = players.loc[(players["minutes"] * players["value"]).idxmax()]
    old, new = star["team"], before["strength"].drop(star["team"]).idxmin()

    rosters = preseason["rosters"].copy()
    rosters.loc[rosters["player_id"] == star["player_id"], "franchise_id"] = new
    traded = make_forecast(**{**preseason, "rosters": rosters}, season=2027, count=500)
    after = traded.teams.set_index("team")
    change = after["strength"] - before["strength"]
    assert change[new] > 2
    assert change[old] < -2
    assert change.drop([old, new]).abs().max() < 0.5
    assert after["wins"][new] > before["wins"][new] + 2


@pytest.mark.realdata
def test_a_forecast_records_every_player_it_counted_on(preseason):
    forecast = make_forecast(**preseason, season=2027, count=50)
    listed, rosters = forecast.players, preseason["rosters"]
    pairs = [
        set(zip(table[team], table["player_id"], table["name"], strict=True))
        for table, team in ((listed, "team"), (rosters, "franchise_id"))
    ]
    assert pairs[0] == pairs[1]
    # Newcomers play the minutes that nobody listed is expected to, and count the same everywhere.
    listed = listed.assign(points=listed["minutes"] / 40 * listed["value"])
    team = listed.groupby("team")[["minutes", "points"]].sum()
    team["left_over"] = forecast.teams.set_index("team")["strength"] - team["points"]
    team["open"] = (200 - team["minutes"]).where(lambda minutes: minutes > 0.1, 0) / 40
    newcomer = (team["left_over"] * team["open"]).sum() / max((team["open"] ** 2).sum(), 1e-9)
    assert team["left_over"].to_numpy() == pytest.approx(newcomer * team["open"], abs=0.06)
    assert newcomer <= 0


@pytest.mark.realdata
def test_signing_a_player_who_will_not_play_is_still_recorded(preseason, tmp_path, monkeypatch):
    """The odds stay the same, but the archive must show who was on the team."""
    monkeypatch.setenv("HOOPOTHESIS_FORECASTS", str(tmp_path))
    rosters = preseason["rosters"]
    monkeypatch.setattr(cli.store, "load", lambda name: {**preseason, "rosters": rosters}[name])

    def save_on(day: str) -> None:
        monkeypatch.setattr(cli, "_now", lambda: pd.Timestamp(f"{day}T13:00:00Z"))
        cli.main(["daily", "--no-download"])

    save_on("2026-12-26")
    save_on("2026-12-27")
    # A thirteenth player or later never counts, and the last one listed is the least likely.
    players = archive.load(tmp_path, 2027, pd.Timestamp("2026-12-26"))[1]["players"]
    bench = players[players["minutes"] == 0].iloc[-1]
    rosters = rosters[rosters["player_id"] != bench["player_id"]]
    save_on("2026-12-28")
    days = archive.saved_days(tmp_path, 2027)
    assert [f"{day:%d}" for day in days] == ["26", "28"]
    first, last = (archive.load(tmp_path, 2027, day)[1] for day in days)
    pd.testing.assert_frame_equal(first["teams"], last["teams"])
    assert len(last["players"]) == len(first["players"]) - 1

    # The same numbers from other settings are a new forecast too.
    about = archive.folder(tmp_path, 2027, days[-1]) / archive.ABOUT
    about.write_text(
        about.read_text().replace('"season_change_sd": 2.0', '"season_change_sd": 1.0')
    )
    save_on("2026-12-29")
    assert len(archive.saved_days(tmp_path, 2027)) == 3
