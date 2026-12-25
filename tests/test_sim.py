"""The simulator is checked against results that can be worked out exactly."""

import time
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from hoopothesis import cli
from hoopothesis.evaluate.backtest import prepare, walk_forward
from hoopothesis.evaluate.seasons import season_forecasts, season_scores
from hoopothesis.league.playoffs import PlayoffFormat, Round, playoff_format
from hoopothesis.league.standings import season_standings
from hoopothesis.models import PREFERRED, Ratings
from hoopothesis.sim import (
    Adjustment,
    Scenario,
    Simulation,
    season_state,
    simulate,
    simulation_error,
)

from .conftest import simulated_tables

NOISE = 11.0
exactly = partial(simulate, season_change=0)  # for results that have a formula
DAY = pd.Timestamp("2010-05-10")


def schedule(teams: int = 10, rounds: int = 30, results: int = 0, seed: int = 0) -> pd.DataFrame:
    """A `games` table with one round a day, of which the first `results` rounds are played."""
    games = simulated_tables(np.zeros((1, teams)), rounds, seed)["games"]
    margin = games["home_score"] - games["away_score"]
    days = games["date"].rank(method="dense")
    unplayed = days > results
    return games.assign(
        home_margin=margin.astype("Int64").mask(unplayed),
        home_win=(margin > 0).astype("boolean").mask(unplayed),
        status=np.where(unplayed, "scheduled", "final"),
    )


def ratings(strength, doubt: float = 0.0, home: float = 0.0) -> Ratings:
    strength = np.asarray(strength, dtype=float)
    return Ratings(strength, doubt**2 * np.eye(len(strength)), home, NOISE)


def test_totals_always_add_up():
    state = season_state(schedule())
    result = simulate(state, ratings(np.linspace(-6, 6, 10), 3), playoff_format(2026), count=500)
    assert (result.wins.sum(axis=1) == len(state.home)).all()
    assert (np.sort(result.place, axis=1) == np.arange(1, 11)).all()
    assert ((result.reached > 0).sum(axis=1) == 8).all()
    assert ((result.reached > 0) == (result.place <= 8)).all()
    assert (result.champions.sum(axis=1) == 1).all()
    odds = result.odds()
    assert odds[["title", "finals", "semifinals", "playoffs"]].sum().tolist() == pytest.approx(
        [1, 2, 4, 8]
    )
    assert result.places().sum(axis=1).to_numpy() == pytest.approx(1)
    assert result.win_totals().sum(axis=1).to_numpy() == pytest.approx(1)


def test_equal_teams_have_equal_chances():
    result = simulate(
        season_state(schedule(rounds=36)), ratings(np.zeros(10)), playoff_format(2026)
    )
    # Each team's number of home games varies a little, but there is no home advantage here.
    assert result.champions.mean(axis=0) == pytest.approx(0.1, abs=0.015)
    assert (result.reached > 0).mean(axis=0) == pytest.approx(0.8, abs=0.03)


def test_one_game_matches_the_models_own_probability():
    state = season_state(schedule(teams=2, rounds=1))
    rated = ratings([4, -2], doubt=5, home=3)
    result = exactly(state, rated, None, count=100_000)
    home, away = state.home[0], state.away[0]
    expected = rated.matchup(home, away).home_win_probability
    assert result.wins[:, home].mean() == pytest.approx(expected, abs=0.005)


def test_doubt_about_a_team_lasts_the_whole_season():
    # With shared doubt, a team's wins spread out far more than independent games would.
    state = season_state(schedule(teams=2, rounds=40))
    count = 20_000
    doubt = 4.0
    wins = exactly(state, ratings([0, 0], doubt=doubt), None, count=count).wins[:, 0]
    gaps = np.random.default_rng(0).normal(0, doubt * np.sqrt(2), 200_000)
    chance = ndtr(gaps / NOISE)
    expected = np.sqrt((40 * chance * (1 - chance)).mean() + (40 * chance).var())
    assert wins.std() == pytest.approx(expected, rel=0.03)
    assert wins.std() > 2 * np.sqrt(40 / 4)


def test_teams_changing_later_widens_the_range():
    state = season_state(schedule())
    rated = ratings(np.zeros(10), doubt=2)
    steady, changing = (
        simulate(state, rated, None, count=4000, season_change=change).wins.std(axis=0).mean()
        for change in (0, 3)
    )
    assert changing > 1.1 * steady


def one_series(hosts: str) -> PlayoffFormat:
    return PlayoffFormat((Round("Semifinals", "H", (1, 4, 2, 3)), Round("Finals", hosts)))


def test_series_chance_matches_the_formula():
    # Two equal teams, so only home court matters. Home teams win 70% of the time.
    edge = NOISE * 0.5244005
    games = schedule(teams=4, rounds=3, results=3)
    result = exactly(
        season_state(games), ratings(np.zeros(4), home=edge), one_series("HLH"), count=60_000
    )
    finalists = result.reached >= 2
    better = np.where(finalists, result.place, 99).argmin(axis=1)
    won = result.champions[np.arange(len(result)), better].mean()
    home, away = 0.7, 0.3
    expected = home * away + home * (1 - away) * home + (1 - home) * away * home
    assert won == pytest.approx(expected, abs=0.008)


def test_playoffs_continue_from_the_real_score():
    games = schedule(teams=4, rounds=6, results=6)
    seeds = season_standings(games)[0]["franchise_id"].tolist()
    playoff = games.iloc[[0]].assign(phase="playoffs", date=pd.Timestamp("2010-06-01"))

    def series(winner, loser, wins):
        rows = [playoff.assign(home=winner, away=loser, home_win=True)] * wins
        return pd.concat(rows, ignore_index=True)

    semifinals = [series(seeds[0], seeds[3], 1), series(seeds[1], seeds[2], 1)]
    finals = series(seeds[1], seeds[0], 2)
    state = season_state(pd.concat([games, *semifinals, finals], ignore_index=True))
    result = exactly(state, ratings(np.zeros(4)), one_series("HHLLH"), count=20_000)
    leader = np.searchsorted(state.teams, seeds[1])
    # Two up in a best-of-five between equal teams: the leader loses only by losing three in a row.
    assert result.champions[:, leader].mean() == pytest.approx(7 / 8, abs=0.01)
    assert result.reached[:, leader].min() >= 2


def test_changes_only_touch_what_they_should():
    games = schedule(results=10)
    state = season_state(games)
    rated = ratings(np.linspace(-5, 5, 10), doubt=3, home=2)
    base = simulate(state, rated, None, count=300)
    again = simulate(state, rated, None, count=300, scenario=Scenario())
    assert (base.wins == again.wins).all()

    team = state.teams[0]
    start, end = pd.Timestamp("2010-05-20"), pd.Timestamp("2010-05-22")
    hurt = Scenario(adjustments=(Adjustment(team, -500.0, start, end),))
    worse = simulate(state, rated, None, count=300, scenario=hurt)
    inside = (state.date >= start.to_datetime64()) & (state.date <= end.to_datetime64())
    mine = (state.home == 0) | (state.away == 0)
    lost = base.wins[:, 0] - worse.wins[:, 0]
    # The team loses all three games in the window and nothing else changes.
    assert lost.max() <= (inside & mine).sum() == 3
    assert (lost >= 0).all() and lost.mean() > 0.5
    ahead = Scenario(adjustments=(Adjustment(team, -500.0, end=start - pd.Timedelta(days=11)),))
    assert (simulate(state, rated, None, count=300, scenario=ahead).wins == base.wins).all()


def test_an_open_ended_change_lasts_into_the_playoffs():
    state = season_state(schedule(results=30))
    rated = ratings(np.zeros(10))
    first = state.teams[simulate(state, rated, None, count=1).place[0].argmin()]
    lasting = Scenario(adjustments=(Adjustment(first, 500.0),))
    ended = Scenario(adjustments=(Adjustment(first, 500.0, end=pd.Timestamp("2010-05-31")),))
    rules = playoff_format(2026)
    number = np.searchsorted(state.teams, first)
    base, strong, normal = (
        simulate(state, rated, rules, count=400, scenario=s).champions[:, number]
        for s in (Scenario(), lasting, ended)
    )
    assert strong.all()
    assert (normal == base).all()


def test_locked_results_keep_the_models_spread_of_margins():
    state = season_state(schedule(rounds=1, teams=2))
    rated = ratings([3, -3])
    favorite = state.teams[0]
    underdog = state.teams[1]
    for winner in (favorite, underdog):
        locked = Scenario(locked={state.game_id[0]: winner})
        result = simulate(state, rated, None, count=5000, scenario=locked)
        assert (result.wins[:, np.searchsorted(state.teams, winner)] == 1).all()


def test_locking_one_game_leaves_the_others_alone():
    state = season_state(schedule(results=5))
    rated = ratings(np.zeros(10), doubt=3)
    game = int(np.flatnonzero(~state.played)[0])
    home, away = state.home[game], state.away[game]
    base = simulate(state, rated, None, count=500)
    locked = Scenario(locked={state.game_id[game]: state.teams[home]})
    result = simulate(state, rated, None, count=500, scenario=locked)
    others = np.setdiff1d(np.arange(10), [home, away])
    assert (result.wins[:, others] == base.wins[:, others]).all()
    gained = result.wins[:, home] - base.wins[:, home]
    assert set(gained) == {0, 1} and gained.mean() == pytest.approx(0.5, abs=0.07)
    # A finished game can't be changed.
    finished = Scenario(locked={state.game_id[0]: state.teams[state.away[0]]})
    assert (simulate(state, rated, None, count=500, scenario=finished).wins == base.wins).all()


def test_replaying_from_a_date_hides_later_results():
    games = schedule(results=30)
    changed = games.copy()
    later = changed["date"] >= DAY
    changed.loc[later, "home_margin"] = -99
    changed.loc[later, "home_win"] = False
    states = [season_state(table, as_of=DAY) for table in (games, changed)]
    for name in ("played", "margin", "home_win", "playoff_wins"):
        assert (getattr(states[0], name) == getattr(states[1], name)).all()
    assert states[0].played.sum() == (games["date"] < DAY).sum() > 0


def test_simulation_error():
    rng = np.random.default_rng(0)
    estimates = rng.binomial(1000, 0.2, 5000) / 1000
    assert simulation_error(0.2, 1000) == pytest.approx(estimates.std(), rel=0.05)


def test_win_ranges_hold_at_least_their_share():
    # 85% of seasons end on 10 wins and 15% on 11, so an 80% range has to include both.
    wins = np.where(np.arange(1000) < 850, 10, 11)[:, None]
    blank = np.zeros_like(wins)
    result = Simulation(np.array(["a"]), (), wins, blank, blank)
    low, high = result.win_range(0.8)
    assert (low[0], high[0]) == (10, 11)
    shown = result.odds().iloc[0]
    assert (shown["wins_low"], shown["wins_high"]) == (10, 11)

    many = np.random.default_rng(0).binomial(44, 0.5, (2001, 30))
    result = Simulation(np.arange(30).astype(str), (), many, many, many)
    for share in (0.5, 0.8, 0.95):
        low, high = result.win_range(share)
        assert (((many >= low) & (many <= high)).mean(axis=0) >= share).all()


def test_season_scores_by_hand():
    forecasts = pd.DataFrame(
        {
            "season": 2024,
            "share_played": 0.0,
            "team": list("abcd"),
            "expected_wins": [10.0, 12.0, 14.0, 16.0],
            "wins": [12, 12, 14, 12],
            **{"low_50": [9, 11, 13, 15], "high_50": [11, 13, 15, 17], "inside_50": 0.6},
            # The first total sits exactly on the end of its range, which counts as inside.
            **{"low_80": [8, 10, 12, 14], "high_80": [12, 14, 16, 18], "inside_80": 0.85},
            **{"low_95": [6, 8, 10, 11], "high_95": [14, 16, 18, 21], "inside_95": 0.96},
            "playoffs": [0.9, 0.5, 0.5, 0.1],
            "made_playoffs": [1.0, 1.0, 0.0, 0.0],
        }
    )
    row = season_scores(forecasts).iloc[0]
    assert row["win_miss"] == pytest.approx(1.5)
    assert row[["held_50", "held_80", "held_95"]].tolist() == [0.5, 0.75, 1]
    assert row[["expected_50", "expected_80", "expected_95"]].tolist() == [0.6, 0.85, 0.96]
    assert row["playoff_brier"] == pytest.approx(0.13)
    assert row["guess_brier"] == pytest.approx(0.25)


@pytest.fixture(scope="module")
def replay(tables):
    log = prepare(**tables)
    return log, walk_forward(PREFERRED(), log)


@pytest.mark.realdata
@pytest.mark.parametrize("season", range(2016, 2027))
def test_a_finished_season_replays_exactly(tables, replay, season):
    log, backtest = replay
    games = tables["games"].query("season == @season")
    state = season_state(games)
    rated = backtest.ratings_on(season).subset(log.numbers(state.teams))
    result = simulate(state, rated, playoff_format(season), count=200)
    table, _ = season_standings(games)
    numbers = np.searchsorted(state.teams, table["franchise_id"].to_numpy(dtype=str))
    assert (result.wins[:, numbers] == table["wins"].to_numpy()).all()
    assert (result.place[:, numbers] == table["place"].to_numpy()).all()
    decider = games[games["phase"].eq("playoffs")].sort_values("date").iloc[-1]
    champion = decider["home"] if decider["home_win"] else decider["away"]
    assert result.champions[:, np.searchsorted(state.teams, champion)].all()


@pytest.mark.realdata
def test_ten_thousand_seasons_take_under_two_seconds(tables, replay):
    log, backtest = replay
    state = season_state(tables["games"].query("season == 2027"))
    rated = backtest.ratings_on(2027).subset(log.numbers(state.teams))
    start = time.perf_counter()
    result = simulate(state, rated, playoff_format(2027))
    assert len(result) == 10_000
    assert time.perf_counter() - start < 2


@pytest.mark.realdata
def test_season_forecasts_beat_guessing_and_sharpen_over_time(tables, replay):
    log, backtest = replay
    forecasts = season_forecasts(backtest, log, tables["games"], 2016, 2024, count=500)
    assert (forecasts["inside_80"] >= 0.8).all()
    assert forecasts["expected_wins"].between(forecasts["low_80"], forecasts["high_80"]).all()
    scores = season_scores(forecasts)
    assert (scores["playoff_brier"] < scores["guess_brier"]).all()
    assert scores["win_miss"].is_monotonic_decreasing
    assert scores["held_80"].mean() == pytest.approx(scores["expected_80"].mean(), abs=0.06)


@pytest.mark.realdata
def test_simulate_command_prints_odds(tables, capsys):
    cli.main(["simulate", "--season", "2026", "--as-of", "2026-07-01"])
    printed = capsys.readouterr().out
    assert "Golden State Valkyries" in printed and "title" in printed


def test_playing_seasons_in_blocks_changes_nothing(monkeypatch):
    state, rated = season_state(schedule(results=5)), ratings(np.linspace(-6, 6, 10), 3)
    whole = simulate(state, rated, playoff_format(2026), count=50)
    monkeypatch.setattr("hoopothesis.sim.season._BLOCK", 7)
    blocks = simulate(state, rated, playoff_format(2026), count=50)
    for name in ("wins", "place", "reached"):
        assert (getattr(whole, name) == getattr(blocks, name)).all()
