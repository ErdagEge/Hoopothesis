"""Cached backtests of every model. Treat what they return as read-only."""

import numpy as np
import pandas as pd
import streamlit as st
from tables import load_tables, tables_version

from hoopothesis.evaluate import tuning
from hoopothesis.evaluate.backtest import Backtest, GameLog, prepare, walk_forward
from hoopothesis.evaluate.seasons import season_forecasts
from hoopothesis.league.playoffs import playoff_format
from hoopothesis.models import MODELS
from hoopothesis.sim import NO_CHANGES, Scenario, Simulation, season_state, simulate


@st.cache_resource(show_spinner="Running the models over every season...", max_entries=1)
def _run(version: tuple) -> tuple[GameLog, dict[str, Backtest]]:
    log = prepare(**load_tables())
    return log, {name: walk_forward(model(), log) for name, model in MODELS.items()}


def load_backtests() -> tuple[GameLog, dict[str, Backtest]]:
    """The game log and each model's backtest, rerun only when the tables change."""
    return _run(tables_version())


def reactive_backtest(name: str, sensitivity: float) -> Backtest:
    """A model's backtest when it reacts to results more or less strongly than fitted."""
    if sensitivity == 1:
        return load_backtests()[1][name]
    return _run_reactive(tables_version(), name, sensitivity)


@st.cache_resource(show_spinner=False, max_entries=8)
def _run_reactive(version: tuple, name: str, sensitivity: float) -> Backtest:
    log, _ = load_backtests()
    return walk_forward(MODELS[name]().with_sensitivity(sensitivity), log)


def simulated(
    season: int,
    as_of: pd.Timestamp | None,
    name: str,
    count: int,
    sensitivity: float = 1.0,
    scenario: Scenario = NO_CHANGES,
) -> Simulation:
    """Simulate the rest of a season. Fast enough that only backtests need a cache."""
    log, _ = load_backtests()
    state = season_state(load_tables()["games"].query("season == @season"), as_of)
    ratings = reactive_backtest(name, sensitivity).ratings_on(season, as_of)
    return simulate(
        state,
        ratings.subset(log.numbers(state.teams)),
        playoff_format(season),
        count=count,
        scenario=scenario,
    )


def load_history(season: int, name: str) -> pd.DataFrame:
    """Every team's chances week by week through a finished season."""
    return _history(tables_version(), season, name)


@st.cache_data(show_spinner="Replaying the season week by week...", max_entries=20)
def _history(version: tuple, season: int, name: str) -> pd.DataFrame:
    log, _ = load_backtests()
    dates = [day.date for day in log.days if day.season == season]
    mornings = [*dates[::7], None]  # every seventh game day, then the final result
    tables = []
    for morning in mornings:
        odds = simulated(season, morning, name, 2000).odds()
        shown = morning if morning is not None else dates[-1] + pd.Timedelta(days=1)
        tables.append(odds[["team", "playoffs", "title"]].assign(date=shown))
    return pd.concat(tables, ignore_index=True)


def load_season_forecasts(name: str) -> pd.DataFrame:
    """A model's season-long forecasts for every season used in evaluation."""
    return _season_forecasts(tables_version(), name)


@st.cache_data(show_spinner="Replaying past seasons...", max_entries=5)
def _season_forecasts(version: tuple, name: str) -> pd.DataFrame:
    log, backtests = load_backtests()
    games = load_tables()["games"]
    return season_forecasts(
        backtests[name], log, games, tuning.TUNE_FIRST, tuning.CHECK_LAST, count=2000
    )


def team_number(log: GameLog, franchise_id: str) -> int:
    return int(np.searchsorted(log.franchises, franchise_id))
