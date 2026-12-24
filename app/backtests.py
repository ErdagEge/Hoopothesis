"""Cached backtests of every model. Treat what they return as read-only."""

import numpy as np
import streamlit as st
from tables import load_tables

from hoopothesis.evaluate.backtest import Backtest, GameLog, prepare, walk_forward
from hoopothesis.models import MODELS


@st.cache_resource(show_spinner="Running the models over every season...", max_entries=1)
def _run(newest: tuple) -> tuple[GameLog, dict[str, Backtest]]:
    log = prepare(**load_tables())
    return log, {name: walk_forward(model(), log) for name, model in MODELS.items()}


def load_backtests() -> tuple[GameLog, dict[str, Backtest]]:
    """The game log and each model's backtest, rerun only when the tables change."""
    games = load_tables()["games"]
    played = games["home_win"].notna()
    return _run((len(games), int(played.sum()), games.loc[played, "date"].max()))


def team_number(log: GameLog, franchise_id: str) -> int:
    return int(np.searchsorted(log.franchises, franchise_id))
