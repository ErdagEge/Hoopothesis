"""Fit a model's parameters by how well it predicts games it has not seen."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from hoopothesis.evaluate.backtest import GameLog, walk_forward
from hoopothesis.evaluate.metrics import margin_surprise, played
from hoopothesis.models import Model

# How past seasons are used. Nothing after TUNE_LAST may influence the default parameters.
TUNE_FIRST, TUNE_LAST = 2010, 2021
CHOOSE_FIRST, CHOOSE_LAST = 2022, 2024
CHECK_FIRST, CHECK_LAST = 2025, 2026


def score(model: Model, log: GameLog, first: int = TUNE_FIRST, last: int = TUNE_LAST) -> float:
    """Average surprise at the actual margins. Lower is better.

    Margins say more than wins and losses, so they pin the parameters down with fewer games.
    """
    games = played(walk_forward(model, log).predictions, first, last)
    return float(margin_surprise(games).mean())


def tune(model: Model, log: GameLog, last: int = TUNE_LAST) -> Model:
    """Improve a model's parameters, starting from their current values. Zeros stay zero.

    `last` is the last season to learn from. Seasons up to it can no longer test the result.
    """
    log = log.before(last + 1)
    names = [n for n, value in model.parameters.items() if value and n not in model.fixed]
    start = np.log([model.parameters[name] for name in names])

    def with_values(logs: np.ndarray) -> Model:
        return replace(model, **dict(zip(names, np.exp(logs).tolist(), strict=True)))

    simplex = np.vstack([start, start + 0.15 * np.eye(len(start))])
    best = minimize(
        lambda logs: score(with_values(logs), log, last=last),
        start,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "xatol": 0.005, "fatol": 1e-6},
    )
    return with_values(best.x)
