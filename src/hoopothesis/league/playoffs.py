"""Playoff formats by season, and a bracket that plays any of them."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Round:
    """One playoff round.

    `hosts` has a letter per game: H when the better seed hosts, L when the other does. Its
    length is the length of the series. `joins` lists the seeds that enter in this round.
    """

    name: str
    hosts: str
    joins: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlayoffFormat:
    """Rounds in order.

    With `reseeds`, every round pairs the best remaining seed with the worst. Without it the
    bracket is fixed: neighbours in `joins` meet first, and neighbouring winners meet next.
    """

    rounds: tuple[Round, ...]
    reseeds: bool = False

    @property
    def teams(self) -> int:
        return sum(len(r.joins) for r in self.rounds)


_BRACKET = (1, 8, 4, 5, 2, 7, 3, 6)

SINGLE_GAMES_AND_BYES = PlayoffFormat(
    (
        Round("First round", "H", joins=(5, 6, 7, 8)),
        Round("Second round", "H", joins=(3, 4)),
        Round("Semifinals", "HHLLH", joins=(1, 2)),
        Round("Finals", "HHLLH"),
    ),
    reseeds=True,
)
BEST_OF_THREE_FIRST_ROUND = PlayoffFormat(
    (
        Round("First round", "HHL", joins=_BRACKET),
        Round("Semifinals", "HHLLH"),
        Round("Finals", "HHLLH"),
    )
)
BEST_OF_SEVEN_FINALS = PlayoffFormat(
    (
        Round("First round", "HLH", joins=_BRACKET),
        Round("Semifinals", "HHLLH"),
        Round("Finals", "HHLLHLH"),
    )
)

FIRST_LEAGUE_WIDE_SEASON = 2016


def playoff_format(season: int) -> PlayoffFormat:
    """The format used in a season.

    The 2027 series lengths are official. Its home-game pattern is assumed to match 2026.
    """
    if season < FIRST_LEAGUE_WIDE_SEASON:
        raise ValueError("Before 2016 teams qualified by conference, which isn't supported")
    if season <= 2021:
        return SINGLE_GAMES_AND_BYES
    if season <= 2024:
        return BEST_OF_THREE_FIRST_ROUND
    return BEST_OF_SEVEN_FINALS


@dataclass(frozen=True)
class RoundResult:
    """Every series in a round. Arrays have one row per version and one column per series."""

    round: Round
    higher_seed: np.ndarray
    lower_seed: np.ndarray
    higher_team: np.ndarray
    lower_team: np.ndarray
    higher_won: np.ndarray

    @property
    def winner(self) -> np.ndarray:
        return np.where(self.higher_won, self.higher_team, self.lower_team)


# Given a round and the two teams in each series, says whether the better seed wins.
Decide = Callable[[Round, np.ndarray, np.ndarray], np.ndarray]


def play_bracket(order: np.ndarray, rules: PlayoffFormat, decide: Decide) -> list[RoundResult]:
    """Play the whole bracket.

    `order` is the output of `standings.rank`: team numbers from first place to last, one row
    per version of the season. How series are decided is up to the caller, so this works for
    simulated and real playoffs alike.
    """
    rows = np.arange(len(order))[:, None]
    alive = np.empty((len(order), 0), dtype=int)
    results = []
    for playoff_round in rules.rounds:
        joining = np.tile(np.array(playoff_round.joins, dtype=int), (len(order), 1))
        alive = np.concatenate([alive, joining], axis=1)
        if rules.reseeds:
            alive = np.sort(alive, axis=1)
            half = alive.shape[1] // 2
            first, second = alive[:, :half], alive[:, ::-1][:, :half]
        else:
            first, second = alive[:, 0::2], alive[:, 1::2]
        higher, lower = np.minimum(first, second), np.maximum(first, second)
        higher_team, lower_team = order[rows, higher - 1], order[rows, lower - 1]
        higher_won = np.asarray(decide(playoff_round, higher_team, lower_team), dtype=bool)
        results.append(
            RoundResult(playoff_round, higher, lower, higher_team, lower_team, higher_won)
        )
        alive = np.where(higher_won, higher, lower)
    return results
