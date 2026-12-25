"""Regular-season standings and the WNBA's tiebreak procedure.

The procedure is the one published at https://www.wnba.com/standings (read 2026-12-24):

1. Better record in head-to-head games.
2. Better winning percentage against all teams at .500 or better at the end of the season.
3. Better point differential in head-to-head games.
4. Better point differential against all opponents.

"If more than two teams tied, then as many teams will be eliminated at each step. As soon as
one or more teams are eliminated at any step, the process must begin again from step one."

We read that literally. The procedure runs until one team is left, and that team takes the
place. The teams it eliminated then compete for the next place, starting from step one among
themselves. The league doesn't say what happens if all four steps fail, so we draw at random.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

STEPS = (
    "Head-to-head record",
    "Record against teams at .500 or better",
    "Head-to-head point differential",
    "Overall point differential",
)
RANDOM_DRAW = "Random draw"


@dataclass(frozen=True)
class TieBreakStep:
    """One step of the procedure, for explaining a real season's standings."""

    place: int
    step: str
    values: dict  # each tied team's value at this step
    kept: tuple  # the teams still in contention afterwards


@dataclass
class Season:
    """Pairwise results for `n` versions of one season between `t` teams.

    Index 0 is the version, then the team, then its opponent.
    """

    wins: np.ndarray  # (n, t, t)
    margin: np.ndarray  # (n, t, t)
    games: np.ndarray  # (t, t), the same in every version
    win_pct: np.ndarray = field(init=False)  # (n, t)
    good_pct: np.ndarray = field(init=False)  # (n, t), against teams at .500 or better
    total_margin: np.ndarray = field(init=False)  # (n, t)

    def __post_init__(self) -> None:
        self.win_pct = _ratio(self.wins.sum(axis=2), self.games.sum(axis=1))
        good = self.win_pct >= 0.5
        self.good_pct = _ratio(
            np.einsum("nto,no->nt", self.wins, good), good.astype(float) @ self.games
        )
        self.total_margin = self.margin.sum(axis=2)


def tally(
    home: np.ndarray, away: np.ndarray, home_margin: np.ndarray, home_win: np.ndarray, teams: int
) -> Season:
    """Add up results between every pair of teams.

    `home` and `away` hold a team number per game. `home_margin` and `home_win` have one row
    per version of the season. Wins are separate because a forfeit has a winner but no margin.
    """
    count = len(home)
    # One column per ordered pair of teams, so a single matrix product does all the adding.
    at_home = np.zeros((count, teams * teams))
    at_home[np.arange(count), home * teams + away] = 1

    def by_pair(values: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(values).astype(float) @ at_home).reshape(-1, teams, teams)

    def flip(pairs: np.ndarray) -> np.ndarray:
        return pairs.swapaxes(1, 2)

    played = by_pair(np.ones(count))
    margin = by_pair(home_margin)
    home_wins = by_pair(home_win)
    return Season(
        wins=home_wins + flip(played - home_wins),
        margin=margin - flip(margin),
        games=(played + flip(played))[0],
    )


def rank(
    season: Season, rng: np.random.Generator, trace: list[TieBreakStep] | None = None
) -> np.ndarray:
    """Team numbers from first place to last, one row per version of the season.

    Pass a list as `trace` to record every tiebreak step. That only works for one version.
    """
    versions, teams = season.win_pct.shape
    if trace is not None and versions != 1:
        raise ValueError("trace needs exactly one version of the season")

    order = np.empty((versions, teams), dtype=int)
    unplaced = np.ones((versions, teams), dtype=bool)
    for place in range(teams):
        pct = np.where(unplaced, season.win_pct, -1)
        tied = pct == pct.max(axis=1, keepdims=True)
        _break_ties(season, tied, rng, trace, place + 1)
        order[:, place] = tied.argmax(axis=1)
        unplaced[np.arange(versions), order[:, place]] = False
    return order


def _break_ties(
    season: Season,
    tied: np.ndarray,
    rng: np.random.Generator,
    trace: list[TieBreakStep] | None,
    place: int,
) -> None:
    """Reduce `tied` (n, t) in place until each row has one team left."""
    next_step = np.zeros(len(tied), dtype=int)
    rows = np.flatnonzero(tied.sum(axis=1) > 1)
    while rows.size:
        for number in range(len(STEPS) + 1):
            at = rows[next_step[rows] == number]
            if not at.size:
                continue
            group = tied[at]
            value = _VALUES[number](season, at, group, rng)
            best = np.where(group, value, -np.inf).max(axis=1, keepdims=True)
            keep = group & (value == best)
            if trace is not None:
                trace.append(_describe(place, number, value[0], group[0], keep[0]))
            eliminated = keep.sum(axis=1) < group.sum(axis=1)
            tied[at] = keep
            next_step[at] = np.where(eliminated, 0, number + 1)
        rows = rows[tied[rows].sum(axis=1) > 1]


def _head_to_head_pct(season: Season, at, group, rng) -> np.ndarray:
    wins = np.einsum("nto,no->nt", season.wins[at], group)
    return _comparable(wins, group @ season.games, group)


def _pct_against_good_teams(season: Season, at, group, rng) -> np.ndarray:
    # A team with no such games has no percentage, so nobody can be compared on it.
    unknown = (np.isnan(season.good_pct[at]) & group).any(axis=1, keepdims=True)
    return np.where(unknown, 0.0, season.good_pct[at])


def _head_to_head_margin(season: Season, at, group, rng) -> np.ndarray:
    return np.einsum("nto,no->nt", season.margin[at], group)


def _overall_margin(season: Season, at, group, rng) -> np.ndarray:
    return season.total_margin[at]


def _random_draw(season: Season, at, group, rng) -> np.ndarray:
    return rng.random(group.shape)


_VALUES: tuple[Callable[..., np.ndarray], ...] = (
    _head_to_head_pct,
    _pct_against_good_teams,
    _head_to_head_margin,
    _overall_margin,
    _random_draw,
)


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Division that gives NaN for 0/0. Equal fractions compare equal: 10/20 == 11/22."""
    bottom = np.broadcast_to(bottom, top.shape)
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom > 0)


def _comparable(wins: np.ndarray, games: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Winning percentages, or all zeros when a tied team hasn't played the others yet."""
    unknown = ((games == 0) & group).any(axis=1, keepdims=True)
    return np.where(unknown, 0.0, np.nan_to_num(_ratio(wins, games)))


def _describe(place: int, number: int, value, group, keep) -> TieBreakStep:
    return TieBreakStep(
        place=place,
        step=(*STEPS, RANDOM_DRAW)[number],
        values={int(team): float(value[team]) for team in np.flatnonzero(group)},
        kept=tuple(int(team) for team in np.flatnonzero(keep)),
    )


def season_standings(games: pd.DataFrame) -> tuple[pd.DataFrame, list[TieBreakStep]]:
    """Standings for one real season, with every tiebreak step used to reach them.

    `games` is the clean `games` table for one season. Unplayed games are ignored, so this
    also gives the standings part-way through a season.
    """
    if games["season"].nunique() != 1:
        raise ValueError("season_standings needs games from exactly one season")
    done = games[games["phase"].eq("regular") & games["status"].isin(["final", "forfeit"])]
    names = np.unique(done[["home", "away"]].to_numpy(dtype=str))
    home, away = (
        np.searchsorted(names, done[side].to_numpy(dtype=str)) for side in ("home", "away")
    )
    season = tally(
        home,
        away,
        done["home_margin"].fillna(0).to_numpy(dtype=float),
        done["home_win"].to_numpy(dtype=bool),
        len(names),
    )
    trace: list[TieBreakStep] = []
    order = rank(season, np.random.default_rng(0), trace)[0]

    wins = season.wins[0].sum(axis=1)[order].astype(int)
    losses = season.games.sum(axis=1)[order].astype(int) - wins
    table = pd.DataFrame(
        {
            "place": np.arange(1, len(names) + 1),
            "franchise_id": names[order],
            "wins": wins,
            "losses": losses,
            "win_pct": season.win_pct[0][order],
            "games_behind": ((wins[0] - wins) + (losses - losses[0])) / 2,
            "point_differential": season.total_margin[0][order].astype(int),
        }
    )
    named = [
        replace(
            step,
            values={str(names[team]): value for team, value in step.values.items()},
            kept=tuple(str(names[team]) for team in step.kept),
        )
        for step in trace
    ]
    return table, named
