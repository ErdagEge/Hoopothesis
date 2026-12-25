"""Play out the rest of a season many times.

Each simulated season draws one set of team strengths and keeps it to the end. A team the model
has misjudged is then misjudged in every game, as it would be in reality. Drawing each game
separately would make season totals look far more certain than they are.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from hoopothesis.league.playoffs import PlayoffFormat, Round, play_bracket
from hoopothesis.league.standings import Season, rank, tally
from hoopothesis.models import Ratings
from hoopothesis.sim.scenario import NO_CHANGES, Scenario

# Teams change after a forecast is made, through injuries, trades and form. Without this
# allowance, in points, win ranges are too narrow. Fitted on win totals from 2010-2021.
SEASON_CHANGE_SD = 1.75

_BLOCK = 1000  # seasons to play at once. It saves memory and has no effect on the results.


@dataclass(frozen=True)
class SeasonState:
    """A season on one morning: results so far, and the games still to come.

    Teams are numbered by their position in `teams`. The arrays have one entry per
    regular-season game.
    """

    season: int
    teams: np.ndarray  # franchise IDs
    game_id: np.ndarray
    date: np.ndarray
    home: np.ndarray
    away: np.ndarray
    home_court: np.ndarray  # 1.0, or 0.0 at a neutral site
    played: np.ndarray
    margin: np.ndarray  # home margin, 0 until played
    home_win: np.ndarray  # False until played
    playoff_wins: np.ndarray  # (teams, teams), wins so far for the row's team over the column's


def season_state(games: pd.DataFrame, as_of: pd.Timestamp | None = None) -> SeasonState:
    """Read one season from the clean `games` table.

    `as_of` hides every result from that date onward, to replay a past season as it unfolded. A
    postponed game without a new date is assumed to be played on the last day.
    """
    if games["season"].nunique() != 1:
        raise ValueError("season_state needs games from exactly one season")
    known = games["home_win"].notna()
    if as_of is not None:
        known &= games["date"] < as_of
    is_regular = games["phase"].eq("regular")
    regular, played = games[is_regular], known[is_regular].to_numpy()
    teams = np.unique(regular[["home", "away"]].to_numpy(dtype=str))

    def numbers(table: pd.DataFrame, side: str) -> np.ndarray:
        return np.searchsorted(teams, table[side].to_numpy(dtype=str))

    playoffs = games[games["phase"].eq("playoffs") & known]
    playoff_wins = np.zeros((len(teams), len(teams)))
    home, away = numbers(playoffs, "home"), numbers(playoffs, "away")
    won = playoffs["home_win"].to_numpy(dtype=bool)
    np.add.at(playoff_wins, (np.where(won, home, away), np.where(won, away, home)), 1)

    margin = regular["home_margin"].to_numpy(dtype=float, na_value=0.0)
    home_win = regular["home_win"].fillna(False).to_numpy(dtype=bool)
    date = regular["date"].mask(regular["status"] == "postponed", regular["date"].max())
    return SeasonState(
        season=int(games["season"].iloc[0]),
        teams=teams,
        game_id=regular["game_id"].to_numpy(dtype=str),
        date=date.to_numpy(dtype="datetime64[ns]"),
        home=numbers(regular, "home"),
        away=numbers(regular, "away"),
        home_court=(~regular["neutral"]).to_numpy(dtype=float),
        played=played,
        margin=np.where(played, margin, 0.0),
        home_win=home_win & played,
        playoff_wins=playoff_wins,
    )


@dataclass(frozen=True)
class Simulation:
    """What happened in each simulated season. Arrays have a row per season, a column per team."""

    teams: np.ndarray
    rounds: tuple[str, ...]  # playoff rounds, in order
    wins: np.ndarray
    place: np.ndarray  # 1 for the best record
    reached: np.ndarray  # 0 if out, 1 for the first round played... and one more for the title

    def __len__(self) -> int:
        return len(self.wins)

    @property
    def champions(self) -> np.ndarray:
        return self.reached == len(self.rounds) + 1

    def win_range(self, share: float) -> tuple[np.ndarray, np.ndarray]:
        """Each team's lowest and highest wins, leaving equal parts of the seasons outside.

        Wins are whole numbers, so a range holds at least `share` of the seasons, often more.
        """
        tail = (1 - share) / 2
        low, high = np.quantile(self.wins, [tail, 1 - tail], axis=0, method="nearest")
        return low.astype(int), high.astype(int)

    def odds(self) -> pd.DataFrame:
        """Chances for each team, best title odds first, with 80% win ranges."""
        low, high = self.win_range(0.8)
        table = pd.DataFrame(
            {
                "team": self.teams,
                "wins": self.wins.mean(axis=0),
                "wins_low": low,
                "wins_high": high,
                "top_seed": (self.place == 1).mean(axis=0),
            }
        )
        if self.rounds:
            table["playoffs"] = (self.reached > 0).mean(axis=0)
            for name in ("Semifinals", "Finals"):
                needed = self.rounds.index(name) + 1
                table[name.lower()] = (self.reached >= needed).mean(axis=0)
            table["title"] = self.champions.mean(axis=0)
            order = ["title", "finals", "playoffs", "wins"]
        else:
            order = ["wins"]
        return table.sort_values(order, ascending=False, ignore_index=True)

    def places(self) -> pd.DataFrame:
        """Chance of finishing in each place: a row per team, a column per place."""
        count = len(self.teams)
        chance = [(self.place == place).mean(axis=0) for place in range(1, count + 1)]
        return pd.DataFrame(np.transpose(chance), self.teams, range(1, count + 1))

    def win_totals(self) -> pd.DataFrame:
        """Chance of each win total: a row per team, a column per number of wins."""
        totals = range(int(self.wins.min()), int(self.wins.max()) + 1)
        chance = [(self.wins == total).mean(axis=0) for total in totals]
        return pd.DataFrame(np.transpose(chance), self.teams, totals)


def simulation_error(chance: np.ndarray | float, count: int) -> np.ndarray | float:
    """Standard error of a chance that was estimated from `count` simulated seasons."""
    return np.sqrt(chance * (1 - chance) / count)


def simulate(
    state: SeasonState,
    ratings: Ratings,
    rules: PlayoffFormat | None,
    *,
    count: int = 10_000,
    seed: int = 0,
    scenario: Scenario = NO_CHANGES,
    season_change: float = SEASON_CHANGE_SD,
) -> Simulation:
    """Play out the rest of the season `count` times.

    `ratings` must cover the teams in `state`, in the same order. Without playoff `rules`, only
    the regular season is played. The same seed gives the same luck in every game, so two
    scenarios differ only because of what was changed.
    """
    if len(ratings.strength) != len(state.teams):
        raise ValueError("ratings and state must cover the same teams")
    # Separate streams, so that using more luck in one place doesn't shift it elsewhere.
    strength_luck, game_luck, tie_luck, playoff_luck = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)
    )
    home_advantage = ratings.home_advantage
    if scenario.home_advantage is not None:
        home_advantage = scenario.home_advantage
    strength = ratings.sample(count, strength_luck)
    strength = strength + season_change * strength_luck.standard_normal(strength.shape)

    table = _regular_season(state, strength, home_advantage, ratings.noise, scenario, game_luck)
    order = rank(table, tie_luck)
    rows = np.arange(count)[:, None]
    place = np.empty_like(order)
    place[rows, order] = np.arange(1, len(state.teams) + 1)
    wins = table.wins.sum(axis=2).astype(int)
    reached = np.zeros_like(order)
    if rules is None:
        return Simulation(state.teams, (), wins, place, reached)

    strength = strength + scenario.playoff_points(state.teams)
    # In 2020 everything was played at one site, playoffs included.
    home_edge = home_advantage if state.home_court.any() else 0.0

    def decide(playoff_round: Round, higher: np.ndarray, lower: np.ndarray) -> np.ndarray:
        """Play every game of each series. The winner of most games also gets there first."""
        hosts = np.array([1 if host == "H" else -1 for host in playoff_round.hosts])
        luck = playoff_luck.standard_normal((*higher.shape, len(hosts)))
        gap = strength[rows, higher] - strength[rows, lower]
        won = gap[..., None] + home_edge * hosts + ratings.noise * luck > 0
        so_far = state.playoff_wins[higher, lower], state.playoff_wins[lower, higher]
        to_come = np.arange(len(hosts)) >= (so_far[0] + so_far[1])[..., None]
        return so_far[0] + (won & to_come).sum(axis=2) > len(hosts) / 2

    results = play_bracket(order, rules, decide)
    for number, result in enumerate(results, 1):
        reached[rows, result.higher_team] = number
        reached[rows, result.lower_team] = number
    reached[rows, results[-1].winner] = len(results) + 1
    names = tuple(r.name for r in rules.rounds)
    return Simulation(state.teams, names, wins, place, reached)


def _regular_season(
    state: SeasonState,
    strength: np.ndarray,
    home_advantage: float,
    noise: float,
    scenario: Scenario,
    luck: np.random.Generator,
) -> Season:
    """Every team's results against every other: real ones where played, simulated elsewhere."""
    ahead = np.flatnonzero(~state.played)
    home, away = state.home[ahead], state.away[ahead]
    change = scenario.points(state.teams, state.date[ahead])
    games = np.arange(len(ahead))
    fixed = change[games, home] - change[games, away] + home_advantage * state.home_court[ahead]

    count, teams = strength.shape
    wins, margins = np.empty((2, count, teams, teams))
    for start in range(0, count, _BLOCK):
        block = slice(start, start + _BLOCK)
        expected = strength[block][:, home] - strength[block][:, away] + fixed
        margin, home_win = _play(state, ahead, expected, noise, scenario, luck)
        results = tally(state.home, state.away, margin, home_win, teams)
        wins[block], margins[block] = results.wins, results.margin
    return Season(wins, margins, results.games)


def _play(
    state: SeasonState,
    ahead: np.ndarray,
    expected: np.ndarray,
    noise: float,
    scenario: Scenario,
    luck: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Home margins and home wins for every game, given what to expect in the ones `ahead`."""
    home, away = state.home[ahead], state.away[ahead]
    margins = expected + noise * luck.standard_normal(expected.shape)
    for game, franchise in scenario.locked.items():
        found = np.flatnonzero(state.game_id[ahead] == game)
        if not found.size:
            continue  # already played, so the real result stands
        column = found[0]
        sides = {state.teams[home[column]]: True, state.teams[away[column]]: False}
        margins[:, column] = _lock(
            expected[:, column], margins[:, column], noise, home_wins=sides[franchise]
        )

    margin = np.broadcast_to(state.margin, (len(expected), len(state.margin))).copy()
    home_win = np.broadcast_to(state.home_win, margin.shape).copy()
    # Games can't be tied, so a margin that rounds to 0 becomes a one-point win.
    margin[:, ahead] = np.copysign(np.maximum(1, np.rint(np.abs(margins))), margins)
    home_win[:, ahead] = margins > 0
    return margin, home_win


def _lock(expected, margin, noise: float, *, home_wins: bool) -> np.ndarray:
    """Turn each margin into a win for one side, keeping how lucky each side was.

    The result follows the model's own spread of margins, given that this side wins.
    """
    luck = ndtr((margin - expected) / noise)
    away_chance = ndtr(-expected / noise)
    if home_wins:
        luck = away_chance + luck * (1 - away_chance)
    else:
        luck = luck * away_chance
    locked = expected + noise * ndtri(np.clip(luck, 1e-12, 1 - 1e-12))
    return np.maximum(locked, 1e-9) if home_wins else np.minimum(locked, -1e-9)
