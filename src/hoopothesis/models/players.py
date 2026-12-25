"""Team strength from the players who are on the team and have been playing lately."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from hoopothesis.models.base import Lineups, Model, Pace, PlayerRatings, Results, Slate

TEAM_MINUTES = 200.0  # five players for 40 minutes
ROTATION = 12  # only the players expected to play most count
NEWCOMER_MINUTES = 11.0  # what first-year players on opening-day rosters averaged in 2006-2021
DOUBTFUL_MINUTES = 100.0  # every player's record starts with this many minutes as a newcomer


def shares(minutes: np.ndarray) -> np.ndarray:
    """Each player's part of the team's minutes, with one row per team.

    A row adds up to less than 1 when too few players are expected to play. That matters in the
    winter, when a team may only have a few players under contract.
    """
    counted = minutes.copy()
    bench = np.argsort(-minutes, axis=1, kind="stable")[:, ROTATION:]
    np.put_along_axis(counted, bench, 0.0, axis=1)
    return counted / np.maximum(counted.sum(axis=1, keepdims=True), TEAM_MINUTES)


@dataclass
class Players(Model):
    """Every player carries a value from team to team, and results update the players.

    A value is in points per 40 minutes, compared with an average player. After each season a
    team's strength is shared out among its players: their box scores decide who did more, and
    the values add up to what the team achieved.
    """

    carry: float = 0.54  # weight of a season compared with the one after it
    preseason_sd: float = 1.96  # doubt about one player's value
    noise: float = 11.6
    newcomer_gap: float = 2.0  # how far below average a player new to the league is
    memory: float = 6.8  # games after which a game's minutes count for about a third as much
    roster_sd: float = 3.3  # extra doubt about a team until its opening-day roster is known

    name: ClassVar[str] = "Players"
    # Past seasons are always replayed with opening-day rosters, so games can't show this one.
    fixed: ClassVar[tuple[str, ...]] = ("roster_sd",)

    def reset(self, team_count: int, player_count: int = 0) -> None:
        super().reset(team_count, player_count)
        self._pace = Pace()
        # What earlier seasons said about each player.
        self._evidence, self._weight = np.zeros((2, player_count))
        self._past_minutes, self._past_games = np.zeros((2, player_count))
        # This season's totals.
        self._minutes, self._production = np.zeros((2, player_count, team_count))
        self._games = np.zeros(player_count)
        self._forget_season()

    def _forget_season(self) -> None:
        count = len(self._weight)
        self._recent_minutes, self._recent_games = np.zeros((2, count))
        self._slot = np.full(count, -1)  # each player's position in the estimate below
        self._value, self._doubt = np.zeros(0), np.zeros((0, 0))
        for total in (self._minutes, self._production, self._games):
            total[:] = 0

    def begin(self) -> None:
        self._review_season()
        self._forget_season()
        self._pace.new_season()
        start = self._evidence - DOUBTFUL_MINUTES * self.newcomer_gap
        self._start = start / (self._weight + DOUBTFUL_MINUTES)
        known = self._past_games > 0
        self._usual = np.full(len(known), NEWCOMER_MINUTES)
        self._usual[known] = self._past_minutes[known] / self._past_games[known]
        self._roster, self._settled = self.rosters.players.copy(), self.rosters.settled.copy()
        self._add(self._roster[self._roster >= 0])

    def _review_season(self) -> None:
        """Turn the season that just ended into evidence about its players."""
        team_minutes = self._minutes.sum(axis=0)
        teams = team_minutes > 0
        if not teams.any():
            return
        minutes, production = self._minutes[:, teams], self._production[:, teams]
        average = production.sum() / minutes.sum()
        rate = 40 * (np.divide(production, minutes, where=minutes > 0, out=minutes * 0) - average)
        part = minutes / team_minutes[teams]
        value = np.zeros(len(minutes))
        seen = self._slot >= 0
        value[seen] = self._value[self._slot[seen]]
        strength = 5 * value @ part
        strength -= strength.mean()
        # Teammates' rates only say who did more. The team's strength sets the level.
        credit = rate + strength / 5 - (part * rate).sum(axis=0)
        self._evidence = self.carry * self._evidence + (minutes * credit).sum(axis=1)
        self._weight = self.carry * self._weight + minutes.sum(axis=1)
        self._past_minutes = self.carry * self._past_minutes + minutes.sum(axis=1)
        self._past_games = self.carry * self._past_games + self._games

    def _add(self, players: np.ndarray) -> None:
        """Start following players who weren't on a team before."""
        new = np.unique(players[self._slot[players] < 0])
        size = len(self._value)
        self._slot[new] = np.arange(size, size + len(new))
        self._value = np.append(self._value, self._start[new])
        doubt = np.diag(np.full(size + len(new), self.preseason_sd**2))
        doubt[:size, :size] = self._doubt
        self._doubt = doubt

    def _lineups(self) -> tuple[np.ndarray, np.ndarray]:
        """How much each player's value counts for each team, and what open minutes cost it."""
        listed = self._roster >= 0
        # Recent minutes, with the usual minutes of earlier seasons counting as one game.
        expected = (self._usual + self._recent_minutes) / (1 + self._recent_games)
        part = shares(np.where(listed, expected[self._roster], 0.0))
        teams, places = np.nonzero(listed)
        design = np.zeros((len(self._roster), len(self._value)))
        design[teams, self._slot[self._roster[teams, places]]] = 5 * part[teams, places]
        # Newcomers are assumed to play the minutes that nobody else is expected to.
        open_part = np.where(listed.any(axis=1), 1 - part.sum(axis=1), 0.0)
        return design, -5 * self.newcomer_gap * open_part

    def learn(self, slate: Slate, results: Results) -> None:
        margin = self._pace.adjust(results) - self.home_advantage * slate.home_court
        lineups = results.lineups
        self._add(lineups.player[lineups.player >= 0])

        # Judge each game by who really played in it, or by who was expected to if that's unknown.
        expected, open_minutes = self._lineups()
        design = expected[slate.home] - expected[slate.away]
        margin = margin - (open_minutes[slate.home] - open_minutes[slate.away]) * ~lineups.complete
        design[lineups.complete] = self._who_played(lineups)[lineups.complete]

        # The regression that Efficiency uses, with players in place of teams.
        shared = self._doubt @ design.T
        spread = design @ shared + self.noise**2 * np.eye(len(margin))
        gain = np.linalg.solve(spread, shared.T).T
        self._value = self._value + gain @ (margin - design @ self._value)
        self._doubt = self._doubt - gain @ shared.T
        self._remember(slate, lineups)

    def _who_played(self, lineups: Lineups) -> np.ndarray:
        """How much each player's value counted in each game: plus for home, minus for away."""
        design = np.zeros((len(lineups.player), len(self._value)))
        games, sides, places = np.nonzero(lineups.player >= 0)
        team_minutes = np.maximum(lineups.minutes.sum(axis=2), 1.0)
        part = lineups.minutes[games, sides, places] / team_minutes[games, sides]
        slots = self._slot[lineups.player[games, sides, places]]
        np.add.at(design, (games, slots), np.where(sides == 0, 5, -5) * part)
        return design

    def _remember(self, slate: Slate, lineups: Lineups) -> None:
        """Note who was on each team, and for how long they played."""
        fade = np.exp(-1 / self.memory)
        for side, teams in enumerate((slate.home, slate.away)):
            for game, team in enumerate(teams):
                listed = lineups.player[game, side] >= 0
                if not listed.any():
                    continue
                players = lineups.player[game, side][listed]
                minutes = lineups.minutes[game, side][listed]
                self._recent_minutes[players] = fade * self._recent_minutes[players] + minutes
                self._recent_games[players] = fade * self._recent_games[players] + 1
                self._minutes[players, team] += minutes
                self._production[players, team] += lineups.production[game, side][listed]
                self._games[players] += minutes > 0
                self._roster[team] = -1
                self._roster[team, : len(players)] = players
                self._settled[team] = True

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        design, open_minutes = self._lineups()
        unsettled = np.where(self._settled, 0.0, self.roster_sd**2)
        covariance = design @ self._doubt @ design.T + np.diag(unsettled)
        return design @ self._value + open_minutes, covariance

    def players_now(self) -> PlayerRatings:
        design, open_minutes = self._lineups()
        strength = design @ self._value + open_minutes
        average = strength[self.active].mean() / 5 if self.active.any() else 0.0
        teams, places = np.nonzero(self._roster >= 0)
        players = self._roster[teams, places]
        slots = self._slot[players]
        return PlayerRatings(
            players, teams, 40 * design[teams, slots], self._value[slots] - average
        )
