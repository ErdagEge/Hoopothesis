"""The foundational models: a baseline and four ways to rate teams."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.special import expit, ndtri

from hoopothesis.models.base import LOGISTIC_TO_NORMAL, Model, Results, Slate


@dataclass
class HomeOnly(Model):
    """Baseline: every team is average, so only home court matters."""

    carry: float = 0.0
    preseason_sd: float = 0.0
    noise: float = 13.4

    name: ClassVar[str] = "Home court only"

    def begin(self) -> None: ...

    def learn(self, slate: Slate, results: Results) -> None: ...

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        teams = len(self.active)
        return np.zeros(teams), np.zeros((teams, teams))


@dataclass
class Elo(Model):
    """Ratings move after every game, by more for surprising and one-sided results."""

    carry: float = 0.51
    preseason_sd: float = 4.1
    noise: float = 11.7
    k: float = 31.6
    settled_sd: float = 2.5  # doubt that remains however many games are played, in points

    name: ClassVar[str] = "Elo"
    # Elo can't tell a random game from its own error, so it borrows these from Efficiency.
    fixed: ClassVar[tuple[str, ...]] = ("noise", "preseason_sd")
    reacts_through: ClassVar[str] = "k"

    @property
    def elo_per_point(self) -> float:
        """Makes Elo's own win probability agree with the one from points."""
        return LOGISTIC_TO_NORMAL * (400 / np.log(10)) / self.noise

    def begin(self) -> None:
        self._elo = 1500 + self.prior * self.elo_per_point

    def learn(self, slate: Slate, results: Results) -> None:
        home_edge = self.home_advantage * slate.home_court * self.elo_per_point
        gap = self._elo[slate.home] - self._elo[slate.away] + home_edge
        expected = 1 / (1 + 10 ** (-gap / 400))
        won = results.margin > 0
        winner_gap = np.where(won, gap, -gap)
        # FiveThirtyEight's basketball multiplier. The denominator stops strong teams from
        # gaining too much just because they win by more.
        size = (np.abs(results.margin) + 3) ** 0.8 / (7.5 + 0.006 * winner_gap)
        change = self.k * size * (won - expected)
        np.add.at(self._elo, slate.home, change)
        np.add.at(self._elo, slate.away, -change)

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        # Every game moves Elo by a similar amount, so its doubt stops shrinking at some point.
        doubt = np.maximum(self.covariance_from_games_played().diagonal(), self.settled_sd**2)
        return (self._elo - 1500) / self.elo_per_point, np.diag(doubt)


@dataclass
class Efficiency(Model):
    """Regression on margins at a common pace, which adjusts for every opponent at once."""

    carry: float = 0.55
    preseason_sd: float = 4.1
    noise: float = 11.7

    name: ClassVar[str] = "Efficiency"

    def reset(self, team_count: int) -> None:
        super().reset(team_count)
        self._possessions, self._games = 0.0, 0.0

    def begin(self) -> None:
        self._precision = np.diag(1 / self.prior_variance)
        self._weighted = self.prior / self.prior_variance
        # Last season's pace counts as ten games until this season's pace is known.
        if self._games:
            self._possessions, self._games = 10 * self._possessions / self._games, 10.0

    def learn(self, slate: Slate, results: Results) -> None:
        known = ~np.isnan(results.possessions)
        self._possessions += results.possessions[known].sum()
        self._games += known.sum()
        pace = self._possessions / self._games if self._games else 1.0
        # Without a box score, assume the game was played at the league's average pace.
        scale = np.where(known, pace / np.where(known, results.possessions, 1.0), 1.0)
        margin = results.margin * scale - self.home_advantage * slate.home_court

        design = np.zeros((len(margin), len(self.active)))
        rows = np.arange(len(margin))
        design[rows, slate.home], design[rows, slate.away] = 1, -1
        self._precision += design.T @ design / self.noise**2
        self._weighted += design.T @ margin / self.noise**2

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        covariance = np.linalg.inv(self._precision)
        return covariance @ self._weighted, covariance


@dataclass
class Pythagorean(Model):
    """The win rate implied by points scored and allowed, ignoring who the opponents were."""

    carry: float = 0.57
    preseason_sd: float = 4.0
    noise: float = 11.7
    exponent: float = 10.4

    name: ClassVar[str] = "Pythagorean"

    def begin(self) -> None:
        self._scored = np.zeros(len(self.active))
        self._allowed = np.zeros(len(self.active))

    def learn(self, slate: Slate, results: Results) -> None:
        for team, scored, allowed in (
            (slate.home, results.home_points, results.away_points),
            (slate.away, results.away_points, results.home_points),
        ):
            np.add.at(self._scored, team, scored)
            np.add.at(self._allowed, team, allowed)

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        has_played = self.played > 0
        ratio = np.divide(
            self._allowed, self._scored, out=np.ones_like(self._scored), where=has_played
        )
        win_rate = 1 / (1 + ratio**self.exponent)
        observed = self.noise * ndtri(win_rate)
        # Weigh this season against the preseason guess by how much each one tells us.
        covariance = self.covariance_from_games_played()
        weighted = self.prior / self.prior_variance + observed * self.played / self.noise**2
        return np.diag(covariance) * weighted, covariance


@dataclass
class BradleyTerry(Model):
    """Finds the strengths that best explain who beat whom, ignoring the scores."""

    carry: float = 0.49
    preseason_sd: float = 4.1
    noise: float = 11.7

    name: ClassVar[str] = "Bradley-Terry"

    def begin(self) -> None:
        self._design = np.zeros((0, len(self.active)))
        self._offset = np.zeros(0)
        self._won = np.zeros(0)
        self._strength = self.prior.copy()
        self._covariance = np.diag(self.prior_variance)

    def learn(self, slate: Slate, results: Results) -> None:
        design = np.zeros((len(slate.home), len(self.active)))
        rows = np.arange(len(slate.home))
        design[rows, slate.home], design[rows, slate.away] = 1, -1
        self._design = np.vstack([self._design, design])
        self._offset = np.append(self._offset, self.home_advantage * slate.home_court)
        self._won = np.append(self._won, results.margin > 0)
        self._solve()

    def _solve(self) -> None:
        """Newton's method, starting from yesterday's answer."""
        per_point = LOGISTIC_TO_NORMAL / self.noise  # log-odds per point of strength
        for _ in range(25):
            chance = expit(per_point * (self._design @ self._strength + self._offset))
            slope = per_point * self._design.T @ (self._won - chance)
            slope -= (self._strength - self.prior) / self.prior_variance
            weight = per_point**2 * chance * (1 - chance)
            precision = (self._design.T * weight) @ self._design + np.diag(1 / self.prior_variance)
            self._covariance = np.linalg.inv(precision)
            step = self._covariance @ slope
            self._strength = self._strength + step
            if np.abs(step).max() < 1e-6:
                return
        raise ArithmeticError("Bradley-Terry did not converge")

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        return self._strength, self._covariance
