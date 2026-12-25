"""What every team-strength model shares.

A model sees the season one day at a time. It rates the teams, the day's games are predicted
from those ratings, and only then does it receive the results. Strengths are always in points
relative to an average team, so any model can be compared with, or swapped for, any other.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from typing import ClassVar

import numpy as np
from scipy.special import ndtr

# A logistic curve and a normal curve almost coincide when one is stretched by this much.
LOGISTIC_TO_NORMAL = 1.7

HOME_ADVANTAGE_HALF_LIFE = 3.0  # seasons
EXPANSION_SD = 5.0
FIRST_EXPANSION_GUESS = -5.0


@dataclass(frozen=True)
class Slate:
    """One day's games, with only what is known before they start. Teams are numbers."""

    home: np.ndarray
    away: np.ndarray
    home_court: np.ndarray  # 1.0, or 0.0 at a neutral site

    def only(self, games: np.ndarray) -> "Slate":
        """Some of the day's games."""
        return Slate(self.home[games], self.away[games], self.home_court[games])


@dataclass(frozen=True)
class Results:
    """What happened in the games of a slate."""

    home_points: np.ndarray
    away_points: np.ndarray
    possessions: np.ndarray  # per team, NaN without a full box score
    regular_season: np.ndarray

    @property
    def margin(self) -> np.ndarray:
        return self.home_points - self.away_points


@dataclass(frozen=True)
class Matchup:
    """One game's prediction, in the parts that add up to it. All in points."""

    home_strength: float
    away_strength: float
    home_advantage: float
    spread: float

    @property
    def expected_margin(self) -> float:
        return self.home_strength - self.away_strength + self.home_advantage

    @property
    def home_win_probability(self) -> float:
        return float(ndtr(self.expected_margin / self.spread))

    def density(self, margins: np.ndarray) -> np.ndarray:
        """How likely each final margin is, relative to the others."""
        z = (margins - self.expected_margin) / self.spread
        return np.exp(-(z**2) / 2) / (self.spread * np.sqrt(2 * np.pi))


@dataclass(frozen=True)
class Ratings:
    """A model's view of the league on one day."""

    strength: np.ndarray  # (teams,) in points
    covariance: np.ndarray  # (teams, teams), how unsure the model is about them
    home_advantage: float  # points
    noise: float  # SD of one game's margin when both strengths are known

    def expected_margin(self, slate: Slate) -> np.ndarray:
        gap = self.strength[slate.home] - self.strength[slate.away]
        return gap + self.home_advantage * slate.home_court

    def spread(self, slate: Slate) -> np.ndarray:
        """SD of the margin, counting both the game's randomness and doubt about the teams."""
        h, a, cov = slate.home, slate.away, self.covariance
        return np.sqrt(self.noise**2 + cov[h, h] + cov[a, a] - 2 * cov[h, a])

    def win_probability(self, slate: Slate) -> np.ndarray:
        """Chance that the home team wins."""
        return ndtr(self.expected_margin(slate) / self.spread(slate))

    def subset(self, teams: np.ndarray) -> "Ratings":
        """The same ratings for some of the teams, in the given order."""
        covariance = self.covariance[np.ix_(teams, teams)]
        return Ratings(self.strength[teams], covariance, self.home_advantage, self.noise)

    def matchup(self, home: int, away: int, *, neutral: bool = False) -> Matchup:
        """The prediction for a single game between two teams."""
        slate = Slate(np.array([home]), np.array([away]), np.array([float(not neutral)]))
        return Matchup(
            float(self.strength[home]),
            float(self.strength[away]),
            0.0 if neutral else self.home_advantage,
            float(self.spread(slate)[0]),
        )

    def sample(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """Plausible sets of team strengths, one row each."""
        return rng.multivariate_normal(self.strength, self.covariance, count, method="eigh")


@dataclass
class Model(ABC):
    """Preseason ratings and home advantage. Subclasses decide how results change ratings.

    The parameters are fitted by `hoopothesis tune`.
    """

    carry: float  # share of last season's strength kept over the winter
    preseason_sd: float  # doubt about a returning team's preseason strength, in points
    noise: float  # SD of one game's margin when both strengths are known, in points

    name: ClassVar[str]
    fixed: ClassVar[tuple[str, ...]] = ()  # parameters that tuning leaves alone
    reacts_through: ClassVar[str] = "preseason_sd"  # what decides how fast ratings move

    def with_sensitivity(self, factor: float) -> "Model":
        """The same model, reacting to new results `factor` times as strongly.

        Ratings that start from a preseason guess react through how much that guess is trusted:
        it counts as (noise / preseason_sd) ** 2 games.
        """
        change = np.sqrt(factor) if self.reacts_through == "preseason_sd" else factor
        value = getattr(self, self.reacts_through) * float(change)
        return replace(self, **{self.reacts_through: value})

    def reset(self, team_count: int) -> None:
        """Forget everything. Called once, before the first season."""
        self.active = np.zeros(team_count, dtype=bool)
        self._seen = np.zeros(team_count, dtype=bool)
        self._debuts = np.zeros(team_count, dtype=bool)
        self._expansion_strengths = [FIRST_EXPANSION_GUESS]
        self._home_total = self._home_weight = 0.0
        self.played = np.zeros(team_count)

    def start_season(self, active: np.ndarray, debuts: np.ndarray) -> None:
        """Pull last season's strengths toward average and place any new teams."""
        previous = self.ratings().strength if self.active.any() else np.zeros(len(active))
        self._expansion_strengths += previous[self._debuts].tolist()

        prior = np.where(self._seen, self.carry * previous, 0.0)
        prior[debuts] = np.mean(self._expansion_strengths)
        prior[~active] = 0.0
        prior[active] -= prior[active].mean()

        self._seen |= active
        self.active, self._debuts = active, debuts
        self.played = np.zeros(len(active))
        self.prior = prior
        self.prior_variance = np.where(debuts, EXPANSION_SD, self.preseason_sd) ** 2
        decay = 0.5 ** (1 / HOME_ADVANTAGE_HALF_LIFE)
        self._home_total *= decay
        self._home_weight *= decay
        self.begin()

    def update(self, slate: Slate, results: Results) -> None:
        """Learn from one day's results."""
        self.learn(slate, results)
        np.add.at(self.played, slate.home, 1)
        np.add.at(self.played, slate.away, 1)
        # In the playoffs the better team hosts more often, so those games would mislead.
        count = (slate.home_court > 0) & results.regular_season
        self._home_total += results.margin[count].sum()
        self._home_weight += count.sum()

    @property
    def home_advantage(self) -> float:
        """Average home margin, with recent seasons counting more."""
        return self._home_total / self._home_weight if self._home_weight else 0.0

    def ratings(self) -> Ratings:
        strength, covariance = self.estimate()
        centered = np.where(self.active, strength - strength[self.active].mean(), 0.0)
        return Ratings(centered, covariance, self.home_advantage, self.noise)

    def covariance_from_games_played(self) -> np.ndarray:
        """Doubt that shrinks with games played, for models without their own estimate.

        This is the usual result for averaging noisy games together with a preseason guess.
        """
        return np.diag(1 / (1 / self.prior_variance + self.played / self.noise**2))

    @property
    def parameters(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @abstractmethod
    def begin(self) -> None:
        """Set up a new season from `self.prior` and `self.prior_variance`."""

    @abstractmethod
    def learn(self, slate: Slate, results: Results) -> None:
        """Take in one day's results."""

    @abstractmethod
    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        """Current strengths and their covariance, in points."""
