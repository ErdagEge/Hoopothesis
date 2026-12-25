"""What-if changes to apply before simulating a season."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Adjustment:
    """Make a team better or worse by some points, for all or part of the season.

    `end` is the last day it applies. Without one, it lasts through the playoffs.
    """

    team: str
    points: float
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None


@dataclass(frozen=True)
class Scenario:
    """Changes to games that haven't been played yet. Finished games never change."""

    home_advantage: float | None = None  # points, replacing the model's own estimate
    adjustments: tuple[Adjustment, ...] = ()
    locked: Mapping[str, str] = field(default_factory=dict)  # game ID -> winning franchise

    def points(self, teams: np.ndarray, dates: np.ndarray) -> np.ndarray:
        """Points to add to each team (columns) on each date (rows)."""
        total = np.zeros((len(dates), len(teams)))
        for change in self.adjustments:
            on = np.ones(len(dates), dtype=bool)
            if change.start is not None:
                on &= dates >= np.datetime64(change.start)
            if change.end is not None:
                on &= dates <= np.datetime64(change.end)
            total[np.ix_(on, teams == change.team)] += change.points
        return total

    def playoff_points(self, teams: np.ndarray) -> np.ndarray:
        """Points to add to each team in the playoffs."""
        lasting = [change for change in self.adjustments if change.end is None]
        return np.array([sum(c.points for c in lasting if c.team == team) for team in teams])


NO_CHANGES = Scenario()
