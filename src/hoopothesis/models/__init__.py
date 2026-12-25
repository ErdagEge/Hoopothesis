"""Team-strength models behind one interface. See `base.Model`."""

from hoopothesis.models.base import (
    Lineups,
    Matchup,
    Model,
    PlayerRatings,
    Ratings,
    Results,
    Rosters,
    Slate,
)
from hoopothesis.models.players import Players
from hoopothesis.models.ratings import BradleyTerry, Efficiency, Elo, HomeOnly, Pythagorean

BASELINE = HomeOnly
# Best Brier score, log loss and margin error on 2022-2024. See docs/ARCHITECTURE.md, section 6.
PREFERRED = Players
MODELS: dict[str, type[Model]] = {
    model.name: model for model in (Players, Elo, Efficiency, Pythagorean, BradleyTerry, HomeOnly)
}

__all__ = [
    "BASELINE",
    "MODELS",
    "PREFERRED",
    "Lineups",
    "Matchup",
    "Model",
    "PlayerRatings",
    "Ratings",
    "Results",
    "Rosters",
    "Slate",
]
