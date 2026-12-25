"""Which parameters to use for which season.

The models' defaults were fitted on 2010-2021, so that later seasons could test them. A real
forecast should learn from every finished season, so these were refitted on 2010-2026 with
`hoopothesis tune --forecast`. Seasons they learned from always get the defaults instead.
Otherwise a past season would look easier to predict than it was.
"""

from hoopothesis.models import MODELS, Model
from hoopothesis.sim import SEASON_CHANGE_SD

FITTED_THROUGH = 2026

_PARAMETERS = {
    "Players": {
        "carry": 0.35,
        "preseason_sd": 2.0,
        "noise": 11.7,
        "newcomer_gap": 2.0,
        "memory": 7.3,
        "roster_sd": 3.8,
    },
    "Elo": {"carry": 0.51, "preseason_sd": 4.2, "noise": 11.8, "k": 30.6, "settled_sd": 2.6},
    "Efficiency": {"carry": 0.55, "preseason_sd": 4.2, "noise": 11.8},
    "Pythagorean": {"carry": 0.52, "preseason_sd": 4.0, "noise": 11.9, "exponent": 10.9},
    "Bradley-Terry": {"carry": 0.50, "preseason_sd": 4.2, "noise": 11.8},
    "Home court only": {"noise": 13.6},
}
_SEASON_CHANGE_SD = 2.0


def model_for(season: int, name: str) -> Model:
    """A model that learned nothing from the season it is about to predict."""
    return MODELS[name](**(_PARAMETERS[name] if season > FITTED_THROUGH else {}))


def season_change_for(season: int) -> float:
    """How much teams may change after a forecast is made, in points."""
    return _SEASON_CHANGE_SD if season > FITTED_THROUGH else SEASON_CHANGE_SD
