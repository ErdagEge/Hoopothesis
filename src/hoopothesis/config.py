"""Project-wide settings."""

import os
from pathlib import Path

FIRST_SEASON = 2003
LAST_COMPLETED_SEASON = 2026
UPCOMING_SEASON = 2027

# The league moved from 20-minute halves with a 30-second shot clock to 10-minute
# quarters with a 24-second clock in 2006, so pace is only comparable from then on.
FIRST_MODERN_RULES_SEASON = 2006


def data_dir() -> Path:
    """Where raw snapshots and clean tables live. Override with HOOPOTHESIS_DATA."""
    return Path(os.environ.get("HOOPOTHESIS_DATA", "data"))


def published_dir() -> Path:
    """The clean tables kept in the repository. Override with HOOPOTHESIS_PUBLISHED."""
    return Path(os.environ.get("HOOPOTHESIS_PUBLISHED", "published"))


def forecasts_dir() -> Path:
    """Where dated forecasts are saved. Override with HOOPOTHESIS_FORECASTS."""
    return Path(os.environ.get("HOOPOTHESIS_FORECASTS", "forecasts"))
