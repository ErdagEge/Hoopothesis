"""Cached access to the saved forecasts."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from hoopothesis.config import forecasts_dir
from hoopothesis.data import archive

Saved = dict[pd.Timestamp, tuple[dict[str, Any], dict[str, pd.DataFrame]]]


# Saved forecasts never change, so the list of days says everything about them.
@st.cache_data(show_spinner="Reading saved forecasts...", max_entries=2)
def _load(root: Path, season: int, days: tuple[pd.Timestamp, ...]) -> Saved:
    return {day: archive.load(root, season, day) for day in days}


def load_saved(season: int) -> Saved:
    """Every saved forecast of a season, oldest first."""
    root = forecasts_dir()
    return _load(root.resolve(), season, tuple(archive.saved_days(root, season)))
