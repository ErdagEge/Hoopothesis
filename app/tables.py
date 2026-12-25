"""Cached access to the clean tables."""

from pathlib import Path

import pandas as pd
import streamlit as st

from hoopothesis.config import data_dir
from hoopothesis.data import store


@st.cache_data
def _load(root: Path, modified: tuple[float, ...]) -> dict[str, pd.DataFrame]:
    return {name: store.load(name, root) for name in store.TABLES}


def tables_version() -> tuple[Path, tuple[float, ...]]:
    """Changes whenever any table does. Use it as the cache key for anything built from them."""
    root = data_dir()
    paths = [root / "clean" / f"{name}.parquet" for name in store.TABLES]
    return root, tuple(path.stat().st_mtime for path in paths)


def load_tables() -> dict[str, pd.DataFrame]:
    """All clean tables, reloaded only when the files change."""
    return _load(*tables_version())


@st.cache_data
def _player_names(root: Path, modified: tuple[float, ...]) -> pd.Series:
    tables = _load(root, modified)
    seen = pd.concat([tables["player_games"][["player_id", "name"]], tables["rosters"]])
    return seen.drop_duplicates("player_id", keep="last").set_index("player_id")["name"]


def player_names() -> pd.Series:
    """Every player's latest name, indexed by player ID."""
    return _player_names(*tables_version())


PHASES = {"Regular season": "regular", "Playoffs": "playoffs"}


def season_names(season: int) -> pd.DataFrame:
    """Team names and abbreviations for one season, indexed by franchise."""
    teams = load_tables()["teams"]
    return teams[teams["season"] == season].set_index("franchise_id")
