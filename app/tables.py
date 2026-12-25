"""Cached access to the clean tables. Every visitor shares one copy, so never change them."""

import pandas as pd
import streamlit as st

from hoopothesis.data import store

Version = tuple[tuple[str, float], ...]


@st.cache_resource(max_entries=1)
def _load(version: Version) -> dict[str, pd.DataFrame]:
    return {name: store.load(name) for name in store.TABLES}


def tables_version() -> Version:
    """Changes whenever any table does. Use it as the cache key for anything built from them."""
    paths = [path.resolve() for name in store.TABLES for path in store.files(name)]
    return tuple((str(path), path.stat().st_mtime) for path in paths)


def load_tables() -> dict[str, pd.DataFrame]:
    """All clean tables, reloaded only when the files change."""
    return _load(tables_version())


@st.cache_resource(max_entries=1)
def _player_names(version: Version) -> pd.Series:
    tables = _load(version)
    seen = pd.concat([tables["player_games"][["player_id", "name"]], tables["rosters"]])
    return seen.drop_duplicates("player_id", keep="last").set_index("player_id")["name"]


def player_names() -> pd.Series:
    """Every player's latest name, indexed by player ID."""
    return _player_names(tables_version())


PHASES = {"Regular season": "regular", "Playoffs": "playoffs"}


def season_names(season: int) -> pd.DataFrame:
    """Team names and abbreviations for one season, indexed by franchise."""
    teams = load_tables()["teams"]
    return teams[teams["season"] == season].set_index("franchise_id")
