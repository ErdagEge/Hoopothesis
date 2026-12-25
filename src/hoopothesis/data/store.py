"""Build, save and read the clean tables."""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from hoopothesis.config import UPCOMING_SEASON, data_dir, published_dir
from hoopothesis.data import clean, validate
from hoopothesis.data.download import latest_files
from hoopothesis.data.sources import (
    PLAYER_BOXES,
    ROSTERS,
    SCHEDULES,
    TEAM_BOXES,
    UPCOMING_SCHEDULE,
)

TABLES = ("games", "team_games", "teams", "player_games", "rosters")


def build(root: Path | None = None, as_of: date | None = None) -> dict[str, pd.DataFrame]:
    """Clean the raw snapshots, validate the result and save it.

    `as_of` rebuilds from the snapshots available on an earlier date.
    """
    root = root or data_dir()
    raw = root / "raw"
    schedules = [
        pd.read_parquet(path, columns=clean.RAW_GAME_COLUMNS)
        for path in latest_files(raw, SCHEDULES, as_of)
    ]
    schedules += [
        clean.parse_espn_schedule(json.loads(path.read_text()))
        for path in latest_files(raw, UPCOMING_SCHEDULE, as_of)
    ]
    boxes = [
        pd.read_parquet(path, columns=clean.RAW_BOX_COLUMNS)
        for path in latest_files(raw, TEAM_BOXES, as_of)
    ]

    players = [
        pd.read_parquet(path, columns=clean.RAW_PLAYER_COLUMNS)
        for path in latest_files(raw, PLAYER_BOXES, as_of)
    ]
    rosters = [
        clean.parse_espn_roster(json.loads(path.read_text()), UPCOMING_SEASON)
        for path in latest_files(raw, ROSTERS, as_of)
    ]

    raw_games = pd.concat([table for table in schedules if len(table)], ignore_index=True)
    games = clean.build_games(raw_games)
    validate.check_games(games, canceled=clean.canceled(raw_games, UPCOMING_SEASON))
    tables = {
        "games": games,
        "team_games": clean.build_team_games(games, pd.concat(boxes, ignore_index=True)),
        "teams": clean.build_teams(),
        "player_games": clean.build_player_games(games, pd.concat(players, ignore_index=True)),
        "rosters": pd.concat(rosters, ignore_index=True),
    }
    validate.check_players(tables["games"], tables["player_games"], tables["rosters"])
    (root / "clean").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(root / "clean" / f"{name}.parquet", index=False)
    return tables


def files(name: str, root: Path | None = None) -> list[Path]:
    """Where a table is: among the tables built here, or in the repository if none were."""
    if name not in TABLES:
        raise KeyError(f"Unknown table {name!r}. Choose from {TABLES}.")
    built = (root or data_dir()) / "clean"
    if root is None and not built.exists():
        return _published(name)
    return [built / f"{name}.parquet"]


def load(name: str, root: Path | None = None) -> pd.DataFrame:
    """Read one clean table."""
    paths = files(name, root)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `uv run hoopothesis refresh`.")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def _published(name: str) -> list[Path]:
    return [published_dir() / f"{name}.{part}.parquet" for part in ("past", "upcoming")]


def publish(root: Path | None = None) -> list[Path]:
    """Copy the built tables to the repository, so the app runs without downloading anything.

    The upcoming season gets its own small files, because those change with every game day.
    Returns the files that changed.
    """
    changed = []
    for name in TABLES:
        table = load(name, root or data_dir())
        upcoming = table["season"] >= UPCOMING_SEASON
        parts = [table[~upcoming], table[upcoming]]
        if not pd.concat(parts, ignore_index=True).equals(table):
            raise ValueError(f"{name} must be sorted by season to be published.")
        for path, part in zip(_published(name), parts, strict=True):
            part = part.reset_index(drop=True)
            if path.exists() and pd.read_parquet(path).equals(part):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            part.to_parquet(path, index=False)
            changed.append(path)
    return changed
