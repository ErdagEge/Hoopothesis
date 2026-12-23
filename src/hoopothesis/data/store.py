"""Build, save and read the clean tables."""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from hoopothesis.config import data_dir
from hoopothesis.data import clean, validate
from hoopothesis.data.download import latest
from hoopothesis.data.sources import SCHEDULES, TEAM_BOXES, UPCOMING_SCHEDULE

TABLES = ("games", "team_games", "teams")


def build(root: Path | None = None, as_of: date | None = None) -> dict[str, pd.DataFrame]:
    """Clean the raw snapshots, validate the result and save it.

    `as_of` rebuilds from the snapshots available on an earlier date.
    """
    root = root or data_dir()
    raw = root / "raw"
    schedules = [
        pd.read_parquet(latest(raw, SCHEDULES, key, as_of), columns=clean.RAW_GAME_COLUMNS)
        for key in SCHEDULES.keys
    ]
    schedules += [
        clean.parse_espn_schedule(
            json.loads(latest(raw, UPCOMING_SCHEDULE, key, as_of).read_text())
        )
        for key in UPCOMING_SCHEDULE.keys
    ]
    boxes = [
        pd.read_parquet(latest(raw, TEAM_BOXES, key, as_of), columns=clean.RAW_BOX_COLUMNS)
        for key in TEAM_BOXES.keys
    ]

    games = clean.build_games(pd.concat(schedules, ignore_index=True))
    validate.check_games(games)
    tables = {
        "games": games,
        "team_games": clean.build_team_games(games, pd.concat(boxes, ignore_index=True)),
        "teams": clean.build_teams(),
    }
    (root / "clean").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(root / "clean" / f"{name}.parquet", index=False)
    return tables


def load(name: str, root: Path | None = None) -> pd.DataFrame:
    """Read one clean table."""
    if name not in TABLES:
        raise KeyError(f"Unknown table {name!r}. Choose from {TABLES}.")
    path = (root or data_dir()) / "clean" / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run hoopothesis refresh`.")
    return pd.read_parquet(path)
