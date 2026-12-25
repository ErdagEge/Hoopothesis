"""Save forecasts by date, so they can be checked once the games are played.

Each forecast is a folder, `forecasts/<season>/<date>/`, with `about.json` and one CSV per table.
They are plain text and live in the repository, so its history shows when each one was made.
Forecasts from before 2026-12-26 have no `players.csv`.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

ABOUT = "about.json"


def saved_days(root: Path, season: int) -> list[pd.Timestamp]:
    """The days with a saved forecast, oldest first."""
    found = sorted((root / str(season)).glob(f"[0-9]*/{ABOUT}"))
    return [pd.Timestamp(path.parent.name) for path in found]


def folder(root: Path, season: int, day: pd.Timestamp) -> Path:
    return root / str(season) / f"{day:%Y-%m-%d}"


def save(
    root: Path,
    season: int,
    day: pd.Timestamp,
    about: Mapping[str, Any],
    tables: Mapping[str, pd.DataFrame],
) -> Path:
    """Save one forecast. A day that already has one is never written again."""
    target = folder(root, season, day)
    if target.exists():
        raise FileExistsError(f"{target} already has a forecast, and saved forecasts never change.")
    # Write then rename, so an interrupted run never leaves half a forecast.
    partial = target.with_name(f".{target.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(partial / f"{name}.csv", index=False)
    (partial / ABOUT).write_text(json.dumps(about, indent=2) + "\n")
    partial.rename(target)
    return target


def load(
    root: Path, season: int, day: pd.Timestamp
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Read one forecast back: what it was made from, and its tables."""
    source = folder(root, season, day)
    tables = {}
    for path in sorted(source.glob("*.csv")):
        table = pd.read_csv(path, dtype={"game_id": str})
        if "date" in table:
            table["date"] = pd.to_datetime(table["date"])
        tables[path.stem] = table
    return json.loads((source / ABOUT).read_text()), tables
