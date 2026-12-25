"""Team identities.

Source IDs are not safe to join on. ESPN gives the 2027 Houston Comets (the relocated
Connecticut Sun) the ID of the original Comets, who folded after 2008. Identity is
therefore looked up by source ID *and* season, and history follows `franchise_id`.
"""

from functools import cache
from importlib import resources

import pandas as pd

from hoopothesis.config import UPCOMING_SEASON


def _reference(name: str) -> pd.DataFrame:
    with resources.files("hoopothesis.data.reference").joinpath(name).open() as file:
        return pd.read_csv(file)


@cache
def seasons() -> pd.DataFrame:
    """League size and games per team, indexed by season."""
    return _reference("seasons.csv").set_index("season")


@cache
def team_seasons() -> pd.DataFrame:
    """One row per franchise per season, with the name used that season."""
    teams = _reference("teams.csv")
    teams["last_season"] = teams["last_season"].fillna(UPCOMING_SEASON).astype(int)
    teams["season"] = [
        list(range(first, last + 1))
        for first, last in zip(teams["first_season"], teams["last_season"], strict=True)
    ]
    table = teams.explode("season").astype({"season": int})
    debut = table.groupby("franchise_id")["season"].transform("min")
    table["is_debut_season"] = (table["season"] == debut) & (debut > table["season"].min())
    columns = [
        "season",
        "franchise_id",
        "name",
        "abbreviation",
        "conference",
        "is_debut_season",
        "source_id",
    ]
    return table[columns].sort_values(["season", "franchise_id"], ignore_index=True)


def source_ids(season: int) -> list[int]:
    """ESPN's IDs for the teams of one season."""
    table = team_seasons()
    return sorted(table.loc[table["season"] == season, "source_id"].astype(int))


def franchise_ids(source_ids: pd.Series, season: pd.Series) -> pd.Series:
    """Map source team IDs to franchise IDs, failing loudly on anything unknown."""
    lookup = team_seasons().set_index(["source_id", "season"])["franchise_id"]
    keys = pd.MultiIndex.from_arrays([source_ids.astype(int), season.astype(int)])
    found = pd.Series(lookup.reindex(keys).to_numpy(), index=source_ids.index, dtype="object")
    if found.isna().any():
        unknown = sorted(set(keys[found.isna().to_numpy()]))
        raise ValueError(f"Unknown (team ID, season): {unknown}. Update reference/teams.csv.")
    return found
