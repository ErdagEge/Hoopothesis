"""Checks that must pass before clean tables are saved."""

import pandas as pd

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.data.teams import seasons, team_seasons


class DataError(ValueError):
    """The cleaned data contradicts something known to be true."""


def expected_regular_games(season: int) -> int:
    """Regular-season games the source should contain for a season."""
    row = seasons().loc[season]
    scheduled = row["teams"] * row["games_per_team"] // 2
    return int(scheduled - row["games_missing_from_source"])


def check_games(games: pd.DataFrame, waiting: int = 0) -> None:
    """Stop if anything is wrong. `waiting` games of the upcoming season may lack a new date."""
    problems = []
    if games["game_id"].duplicated().any():
        problems.append("duplicate game IDs")
    if (games["home"] == games["away"]).any():
        problems.append("a team plays itself")

    final = games[games["status"] == "final"]
    if final[["home_score", "away_score"]].isna().any(axis=None):
        problems.append("a completed game has no score")
    if (final["home_margin"] == 0).any():
        problems.append("a completed game is tied")

    regular = games[games["phase"] == "regular"]
    for season, count in regular.groupby("season").size().items():
        expected = expected_regular_games(season)
        may_miss = waiting if season == UPCOMING_SEASON else 0
        if not expected - may_miss <= count <= expected:
            problems.append(f"{season} has {count} regular-season games, expected {expected}")

    known = set(team_seasons()[["season", "franchise_id"]].itertuples(index=False, name=None))
    seen = set(zip(games["season"], games["home"], strict=True))
    in_range = {pair for pair in known if pair[0] in set(games["season"])}
    if seen != in_range:
        problems.append(f"teams don't match the reference list: {sorted(seen ^ in_range)}")

    if problems:
        raise DataError("; ".join(problems))
