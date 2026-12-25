"""Checks that must pass before clean tables are saved."""

import pandas as pd

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.data.teams import seasons, team_seasons

FULL_PLAYER_BOXES_FROM = 2009
ENOUGH_MINUTES = 150  # per team and game. A full game has 200, and early box scores add up to 190


class DataError(ValueError):
    """The cleaned data contradicts something known to be true."""


def expected_regular_games(season: int) -> int:
    """Regular-season games the source should contain for a season."""
    row = seasons().loc[season]
    scheduled = row["teams"] * row["games_per_team"] // 2
    return int(scheduled - row["games_missing_from_source"])


def check_games(games: pd.DataFrame, canceled: int = 0) -> None:
    """Stop if anything is wrong. The upcoming season may be short by its canceled games."""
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
        may_miss = canceled if season == UPCOMING_SEASON else 0
        if not expected - may_miss <= count <= expected:
            problems.append(f"{season} has {count} regular-season games, expected {expected}")

    known = set(team_seasons()[["season", "franchise_id"]].itertuples(index=False, name=None))
    seen = set(zip(games["season"], games["home"], strict=True))
    in_range = {pair for pair in known if pair[0] in set(games["season"])}
    if seen != in_range:
        problems.append(f"teams don't match the reference list: {sorted(seen ^ in_range)}")

    if problems:
        raise DataError("; ".join(problems))


def check_players(games: pd.DataFrame, player_games: pd.DataFrame, rosters: pd.DataFrame) -> None:
    """Stop if box scores are missing, or if a team has no players.

    Box scores can arrive a day late, so the season under way isn't checked for them.
    """
    problems = []
    minutes = player_games.groupby(["game_id", "franchise_id"])["minutes"].sum()
    complete = (minutes > ENOUGH_MINUTES).groupby("game_id").sum() == 2
    checked = games["season"].between(FULL_PLAYER_BOXES_FROM, UPCOMING_SEASON - 1)
    final = games[games["status"].eq("final") & checked]
    share = final["game_id"].map(complete).eq(True).groupby(final["season"]).mean()
    for season, known in share[share < 0.98].items():
        problems.append(f"only {known:.0%} of {season} games have both teams' player minutes")

    teams = team_seasons()
    empty = set(teams.loc[teams["season"] == UPCOMING_SEASON, "franchise_id"])
    empty -= set(rosters["franchise_id"])
    if empty:
        problems.append(f"no players on the rosters of {sorted(empty)}")
    if problems:
        raise DataError("; ".join(problems))
