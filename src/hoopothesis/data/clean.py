"""Turn raw source files into the clean tables everything else uses.

These functions are pure: tables in, tables out. Each known problem in the raw data has
an explicit rule here and a test in tests/test_clean.py.
"""

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.data.teams import franchise_ids, seasons, team_seasons

RAW_GAME_COLUMNS = [
    "game_id",
    "season",
    "season_type",
    "type_abbreviation",
    "status_type_name",
    "status_type_completed",
    "status_period",
    "format_regulation_periods",
    "game_date",
    "neutral_site",
    "venue_full_name",
    "home_id",
    "away_id",
    "home_score",
    "away_score",
]

RAW_BOX_COLUMNS = [
    "game_id",
    "team_id",
    "team_score",
    "field_goals_made",
    "field_goals_attempted",
    "three_point_field_goals_made",
    "free_throws_made",
    "free_throws_attempted",
    "offensive_rebounds",
    "defensive_rebounds",
    "turnovers",
    "total_turnovers",
]

RAW_PLAYER_COLUMNS = [
    "game_id",
    "team_id",
    "athlete_id",
    "athlete_display_name",
    "minutes",
    "points",
    "field_goals_attempted",
    "three_point_field_goals_made",
    "free_throws_attempted",
    "offensive_rebounds",
    "defensive_rebounds",
    "assists",
    "steals",
    "blocks",
    "turnovers",
    "fouls",
]

# What each action is worth in points. These are Box Plus/Minus 2.0's weights, halfway between
# its values for guards and centers: https://www.basketball-reference.com/about/bpm2.html
PRODUCTION_WEIGHTS = {
    "points": 0.86,
    "three_point_field_goals_made": 0.389,
    "field_goals_attempted": -0.67,
    "free_throws_attempted": -0.2945,
    "offensive_rebounds": 0.397,
    "defensive_rebounds": 0.1485,
    "assists": 0.807,
    "steals": 1.1885,
    "blocks": 1.015,
    "turnovers": -0.964,
    "fouls": -0.367,
}

_PRESEASON, _REGULAR, _PLAYOFFS = 1, 2, 3
_POSTPONED, _CANCELED = "STATUS_POSTPONED", "STATUS_CANCELED"
_REGULATION_MINUTES = 40
_OVERTIME_MINUTES = 5


def parse_espn_schedule(payload: dict[str, Any]) -> pd.DataFrame:
    """Read an ESPN scoreboard response into the same columns as the wehoop files."""
    rows = []
    for event in payload["events"]:
        game = event["competitions"][0]
        sides = {team["homeAway"]: team for team in game["competitors"]}
        status = event["status"]
        # ESPN reports UTC, which puts most evening games on the next calendar day.
        tipoff = pd.Timestamp(event["date"]).tz_convert("America/New_York")
        rows.append(
            {
                "game_id": event["id"],
                "season": event["season"]["year"],
                "season_type": event["season"]["type"],
                "type_abbreviation": game["type"]["abbreviation"],
                "status_type_name": status["type"]["name"],
                "status_type_completed": status["type"]["completed"],
                "status_period": status["period"],
                "format_regulation_periods": 4,
                "game_date": tipoff.date(),
                "neutral_site": game.get("neutralSite", False),
                "venue_full_name": game.get("venue", {}).get("fullName"),
                "home_id": sides["home"]["team"]["id"],
                "away_id": sides["away"]["team"]["id"],
                "home_score": sides["home"].get("score"),
                "away_score": sides["away"].get("score"),
            }
        )
    return pd.DataFrame(rows, columns=RAW_GAME_COLUMNS)


def _phase(raw: pd.DataFrame) -> pd.Series:
    """regular, playoffs or cup_final.

    The Commissioner's Cup final is labelled as a regular-season game by the source. It
    is a real game, so it affects rest, but it does not count in the standings.
    """
    phase = raw["season_type"].map({_REGULAR: "regular", _PLAYOFFS: "playoffs"})
    if phase.isna().any():
        raise ValueError(f"Unknown season types: {sorted(raw.loc[phase.isna(), 'season_type'])}")
    return phase.mask(raw["type_abbreviation"] == "CC", "cup_final")


def _status(raw: pd.DataFrame) -> pd.Series:
    status = pd.Series("scheduled", index=raw.index)
    status[raw["status_type_name"] == "STATUS_FINAL"] = "final"
    status[raw["status_type_name"] == "STATUS_FORFEIT"] = "forfeit"
    status[raw["status_type_name"] == _POSTPONED] = "postponed"
    unknown = raw["status_type_completed"].astype(bool) & (status == "scheduled")
    if unknown.any():
        raise ValueError(f"Unknown final status: {set(raw.loc[unknown, 'status_type_name'])}")
    return status


def _days_since_last_game(games: pd.DataFrame) -> pd.DataFrame:
    """Days since each side's previous game that season (missing for season openers).

    A back-to-back is a value of 1. Forfeited and postponed games are skipped: nobody played.
    """
    played = games[~games["status"].isin(["forfeit", "postponed"])]
    long = played.melt(
        id_vars=["game_id", "season", "date"],
        value_vars=["home", "away"],
        var_name="side",
        value_name="franchise_id",
    ).sort_values(["franchise_id", "date", "game_id"])
    long["days"] = long.groupby(["season", "franchise_id"])["date"].diff().dt.days
    wide = long.pivot(index="game_id", columns="side", values="days")
    for side in ("home", "away"):
        games[f"{side}_days_since_last"] = games["game_id"].map(wide[side]).astype("Int64")
    return games


def canceled(raw: pd.DataFrame, season: int) -> int:
    """Regular-season games that will never be played, which make the season shorter."""
    dropped = (raw["status_type_name"] == _CANCELED) & (raw["season_type"] == _REGULAR)
    return int((dropped & (raw["season"].astype(int) == season)).sum())


def without_new_date(postponed: pd.DataFrame, short: pd.Series) -> list:
    """Which postponed games still have to be scheduled again.

    ESPN adds a new game once a new date is set, and keeps the old one. So an old one only counts
    while both its teams lack a game. `short` says how many games each team lacks. The answer is
    the largest set of games that gives no team too many.
    """
    lacking = [postponed[side].map(short) > 0 for side in ("home", "away")]
    possible = postponed[lacking[0] & lacking[1]]
    most = min(len(possible), int(short.clip(lower=0).sum()) // 2)
    for size in range(most, 0, -1):
        for rows in combinations(possible.index, size):
            extra = possible.loc[list(rows), ["home", "away"]].stack().value_counts()
            if (extra <= short[extra.index]).all():
                return list(rows)
    return []


def _drop_replaced(games: pd.DataFrame) -> pd.DataFrame:
    """Keep a postponed game only until its new date is known."""
    is_postponed = games["status"] == "postponed"
    postponed = games[is_postponed]
    counted = games[
        ~is_postponed & games["phase"].eq("regular") & games["season"].eq(UPCOMING_SEASON)
    ]
    scheduled = pd.concat([counted["home"], counted["away"]]).value_counts()
    teams = pd.unique(postponed[["home", "away"]].to_numpy(dtype=str).ravel())
    full = seasons().loc[UPCOMING_SEASON, "games_per_team"]
    waiting = without_new_date(postponed, full - scheduled.reindex(teams, fill_value=0))
    return games[~is_postponed | games.index.isin(waiting)]


def build_games(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per real game, played or still to play, with stable franchise IDs.

    A postponed game without a new date keeps its old one, with the status `postponed`.
    """
    may_wait = (
        (raw["season"].astype(int) == UPCOMING_SEASON)
        & (raw["season_type"] == _REGULAR)
        & (raw["type_abbreviation"] != "CC")
    )
    called_off = (raw["status_type_name"] == _CANCELED) | (
        (raw["status_type_name"] == _POSTPONED) & ~may_wait
    )
    # Later playoff rounds are listed before the teams are known, with negative team IDs.
    undecided = (raw[["home_id", "away_id"]].astype(int) < 0).any(axis=1)
    raw = raw[
        (raw["season_type"] != _PRESEASON)
        & (raw["type_abbreviation"] != "ALLSTAR")
        & ~called_off
        & ~undecided
    ].reset_index(drop=True)

    games = pd.DataFrame(
        {
            "game_id": raw["game_id"].astype(str),
            "season": raw["season"].astype(int),
            "date": pd.to_datetime(raw["game_date"]),
            "phase": _phase(raw),
            "status": _status(raw),
            "home": franchise_ids(raw["home_id"], raw["season"]),
            "away": franchise_ids(raw["away_id"], raw["season"]),
            "home_score": pd.to_numeric(raw["home_score"]).astype("Int64"),
            "away_score": pd.to_numeric(raw["away_score"]).astype("Int64"),
            # The whole 2020 season was played at one site, which the source doesn't flag.
            "neutral": raw["neutral_site"].astype(bool) | (raw["season"].astype(int) == 2020),
            "venue": raw["venue_full_name"],
        }
    )
    # Only finished games have a meaningful score: the source stores 0-0 for the rest,
    # including the 2018 forfeit.
    final = games["status"] == "final"
    games[["home_score", "away_score"]] = games[["home_score", "away_score"]].where(final)
    games["home_margin"] = games["home_score"] - games["away_score"]
    overtimes = raw["status_period"].fillna(0) - raw["format_regulation_periods"]
    games["overtimes"] = overtimes.clip(lower=0).where(final).astype("Int64")

    # Las Vegas forfeited at Washington on 2018-08-03: a win with no margin.
    games["home_win"] = (games["home_margin"] > 0).astype("boolean").where(final)
    games.loc[games["status"] == "forfeit", "home_win"] = True

    games = games.sort_values(["date", "game_id"], ignore_index=True)
    repeated = ["date", "home", "away", "home_score", "away_score"]
    games = games[~(games.duplicated(repeated) & games["status"].eq("final"))]
    return _days_since_last_game(_drop_replaced(games).reset_index(drop=True))


def _possessions(box: pd.DataFrame) -> pd.Series:
    """Estimate possessions with the Basketball-Reference formula.

    ESPN leaves out offensive rebounds credited to the team, about three per game, so the
    simpler FGA - OREB + TOV + 0.44 FTA runs 2-3 possessions high. This version stayed
    within about one possession of play-by-play counts in the five seasons checked.
    """
    rebound_share = box["offensive_rebounds"] / (
        box["offensive_rebounds"] + box["opp_defensive_rebounds"]
    )
    missed = box["field_goals_attempted"] - box["field_goals_made"]
    # Three rows have negative team turnovers, which make the total impossibly low.
    turnovers = np.maximum(box["total_turnovers"], box["turnovers"])
    return (
        box["field_goals_attempted"]
        + 0.4 * box["free_throws_attempted"]
        - 1.07 * rebound_share * missed
        + turnovers
    )


def _game_possessions(raw_box: pd.DataFrame) -> pd.Series:
    """Possessions per team in each game, only where both box scores are complete.

    Some early box scores cover part of a game, and one is all zeros. A box score is
    complete when its made shots add up to the final score.
    """
    box = raw_box.copy()
    box["game_id"] = box["game_id"].astype(str)
    points = (
        2 * box["field_goals_made"] + box["three_point_field_goals_made"] + box["free_throws_made"]
    )
    box["complete"] = (points == box["team_score"]) & (box["field_goals_attempted"] > 0)
    both = box.groupby("game_id")["complete"].agg(["all", "size"])
    usable = both.index[both["all"] & (both["size"] == 2)]
    box = box[box["game_id"].isin(usable)].sort_values(["game_id", "team_id"])
    # Two rows per game, so reversing within a game lines each team up with its opponent.
    box["opp_defensive_rebounds"] = box.groupby("game_id")["defensive_rebounds"].transform(
        lambda v: v.to_numpy()[::-1]
    )
    # Teams alternate possessions, so the average of the two estimates is less noisy.
    return _possessions(box).groupby(box["game_id"]).mean()


def build_team_games(games: pd.DataFrame, raw_box: pd.DataFrame) -> pd.DataFrame:
    """One row per team per completed game, with efficiency where box scores allow it."""
    final = games[games["status"] == "final"]
    sides = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        sides.append(
            pd.DataFrame(
                {
                    "game_id": final["game_id"],
                    "season": final["season"],
                    "date": final["date"],
                    "phase": final["phase"],
                    "franchise_id": final[side],
                    "opponent_id": final[other],
                    "is_home": side == "home",
                    "neutral": final["neutral"],
                    "points": final[f"{side}_score"].astype(int),
                    "opp_points": final[f"{other}_score"].astype(int),
                    "margin": sign * final["home_margin"].astype(int),
                    "days_since_last": final[f"{side}_days_since_last"],
                    "minutes": _REGULATION_MINUTES
                    + _OVERTIME_MINUTES * final["overtimes"].astype(int),
                }
            )
        )
    table = pd.concat(sides).sort_values(["date", "game_id", "is_home"], ignore_index=True)
    table["possessions"] = table["game_id"].map(_game_possessions(raw_box))
    table["pace"] = 40 * table["possessions"] / table["minutes"]
    table["off_rating"] = 100 * table["points"] / table["possessions"]
    table["def_rating"] = 100 * table["opp_points"] / table["possessions"]
    return table


def build_player_games(games: pd.DataFrame, raw_box: pd.DataFrame) -> pd.DataFrame:
    """One row per player listed in the box score of a completed game, whether they played or not.

    `production` is what they did, in points. It ignores defense that box scores miss, so it only
    makes sense next to teammates' numbers. Models add what the whole team achieved.
    """
    box = raw_box.assign(game_id=raw_box["game_id"].astype(str))
    # A player can be listed twice in one game. The row with more minutes is the real one.
    numbers = ["minutes", *PRODUCTION_WEIGHTS]
    box[numbers] = box[numbers].apply(pd.to_numeric).fillna(0.0)
    box = box.sort_values("minutes", ascending=False, kind="stable")
    box = box.drop_duplicates(["game_id", "team_id", "athlete_id"])
    final = games.loc[games["status"] == "final", ["game_id", "season", "date", "home", "away"]]
    box = box.merge(final, on="game_id")
    table = pd.DataFrame(
        {
            "game_id": box["game_id"],
            "season": box["season"],
            "date": box["date"],
            "franchise_id": franchise_ids(box["team_id"], box["season"]),
            "player_id": box["athlete_id"].astype(int),
            "name": box["athlete_display_name"],
            "minutes": box["minutes"],
            "production": sum(box[stat] * weight for stat, weight in PRODUCTION_WEIGHTS.items()),
        }
    )
    plays = table["franchise_id"].eq(box["home"]) | table["franchise_id"].eq(box["away"])
    # Never sort by minutes: a model may read the order of a list before the game is played.
    keys = ["date", "game_id", "franchise_id", "player_id"]
    return table[plays].sort_values(keys, ignore_index=True)


def parse_espn_roster(payload: dict[str, Any], season: int) -> pd.DataFrame:
    """Read an ESPN roster response: one row per player."""
    players = payload["athletes"]
    table = pd.DataFrame(
        {
            "season": season,
            "source_id": int(payload["team"]["id"]),
            "player_id": [int(player["id"]) for player in players],
            "name": [player["displayName"] for player in players],
        }
    )
    table.insert(1, "franchise_id", franchise_ids(table["source_id"], table["season"]))
    return table.drop(columns="source_id")


def build_teams() -> pd.DataFrame:
    """One row per franchise per season."""
    return team_seasons().drop(columns="source_id")
