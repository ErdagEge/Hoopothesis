import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.data import store

LYNX, STORM, SUN, ACES, MYSTICS, COMETS = 8, 14, 18, 17, 16, 4


def raw_games(*rows: dict) -> pd.DataFrame:
    """Raw schedule rows. Each dict overrides an ordinary completed game."""
    ordinary = {
        "season": 2024,
        "season_type": 2,
        "type_abbreviation": "STD",
        "status_type_name": "STATUS_FINAL",
        "status_type_completed": True,
        "status_period": 4,
        "format_regulation_periods": 4,
        "game_date": "2024-06-01",
        "neutral_site": False,
        "venue_full_name": "Arena",
        "home_id": LYNX,
        "away_id": STORM,
        "home_score": 80,
        "away_score": 70,
    }
    return pd.DataFrame([{"game_id": i, **ordinary, **row} for i, row in enumerate(rows, 1)])


def raw_box(game_id: int, team_id: int, score: int, **overrides) -> dict:
    """A box score whose made shots add up to `score` (all two-pointers and free throws)."""
    row = {
        "game_id": game_id,
        "team_id": team_id,
        "team_score": score,
        "field_goals_made": score // 2,
        "field_goals_attempted": 70,
        "three_point_field_goals_made": 0,
        "free_throws_made": score % 2,
        "free_throws_attempted": 20,
        "offensive_rebounds": 10,
        "defensive_rebounds": 30,
        "turnovers": 12,
        "total_turnovers": 13,
    }
    return {**row, **overrides}


HOME_ADVANTAGE, NOISE = 3.0, 11.0  # points, in simulated leagues
PLAYERS = 10  # per simulated team. They stay on it and play 20 minutes a game each


def simulated_tables(strengths: np.ndarray, rounds: int, seed: int = 0) -> dict:
    """Tables for a league with known strengths, one row of `strengths` per season."""
    rng = np.random.default_rng(seed)
    seasons, count = strengths.shape
    names = np.array([f"team{i:02}" for i in range(count)])
    rows = []
    for season in range(seasons):
        date = pd.Timestamp(2010 + season, 5, 1)
        for _ in range(rounds):
            date += pd.Timedelta(days=1)
            pairs = rng.permutation(count)[: count // 2 * 2].reshape(-1, 2)
            for home, away in pairs:
                edge = strengths[season, home] - strengths[season, away] + HOME_ADVANTAGE
                margin = round(rng.normal(edge, NOISE)) or 1
                rows.append((2010 + season, date, names[home], names[away], margin))
    games = pd.DataFrame(rows, columns=["season", "date", "home", "away", "margin"])
    away_score = 80 - games["margin"] // 2
    games = games.assign(
        game_id=[f"g{i:05}" for i in range(len(games))],
        phase="regular",
        status="final",
        neutral=False,
        home_score=away_score + games["margin"],
        away_score=away_score,
    ).drop(columns="margin")
    teams = pd.DataFrame(
        [(2010 + s, name, False) for s in range(seasons) for name in names],
        columns=["season", "franchise_id", "is_debut_season"],
    )
    team_games = pd.DataFrame({"game_id": games["game_id"], "possessions": 80.0})
    sides = [games.assign(franchise_id=games[side]) for side in ("home", "away")]
    listed = pd.concat(sides, ignore_index=True)[["game_id", "season", "date", "franchise_id"]]
    listed = listed.loc[listed.index.repeat(PLAYERS)].reset_index(drop=True)
    number = np.arange(len(listed)) % PLAYERS
    player_games = listed.assign(
        player_id=PLAYERS * listed["franchise_id"].str[4:].astype(int) + number,
        name=[f"Player {n}" for n in number],
        minutes=20.0,
        production=rng.normal(8, 3, len(listed)),
    ).sort_values(["date", "game_id", "franchise_id", "player_id"], ignore_index=True)
    rosters = pd.DataFrame(columns=["season", "franchise_id", "player_id", "name"])
    return {
        "games": games,
        "team_games": team_games,
        "teams": teams,
        "player_games": player_games,
        "rosters": rosters,
    }


def league(seasons: int = 1, count: int = 12, seed: int = 1) -> np.ndarray:
    strengths = np.random.default_rng(seed).normal(0, 5, (seasons, count))
    return strengths - strengths.mean(axis=1, keepdims=True)


@pytest.fixture(scope="session")
def tables() -> dict[str, pd.DataFrame]:
    """The real clean tables, for tests marked `realdata`."""
    try:
        return {name: store.load(name) for name in store.TABLES}
    except FileNotFoundError:
        if "CI" in os.environ:
            raise  # on GitHub, skipping would hide that the online app has no data
        pytest.skip("run `uv run hoopothesis refresh` to enable tests on real data")


@pytest.fixture(scope="session")
def preseason(tables) -> dict[str, pd.DataFrame]:
    """The real tables without results from the upcoming season.

    Tests that expect certain numbers use these, so they don't fail once the season starts.
    """
    games = tables["games"].copy()
    upcoming = games["season"] == UPCOMING_SEASON
    results = ["home_score", "away_score", "overtimes", "home_margin", "home_win"]
    games.loc[upcoming, results] = pd.NA
    games.loc[upcoming, "status"] = "scheduled"
    played = {
        name: tables[name].query("season < @UPCOMING_SEASON").reset_index(drop=True)
        for name in ("team_games", "player_games")
    }
    return {**tables, "games": games, **played}


def save_tables(tables: dict[str, pd.DataFrame], root: Path) -> None:
    """Write tables where the project looks for the ones built on this computer."""
    (root / "clean").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(root / "clean" / f"{name}.parquet", index=False)


@pytest.fixture
def before_the_season(preseason, tmp_path, monkeypatch) -> None:
    """Point the app at the preseason tables."""
    save_tables(preseason, tmp_path)
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path))
