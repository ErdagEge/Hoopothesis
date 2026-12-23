import pandas as pd
import pytest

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


@pytest.fixture(scope="session")
def tables() -> dict[str, pd.DataFrame]:
    """The real clean tables, for tests marked `realdata`."""
    try:
        return {name: store.load(name) for name in store.TABLES}
    except FileNotFoundError:
        pytest.skip("run `uv run hoopothesis refresh` to enable tests on real data")
