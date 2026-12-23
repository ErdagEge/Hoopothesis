import numpy as np
import pandas as pd
import pytest

from hoopothesis.analysis import rest, summaries


def simulated_games(home_cost: float, away_cost: float, seed: int = 0) -> pd.DataFrame:
    """Seasons with known strengths, home advantage and back-to-back costs."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in (2021, 2022, 2023):
        strength = rng.normal(0, 6, 12)
        for _ in range(3000):
            home, away = rng.choice(12, 2, replace=False)
            # Strong teams play more back-to-backs, which would fool a raw comparison.
            home_b2b, away_b2b = rng.random(2) < 0.2 + 0.03 * strength[[home, away]].clip(-5, 5)
            margin = strength[home] - strength[away] + 2 + rng.normal(0, 12)
            margin += away_cost * away_b2b - home_cost * home_b2b
            rows.append((season, f"t{home}", f"t{away}", margin, home_b2b, away_b2b))
    games = pd.DataFrame(rows, columns=["season", "home", "away", "home_margin", "h", "a"])
    return games.assign(
        status="final",
        phase="regular",
        neutral=False,
        home_days_since_last=np.where(games["h"], 1, 3),
        away_days_since_last=np.where(games["a"], 1, 3),
    )


def test_back_to_back_regression_recovers_known_effects():
    table = rest.back_to_back_effect(simulated_games(home_cost=1.0, away_cost=3.0))
    assert table["effect"].tolist() == pytest.approx([-1.0, -3.0], abs=0.75)
    assert (table["low"] < table["effect"]).all() and (table["effect"] < table["high"]).all()


def test_back_to_back_intervals_cover_the_truth_about_95_percent_of_the_time():
    hits = [
        (table["low"] <= -2) & (-2 <= table["high"])
        for table in (
            rest.back_to_back_effect(simulated_games(2.0, 2.0, seed).sample(900, random_state=seed))
            for seed in range(60)
        )
    ]
    assert 0.88 <= np.mean(hits) <= 1.0


def test_home_edge_interval():
    margins = [10, -4, 6, 2]
    edge = summaries.home_edge(pd.Series(margins))
    assert edge["home_margin"] == 3.5
    assert edge["home_win_rate"] == 0.75
    half_width = 1.96 * np.std(margins, ddof=1) / 2
    assert edge["high"] - edge["home_margin"] == pytest.approx(half_width)


def test_ratings_weight_games_by_possessions():
    games = pd.DataFrame(
        {
            "franchise_id": "lynx",
            "margin": [10, -5, 3],
            "points": [100, 60, 90],
            "opp_points": [90, 65, 87],
            "possessions": [100, 60, np.nan],
            "minutes": 40,
        }
    )
    row = summaries.team_summary(games).iloc[0]
    assert (row["games"], row["wins"], row["losses"]) == (3, 2, 1)
    assert row["off_rating"] == pytest.approx(100 * 160 / 160)
    assert row["def_rating"] == pytest.approx(100 * 155 / 160)
    assert row["pace"] == pytest.approx(80)


def test_margin_bins_cover_every_game():
    margins = [1, 5, 6, -5, -6, 30, 31, -58]
    games = pd.DataFrame({"status": "final", "home_margin": margins})
    table = summaries.margin_distribution(games).set_index("winning_margin")
    assert table["home"].sum() + table["away"].sum() == len(margins)
    assert table.loc["1–5"].tolist() == [2, 1]
    assert table.loc["6–10"].tolist() == [1, 1]
    assert table.loc["26+"].tolist() == [2, 1]
