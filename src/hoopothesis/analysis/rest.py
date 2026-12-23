"""How much does playing on consecutive days cost a team?

Comparing raw margins would mislead, because back-to-backs aren't spread evenly across
strong and weak teams or home and away games. Instead one least-squares regression
explains every home margin at once:

    home margin = home strength - away strength + home advantage
                  + b_home * [home team on a back-to-back]
                  + b_away * [away team on a back-to-back] + noise

Strength is fitted per team per season and home advantage per season.
"""

import numpy as np
import pandas as pd


def back_to_back_effect(games: pd.DataFrame) -> pd.DataFrame:
    """Estimated points gained by the *affected* team, with 95% confidence intervals."""
    played = games[(games["status"] == "final") & games["phase"].eq("regular")]
    home_b2b = played["home_days_since_last"].eq(1).fillna(False).to_numpy(dtype=float)
    away_b2b = played["away_days_since_last"].eq(1).fillna(False).to_numpy(dtype=float)

    season = played["season"].astype(str)
    codes, _ = pd.factorize(pd.concat([season + played["home"], season + played["away"]]))
    n, rows = len(played), np.arange(len(played))
    strength = np.zeros((n, codes.max() + 1))
    strength[rows, codes[:n]] = 1
    strength[rows, codes[n:]] -= 1
    court = pd.get_dummies(season.where(~played["neutral"])).to_numpy(dtype=float)

    design = np.column_stack([home_b2b, away_b2b, strength, court])
    margin = played["home_margin"].to_numpy(dtype=float)
    # Strengths are only defined relative to each other within a season, so the design is
    # rank deficient by design. The pseudo-inverse handles that without changing b_*.
    inverse = np.linalg.pinv(design.T @ design)
    coefficients = inverse @ design.T @ margin
    residuals = margin - design @ coefficients
    variance = residuals @ residuals / (n - np.linalg.matrix_rank(design))
    errors = np.sqrt(variance * np.diag(inverse)[:2])

    # b_away is measured in home points, so its sign flips for the away team.
    effect = np.array([coefficients[0], -coefficients[1]])
    return pd.DataFrame(
        {
            "situation": ["Home team", "Away team"],
            "games": [int(home_b2b.sum()), int(away_b2b.sum())],
            "effect": effect,
            "low": effect - 1.96 * errors,
            "high": effect + 1.96 * errors,
        }
    )


def back_to_back_rate(team_games: pd.DataFrame) -> pd.DataFrame:
    """Share of regular-season team-games played on consecutive days, by season."""
    regular = team_games[team_games["phase"] == "regular"]
    rate = regular["days_since_last"].eq(1).fillna(False).groupby(regular["season"]).mean()
    return rate.astype(float).rename("back_to_back_rate").reset_index()
