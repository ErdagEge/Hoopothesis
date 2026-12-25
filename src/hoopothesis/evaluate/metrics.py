"""Scores for win probabilities and margins."""

import numpy as np
import pandas as pd

Z95 = 1.96


def brier(probability: np.ndarray, won: np.ndarray) -> np.ndarray:
    """Squared error of each probability. Always saying 50% scores 0.25."""
    return (probability - won) ** 2


def log_loss(probability: np.ndarray, won: np.ndarray) -> np.ndarray:
    """Penalty for each game. Being confident and wrong costs the most."""
    return -np.log(np.where(won == 1, probability, 1 - probability))


def margin_surprise(predictions: pd.DataFrame) -> np.ndarray:
    """How unlikely each actual margin was: minus the log of its predicted density."""
    z = (predictions["margin"] - predictions["expected_margin"]) / predictions["spread"]
    return (0.5 * z**2 + np.log(predictions["spread"] * np.sqrt(2 * np.pi))).to_numpy()


def played(predictions: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Completed games from a range of seasons."""
    return predictions[predictions["season"].between(first, last) & predictions["home_win"].notna()]


def summary(predictions: pd.DataFrame) -> dict[str, float]:
    """Headline scores for a set of completed games. Lower is better, except `favorite_won`."""
    chance = predictions["home_win_probability"].to_numpy()
    won = predictions["home_win"].to_numpy()
    miss = (predictions["margin"] - predictions["expected_margin"]).abs()
    return {
        "games": len(predictions),
        "brier": float(brier(chance, won).mean()),
        "log_loss": float(log_loss(chance, won).mean()),
        "margin_miss": float(miss.mean()),
        "favorite_won": float(((chance > 0.5) == (won == 1)).mean()),
    }


def compare(
    loss: np.ndarray, other: np.ndarray, dates: pd.Series, draws: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Average difference in loss between two models on the same games, with a 95% interval.

    Negative means the first model is better. Whole dates are resampled, because games on the
    same day are predicted from the same ratings.
    """
    day, _ = pd.factorize(dates)
    total = np.bincount(day, weights=np.asarray(loss) - np.asarray(other))
    games = np.bincount(day)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(games), np.full(len(games), 1 / len(games)), size=draws)
    means = counts @ total / (counts @ games)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"difference": total.sum() / games.sum(), "low": float(low), "high": float(high)}


def scoreboard(
    predictions: dict[str, pd.DataFrame], reference: str, first: int, last: int
) -> pd.DataFrame:
    """Every model's scores on the same seasons, best first.

    `gain` is how much lower a model's Brier score is than the reference model's, as a share
    of it. `gain_low` and `gain_high` are its 95% interval.
    """
    games = {name: played(table, first, last) for name, table in predictions.items()}
    base = games[reference]
    won = base["home_win"].to_numpy()

    def loss(name: str) -> np.ndarray:
        return brier(games[name]["home_win_probability"].to_numpy(), won)

    base_loss = loss(reference)
    rows = []
    for name, table in games.items():
        gap = compare(loss(name), base_loss, table["date"])
        gain, high, low = (-gap[key] / base_loss.mean() for key in ("difference", "low", "high"))
        rows.append(
            {"model": name, **summary(table), "gain": gain, "gain_low": low, "gain_high": high}
        )
    return pd.DataFrame(rows).sort_values("brier", ignore_index=True)


def by_season(predictions: pd.DataFrame) -> pd.DataFrame:
    """Headline scores for each season."""
    done = predictions[predictions["home_win"].notna()]
    return pd.DataFrame(
        [{"season": int(season), **summary(games)} for season, games in done.groupby("season")]
    )


def calibration(probability: np.ndarray, won: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """How often teams won when given each probability, with 95% Wilson intervals."""
    group = np.minimum((np.asarray(probability) * bins).astype(int), bins - 1)
    table = (
        pd.DataFrame({"group": group, "predicted": probability, "won": won})
        .groupby("group")
        .agg(games=("won", "size"), predicted=("predicted", "mean"), actual=("won", "mean"))
        .reset_index(drop=True)
    )
    n, rate = table["games"], table["actual"]
    center = (rate + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
    half = Z95 / (1 + Z95**2 / n) * np.sqrt(rate * (1 - rate) / n + Z95**2 / (4 * n**2))
    return table.assign(low=center - half, high=center + half)
