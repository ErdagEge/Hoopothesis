"""Compare saved forecasts with what happened."""

from collections.abc import Mapping

import pandas as pd


def last_predictions(
    saved: Mapping[pd.Timestamp, pd.DataFrame], games: pd.DataFrame
) -> pd.DataFrame:
    """The last prediction saved for each finished game, no later than the day it was played.

    `saved` maps the day of each forecast to its `games` table. Those tables leave out finished
    games, so a prediction can't have been made after the result was known. Forfeits don't count,
    as in the backtest. The columns fit `evaluate.metrics`.
    """
    finished = games[games["status"] == "final"]
    results = finished[["game_id", "season", "date"]].assign(
        margin=finished["home_margin"].astype(float), home_win=finished["home_win"].astype(float)
    )
    predictions = pd.concat(
        [table.drop(columns="date").assign(saved=day) for day, table in saved.items()]
    )
    matched = predictions.merge(results, on="game_id")
    matched = matched[matched["saved"] <= matched["date"]].sort_values("saved")
    last = matched.drop_duplicates("game_id", keep="last")
    return last.sort_values(["date", "game_id"], ignore_index=True)
