"""Replay a real postseason through the league rules.

The bracket is built from the standings, and only the winners come from what happened. If the
rules were wrong, they would call for a series that was never played, which is an error.
"""

import numpy as np
import pandas as pd

from hoopothesis.league.playoffs import Round, play_bracket, playoff_format
from hoopothesis.league.standings import season_standings


def replay_playoffs(games: pd.DataFrame) -> pd.DataFrame:
    """Every playoff series of one completed season, in bracket order."""
    season = int(games["season"].iloc[0])
    table, _ = season_standings(games)
    names = table["franchise_id"].to_numpy()
    played = _series(games[games["phase"].eq("playoffs") & games["status"].eq("final")])

    def decide(_: Round, higher: np.ndarray, lower: np.ndarray) -> np.ndarray:
        winners = []
        for a, b in zip(higher[0], lower[0], strict=True):
            pair = frozenset((names[a], names[b]))
            if pair not in played:
                raise ValueError(f"{season}: the rules expect {names[a]} v {names[b]}")
            winners.append(played[pair]["wins"].idxmax() == names[a])
        return np.array([winners])

    # The table is already in order of finish, so team numbers are simply its rows.
    results = play_bracket(np.arange(len(names))[None, :], playoff_format(season), decide)
    rows = []
    for result in results:
        for column in range(result.higher_team.shape[1]):
            higher, lower = (
                names[result.higher_team[0, column]],
                names[result.lower_team[0, column]],
            )
            series = played[frozenset((higher, lower))]
            rows.append(
                {
                    "round": result.round.name,
                    "higher_seed": int(result.higher_seed[0, column]),
                    "higher": higher,
                    "higher_wins": int(series["wins"].get(higher, 0)),
                    "lower_seed": int(result.lower_seed[0, column]),
                    "lower": lower,
                    "lower_wins": int(series["wins"].get(lower, 0)),
                    "winner": names[result.winner[0, column]],
                    "hosts": "".join("H" if home == higher else "L" for home in series["homes"]),
                }
            )
    return pd.DataFrame(rows)


def _series(games: pd.DataFrame) -> dict[frozenset, dict]:
    """Wins and home teams, in date order, for each pair that met."""
    games = games.sort_values(["date", "game_id"])
    pairs = [frozenset(pair) for pair in zip(games["home"], games["away"], strict=True)]
    winner = games["home"].where(games["home_win"].astype(bool), games["away"])
    return {
        pair: {
            "wins": winner[[p == pair for p in pairs]].value_counts(),
            "homes": games["home"][[p == pair for p in pairs]].tolist(),
        }
        for pair in set(pairs)
    }
