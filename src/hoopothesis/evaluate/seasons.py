"""How good are season-long forecasts? Replays past seasons from several points in time."""

import numpy as np
import pandas as pd

from hoopothesis.evaluate.backtest import Backtest, GameLog
from hoopothesis.league.playoffs import FIRST_LEAGUE_WIDE_SEASON, playoff_format
from hoopothesis.sim import season_state, simulate

# Shares of the regular season already played when each forecast is made.
CHECKPOINTS = (0.0, 0.25, 0.5, 0.75)


def checkpoint_date(games: pd.DataFrame, share: float) -> pd.Timestamp:
    """The morning on which `share` of one season's regular-season games are over."""
    dates = games.loc[games["phase"].eq("regular"), "date"].sort_values()
    return dates.iloc[int(share * len(dates))]


def season_forecasts(
    backtest: Backtest,
    log: GameLog,
    games: pd.DataFrame,
    first: int,
    last: int,
    *,
    count: int = 4000,
) -> pd.DataFrame:
    """One row per season, checkpoint and team, with the forecast and what really happened.

    `wins_rank` says where the real win total fell among the simulated ones, from 0 to 1. Honest
    forecasts spread these evenly. Playoff columns are empty before 2016, when teams qualified
    by conference.
    """
    tables = []
    for season in range(first, last + 1):
        played = games[games["season"] == season]
        rules = playoff_format(season) if season >= FIRST_LEAGUE_WIDE_SEASON else None
        finished = season_state(played)
        actual = simulate(
            finished, backtest.after[season].subset(log.numbers(finished.teams)), rules, count=1
        )
        for share in CHECKPOINTS:
            date = checkpoint_date(played, share)
            state = season_state(played, as_of=date)
            ratings = backtest.ratings[date].subset(log.numbers(state.teams))
            result = simulate(state, ratings, rules, count=count, seed=season)
            wins = actual.wins[0]
            below, equal = (result.wins < wins).mean(axis=0), (result.wins == wins).mean(axis=0)
            table = pd.DataFrame(
                {
                    "season": season,
                    "share_played": share,
                    "team": state.teams,
                    "expected_wins": result.wins.mean(axis=0),
                    "wins_sd": result.wins.std(axis=0),
                    "wins": wins,
                    "wins_rank": below + equal / 2,
                    "playoffs": np.nan,
                    "made_playoffs": np.nan,
                    "title": np.nan,
                    "won_title": np.nan,
                }
            )
            if rules is not None:
                table["playoffs"] = (result.reached > 0).mean(axis=0)
                table["made_playoffs"] = (actual.reached[0] > 0).astype(float)
                table["title"] = result.champions.mean(axis=0)
                table["won_title"] = actual.champions[0].astype(float)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def season_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per checkpoint. `held_80` is how often an 80% win range held the real total.

    `guess_brier` is the playoff score from giving every team the same chance.
    """
    rows = []
    for share, table in forecasts.groupby("share_played"):
        rank = table["wins_rank"]
        rated = table.dropna(subset=["playoffs"])
        teams = rated.groupby("season")["team"].transform("size")
        spots = rated.groupby("season")["made_playoffs"].transform("sum")
        rows.append(
            {
                "share_played": share,
                "team_seasons": len(table),
                "win_miss": (table["wins"] - table["expected_wins"]).abs().mean(),
                "held_50": rank.between(0.25, 0.75).mean(),
                "held_80": rank.between(0.1, 0.9).mean(),
                "held_95": rank.between(0.025, 0.975).mean(),
                "playoff_brier": ((rated["playoffs"] - rated["made_playoffs"]) ** 2).mean(),
                "guess_brier": ((spots / teams - rated["made_playoffs"]) ** 2).mean(),
            }
        )
    return pd.DataFrame(rows)
