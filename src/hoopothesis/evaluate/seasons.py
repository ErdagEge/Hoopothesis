"""How good are season-long forecasts? Replays past seasons from several points in time."""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from hoopothesis.evaluate.backtest import Backtest, GameLog, walk_forward
from hoopothesis.league.playoffs import FIRST_LEAGUE_WIDE_SEASON, playoff_format
from hoopothesis.models import Model
from hoopothesis.sim import SEASON_CHANGE_SD, season_state, simulate

# Shares of the regular season already played when each forecast is made.
CHECKPOINTS = (0.0, 0.25, 0.5, 0.75)

# Win ranges to check, in percent.
RANGES = (50, 80, 95)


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
    season_change: float = SEASON_CHANGE_SD,
    checkpoints: tuple[float, ...] = CHECKPOINTS,
) -> pd.DataFrame:
    """One row per season, checkpoint and team, with the forecast and what really happened.

    `low_80` and `high_80` are the ends of the 80% win range, as shown in the app. `inside_80` is
    the share of simulated seasons it really holds. Playoff columns are empty before 2016, when
    teams qualified by conference.
    """
    tables = []
    for season in range(first, last + 1):
        played = games[games["season"] == season]
        rules = playoff_format(season) if season >= FIRST_LEAGUE_WIDE_SEASON else None
        finished = season_state(played)
        actual = simulate(
            finished, backtest.after[season].subset(log.numbers(finished.teams)), rules, count=1
        )
        for share in checkpoints:
            date = checkpoint_date(played, share)
            state = season_state(played, as_of=date)
            ratings = backtest.ratings[date].subset(log.numbers(state.teams))
            result = simulate(
                state, ratings, rules, count=count, seed=season, season_change=season_change
            )
            wins = actual.wins[0]
            table = pd.DataFrame(
                {
                    "season": season,
                    "share_played": share,
                    "team": state.teams,
                    "expected_wins": result.wins.mean(axis=0),
                    "wins_sd": result.wins.std(axis=0),
                    "wins": wins,
                    "playoffs": np.nan,
                    "made_playoffs": np.nan,
                    "title": np.nan,
                    "won_title": np.nan,
                }
            )
            for percent in RANGES:
                low, high = result.win_range(percent / 100)
                inside = (result.wins >= low) & (result.wins <= high)
                table[f"low_{percent}"], table[f"high_{percent}"] = low, high
                table[f"inside_{percent}"] = inside.mean(axis=0)
            if rules is not None:
                table["playoffs"] = (result.reached > 0).mean(axis=0)
                table["made_playoffs"] = (actual.reached[0] > 0).astype(float)
                table["title"] = result.champions.mean(axis=0)
                table["won_title"] = actual.champions[0].astype(float)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def season_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per checkpoint. `guess_brier` is the score from giving every team the same chance.

    `held_80` is how often an 80% win range held the real total. Compare it with `expected_80`,
    not with 80%: wins are whole numbers, so ranges hold more than their name says.
    """
    rows = []
    for share, table in forecasts.groupby("share_played"):
        ranges = {}
        for percent in RANGES:
            held = table["wins"].between(table[f"low_{percent}"], table[f"high_{percent}"])
            ranges[f"held_{percent}"] = held.mean()
            ranges[f"expected_{percent}"] = table[f"inside_{percent}"].mean()
        rated = table.dropna(subset=["playoffs"])
        teams = rated.groupby("season")["team"].transform("size")
        spots = rated.groupby("season")["made_playoffs"].transform("sum")
        rows.append(
            {
                "share_played": share,
                "team_seasons": len(table),
                "win_miss": (table["wins"] - table["expected_wins"]).abs().mean(),
                **ranges,
                "playoff_brier": ((rated["playoffs"] - rated["made_playoffs"]) ** 2).mean(),
                "guess_brier": ((spots / teams - rated["made_playoffs"]) ** 2).mean(),
            }
        )
    return pd.DataFrame(rows)


def tune_season_change(
    backtest: Backtest,
    log: GameLog,
    games: pd.DataFrame,
    first: int,
    last: int,
    checkpoints: tuple[float, ...] = CHECKPOINTS,
) -> float:
    """How much teams change after a forecast, in points, judged by their final win totals."""

    def surprise(season_change: float) -> float:
        table = season_forecasts(
            backtest,
            log,
            games,
            first,
            last,
            count=2000,
            season_change=season_change,
            checkpoints=checkpoints,
        )
        miss = (table["wins"] - table["expected_wins"]) / table["wins_sd"]
        return float((miss**2 / 2 + np.log(table["wins_sd"])).mean())

    best = minimize_scalar(surprise, bounds=(0, 8), method="bounded", options={"xatol": 0.05})
    return float(best.x)


def tune_roster_doubt(
    model: Model, log: GameLog, games: pd.DataFrame, first: int, last: int, season_change: float
) -> float:
    """Extra doubt about a team while its next roster is unknown, in points.

    Preseason forecasts are replayed with last season's final rosters. What they need on top of
    the usual allowance for change is the doubt about who will be on the team.
    """
    replay = walk_forward(replace(model, roster_sd=0.0), log.with_last_rosters())
    total = tune_season_change(replay, log, games, first, last, checkpoints=(0.0,))
    return float(np.sqrt(max(total**2 - season_change**2, 0.0)))
