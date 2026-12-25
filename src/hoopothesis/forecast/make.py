"""Forecast the rest of a season: every game, and every team's chances."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from hoopothesis.evaluate.backtest import GameLog, prepare, walk_forward
from hoopothesis.forecast.settings import model_for, season_change_for
from hoopothesis.league.playoffs import playoff_format
from hoopothesis.models import PREFERRED, PlayerRatings, Slate
from hoopothesis.sim import season_state, simulate


@dataclass(frozen=True)
class Forecast:
    """`about` says exactly how it was made, so it can be checked and made again."""

    about: dict[str, Any]
    teams: pd.DataFrame  # one row per team, best title odds first
    # One row per game still to play, as if it were played today. A postponed game without a new
    # date comes last, with no date.
    games: pd.DataFrame
    # One row per player on a team, with what the model expects from them in the next game. ESPN
    # only offers today's rosters, so this is the record of who was on each team.
    players: pd.DataFrame

    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        """What gets saved, by file name."""
        return {"teams": self.teams, "games": self.games, "players": self.players}


def make_forecast(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    teams: pd.DataFrame,
    player_games: pd.DataFrame,
    rosters: pd.DataFrame,
    season: int,
    *,
    as_of: pd.Timestamp | None = None,
    count: int = 10_000,
) -> Forecast:
    """Use every known result, or only those before `as_of`. The same input gives the same output.

    Numbers are rounded to what is worth saving.
    """
    log = prepare(games, team_games, teams, player_games, rosters)
    model = model_for(season, PREFERRED.name)
    ratings = walk_forward(model, log).ratings_on(season, as_of)
    this_season = games[games["season"] == season]
    state = season_state(this_season, as_of)
    numbers = log.numbers(state.teams)
    change = season_change_for(season)
    result = simulate(
        state,
        ratings.subset(numbers),
        playoff_format(season),
        count=count,
        season_change=change,
    )

    known = games["home_win"].notna()
    if as_of is not None:
        known &= games["date"] < as_of
    to_play = this_season[~known.loc[this_season.index]]
    to_play = to_play.assign(date=to_play["date"].mask(to_play["status"] == "postponed"))
    to_play = to_play.sort_values(["date", "game_id"])
    slate = Slate(
        log.numbers(to_play["home"].to_numpy(dtype=str)),
        log.numbers(to_play["away"].to_numpy(dtype=str)),
        (~to_play["neutral"]).to_numpy(dtype=float),
    )
    names = teams[teams["season"] == season].set_index("franchise_id")["name"]
    ratings_table = pd.DataFrame(
        {
            "strength": ratings.strength[numbers],
            "strength_sd": np.sqrt(ratings.covariance.diagonal()[numbers]),
        },
        index=state.teams,
    )
    odds = result.odds().join(ratings_table, on="team")
    odds.insert(1, "name", odds["team"].map(names))
    columns = ["game_id", "date", "phase", "home", "away", "neutral"]
    return Forecast(
        about={
            "season": season,
            "results_through": f"{games.loc[known, 'date'].max():%Y-%m-%d}",
            "games_played": int(state.played.sum()),
            "games_scheduled": len(state.played),
            "model": model.name,
            "parameters": model.parameters,
            "season_change_sd": change,
            "simulated_seasons": count,
        },
        teams=odds.round(4),
        games=to_play[columns]
        .assign(
            expected_margin=ratings.expected_margin(slate),
            spread=ratings.spread(slate),
            home_win_probability=ratings.win_probability(slate),
        )
        .round(dict.fromkeys(("expected_margin", "spread", "home_win_probability"), 4))
        .reset_index(drop=True),
        players=_player_table(ratings.players, log, player_games, rosters),
    )


def _player_table(
    expected: PlayerRatings | None, log: GameLog, player_games: pd.DataFrame, rosters: pd.DataFrame
) -> pd.DataFrame:
    """Every listed player, by team and expected minutes. Empty if the model ignores players."""
    columns = ["team", "player_id", "name", "minutes", "value"]
    if expected is None:
        return pd.DataFrame(columns=columns)
    known = pd.concat([player_games[["player_id", "name"]], rosters[["player_id", "name"]]])
    names = known.drop_duplicates("player_id", keep="last").set_index("player_id")["name"]
    ids = log.players[expected.player]
    table = pd.DataFrame(
        {
            "team": log.franchises[expected.team],
            "player_id": ids,
            "name": names.reindex(ids).to_numpy(),
            "minutes": expected.minutes.round(2),
            "value": expected.value.round(2),
        }
    )
    order = ["team", "minutes", "player_id"]
    return table.sort_values(order, ascending=[True, False, True], ignore_index=True)
