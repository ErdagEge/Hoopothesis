"""Walk-forward backtesting: predict each day's games, then reveal their results."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hoopothesis.models import Model, Ratings, Results, Slate


@dataclass(frozen=True)
class Day:
    season: int
    date: pd.Timestamp
    rows: slice
    slate: Slate


@dataclass(frozen=True)
class GameLog:
    """The clean tables, arranged for walking through day by day."""

    franchises: np.ndarray  # a team's number is its position here
    games: pd.DataFrame
    results: Results
    days: list[Day]
    active: dict[int, np.ndarray]
    debuts: dict[int, np.ndarray]

    def before(self, season: int) -> "GameLog":
        """The same log without a season and everything after it."""
        days = [day for day in self.days if day.season < season]
        end = days[-1].rows.stop
        results = _slice(self.results, slice(0, end))
        return GameLog(
            self.franchises, self.games.iloc[:end], results, days, self.active, self.debuts
        )


@dataclass(frozen=True)
class Backtest:
    predictions: pd.DataFrame  # one row per game
    ratings: dict[pd.Timestamp, Ratings]  # each morning, before that day's games
    preseason: dict[int, Ratings]
    final: Ratings


def prepare(games: pd.DataFrame, team_games: pd.DataFrame, teams: pd.DataFrame) -> GameLog:
    """Arrange the clean tables. Forfeits are dropped: they say nothing about strength."""
    games = games[games["status"] != "forfeit"].sort_values(["date", "game_id"])
    games = games.reset_index(drop=True)
    franchises = np.unique(teams["franchise_id"].to_numpy(dtype=str))
    home, away = (
        np.searchsorted(franchises, games[side].to_numpy(dtype=str)) for side in ("home", "away")
    )
    possessions = games["game_id"].map(team_games.groupby("game_id")["possessions"].mean())
    results = Results(
        home_points=games["home_score"].to_numpy(dtype=float, na_value=np.nan),
        away_points=games["away_score"].to_numpy(dtype=float, na_value=np.nan),
        possessions=possessions.to_numpy(dtype=float),
        regular_season=games["phase"].eq("regular").to_numpy(),
    )
    home_court = (~games["neutral"]).to_numpy(dtype=float)
    days = []
    for (season, date), day in games.groupby(["season", "date"]):
        rows = slice(int(day.index[0]), int(day.index[-1]) + 1)
        slate = Slate(home[rows], away[rows], home_court[rows])
        days.append(Day(int(season), date, rows, slate))

    def flags(rows: pd.DataFrame) -> np.ndarray:
        return np.isin(franchises, rows["franchise_id"].to_numpy(dtype=str))

    by_season = dict(list(teams.groupby("season")))
    return GameLog(
        franchises,
        games,
        results,
        days,
        active={int(s): flags(t) for s, t in by_season.items()},
        debuts={int(s): flags(t[t["is_debut_season"]]) for s, t in by_season.items()},
    )


def walk_forward(model: Model, log: GameLog) -> Backtest:
    """Run a model through the log. Games that haven't been played yet are only predicted."""
    margin, spread, chance = np.empty((3, len(log.games)))
    ratings, preseason = {}, {}
    played = ~np.isnan(log.results.home_points)
    season = None
    model.reset(len(log.franchises))
    for day in log.days:
        if day.season != season:
            season = day.season
            model.start_season(log.active[season], log.debuts[season])
            preseason[season] = model.ratings()
        today = ratings[day.date] = model.ratings()
        margin[day.rows] = today.expected_margin(day.slate)
        spread[day.rows] = today.spread(day.slate)
        chance[day.rows] = today.win_probability(day.slate)
        if played[day.rows].all():
            model.update(day.slate, _slice(log.results, day.rows))
        elif played[day.rows].any():
            raise ValueError(f"{day.date:%Y-%m-%d} mixes played and unplayed games")

    columns = ["game_id", "season", "date", "phase", "home", "away", "neutral"]
    predictions = log.games[columns].assign(
        expected_margin=margin,
        spread=spread,
        home_win_probability=chance,
        margin=log.results.margin,
        home_win=np.where(played, log.results.margin > 0, np.nan),
    )
    return Backtest(predictions, ratings, preseason, model.ratings())


def _slice(results: Results, rows: slice) -> Results:
    return Results(
        results.home_points[rows],
        results.away_points[rows],
        results.possessions[rows],
        results.regular_season[rows],
    )
