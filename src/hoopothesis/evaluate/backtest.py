"""Walk-forward backtesting: predict each day's games, then reveal their results."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from hoopothesis.models import Lineups, Model, Ratings, Results, Rosters, Slate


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
    players: np.ndarray  # a player's number is its position here
    rosters: dict[int, Rosters]

    def numbers(self, franchise_ids: np.ndarray) -> np.ndarray:
        """Each franchise's position in the ratings."""
        return np.searchsorted(self.franchises, franchise_ids)

    def mornings(self, season: int) -> list[pd.Timestamp]:
        """A season's game days so far, and the next one."""
        days = [day for day in self.days if day.season == season]
        played = [~np.isnan(self.results.home_points[day.rows]).all() for day in days]
        started = np.flatnonzero(played)
        shown = started[-1] + 2 if len(started) else 1
        return [day.date for day in days[:shown]]

    def before(self, season: int) -> "GameLog":
        """The same log without a season and everything after it."""
        days = [day for day in self.days if day.season < season]
        end = days[-1].rows.stop
        results = self.results.pick(slice(0, end))
        return replace(self, games=self.games.iloc[:end], results=results, days=days)

    def with_last_rosters(self) -> "GameLog":
        """The same log, starting each season with last season's final rosters.

        That is what a forecast made in the winter has to work with.
        """
        rosters, latest = {}, None
        lineups = self.results.lineups
        for season in self.active:
            opening = self.rosters.get(season)
            if opening is None:
                continue
            if latest is not None:
                known = latest[:, :1] >= 0
                players = np.where(known, latest, opening.players)
                rosters[season] = Rosters(players, np.zeros(len(players), dtype=bool))
            else:
                rosters[season] = opening
            latest = opening.players.copy()
            for day in self.days:
                if day.season == season:
                    for side, teams in enumerate((day.slate.home, day.slate.away)):
                        listed = lineups.player[day.rows, side]
                        some = listed[:, 0] >= 0
                        latest[teams[some]] = -1
                        latest[teams[some], : listed.shape[1]] = listed[some]
        return replace(self, rosters=rosters)


@dataclass(frozen=True)
class Backtest:
    predictions: pd.DataFrame  # one row per game
    ratings: dict[pd.Timestamp, Ratings]  # each morning, before that day's games
    after: dict[int, Ratings]  # at the end of each season, or its latest result
    preseason: dict[int, Ratings]

    @property
    def final(self) -> Ratings:
        return self.after[max(self.after)]

    def ratings_on(self, season: int, date: pd.Timestamp | None = None) -> Ratings:
        """Ratings on the morning of a date, or after the season's latest result."""
        if date is not None:
            for day in self.ratings:
                if day.year == season and day >= date:
                    return self.ratings[day]
        return self.after[season]


def prepare(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    teams: pd.DataFrame,
    player_games: pd.DataFrame,
    rosters: pd.DataFrame,
) -> GameLog:
    """Arrange the clean tables.

    Forfeits are dropped because they say nothing about strength, and postponed games because
    they have no day yet.
    """
    games = games[games["status"].isin(["final", "scheduled"])].sort_values(["date", "game_id"])
    games = games.reset_index(drop=True)
    franchises = np.unique(teams["franchise_id"].to_numpy(dtype=str))
    home, away = (
        np.searchsorted(franchises, games[side].to_numpy(dtype=str)) for side in ("home", "away")
    )
    players = np.unique(np.append(player_games["player_id"], rosters["player_id"]).astype(int))
    possessions = games["game_id"].map(team_games.groupby("game_id")["possessions"].mean())
    results = Results(
        home_points=games["home_score"].to_numpy(dtype=float, na_value=np.nan),
        away_points=games["away_score"].to_numpy(dtype=float, na_value=np.nan),
        possessions=possessions.to_numpy(dtype=float),
        regular_season=games["phase"].eq("regular").to_numpy(),
        lineups=_lineups(games, player_games, players),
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
        players=players,
        rosters=_rosters(games, home, away, results.lineups, franchises, players, rosters),
    )


def _lineups(games: pd.DataFrame, player_games: pd.DataFrame, players: np.ndarray) -> Lineups:
    row = pd.Series(np.arange(len(games)), index=games["game_id"])
    listed = player_games.assign(game=player_games["game_id"].map(row)).dropna(subset=["game"])
    game = listed["game"].to_numpy(dtype=int)
    side = (
        listed["franchise_id"].to_numpy(dtype=str) != games["home"].to_numpy(dtype=str)[game]
    ) * 1
    place = listed.groupby(["game", side]).cumcount().to_numpy(dtype=int)
    shape = (len(games), 2, int(place.max(initial=0)) + 1)
    player, minutes, production = np.full(shape, -1), np.zeros(shape), np.zeros(shape)
    player[game, side, place] = np.searchsorted(players, listed["player_id"].to_numpy(dtype=int))
    minutes[game, side, place] = listed["minutes"]
    production[game, side, place] = listed["production"]
    return Lineups(player, minutes, production)


def _rosters(
    games: pd.DataFrame,
    home: np.ndarray,
    away: np.ndarray,
    lineups: Lineups,
    franchises: np.ndarray,
    players: np.ndarray,
    current: pd.DataFrame,
) -> dict[int, Rosters]:
    """Who was on each team before its first game of a season, as far as anyone could know.

    That is the list for the team's first game, which it announces in advance. If that list is
    missing, a later one would give away the future, so the team's last known players are used
    instead: those in `current`, or the ones from its last game of an earlier season.
    """
    width = lineups.player.shape[2]
    places = max(width, *current.groupby("franchise_id").size(), 1)
    latest = np.full((len(franchises), places), -1)
    by_season = {}
    for season in games["season"].unique():
        opening = latest.copy()
        this_season = games["season"].eq(season)
        started = this_season & games["status"].eq("final")
        settled = np.zeros(len(franchises), dtype=bool)
        for team, group in current[current["season"] == season].groupby("franchise_id"):
            number = np.searchsorted(franchises, str(team))
            ids = np.searchsorted(players, group["player_id"].to_numpy(dtype=int))
            opening[number] = -1
            opening[number, : len(ids)] = ids
            settled[number] = number in home[started] or number in away[started]
        seen = set()
        for row in np.flatnonzero(this_season):
            for team, listed in zip((home[row], away[row]), lineups.player[row], strict=True):
                if listed[0] >= 0:
                    latest[team] = -1
                    latest[team, :width] = listed
                    if team not in seen:
                        opening[team], settled[team] = latest[team], True
                seen.add(team)
        by_season[int(season)] = Rosters(opening, settled)
    return by_season


def walk_forward(model: Model, log: GameLog) -> Backtest:
    """Run a model through the log. Games that haven't been played yet are only predicted."""
    margin, spread, chance = np.empty((3, len(log.games)))
    ratings, preseason, after = {}, {}, {}
    played = ~np.isnan(log.results.home_points)
    season = None
    model.reset(len(log.franchises), len(log.players))
    for day in log.days:
        if day.season != season:
            if season is not None:
                after[season] = model.ratings()
            season = day.season
            model.start_season(log.active[season], log.debuts[season], log.rosters[season])
            preseason[season] = model.ratings()
        today = ratings[day.date] = model.ratings()
        margin[day.rows] = today.expected_margin(day.slate)
        spread[day.rows] = today.spread(day.slate)
        chance[day.rows] = today.win_probability(day.slate)
        # A refresh can land between two games on the same day, so learn only from finished ones.
        done = played[day.rows]
        if done.any():
            finished = np.arange(day.rows.start, day.rows.stop)[done]
            model.update(day.slate.only(done), log.results.pick(finished))

    after[season] = model.ratings()
    columns = ["game_id", "season", "date", "phase", "home", "away", "neutral"]
    predictions = log.games[columns].assign(
        expected_margin=margin,
        spread=spread,
        home_win_probability=chance,
        margin=log.results.margin,
        home_win=np.where(played, log.results.margin > 0, np.nan),
    )
    return Backtest(predictions, ratings, after, preseason)
