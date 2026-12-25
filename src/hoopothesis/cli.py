"""Command line entry point. Run `hoopothesis --help` for the list of commands."""

import argparse
from datetime import date

import httpx
import pandas as pd

from hoopothesis.config import LAST_COMPLETED_SEASON, UPCOMING_SEASON, data_dir, forecasts_dir
from hoopothesis.data import archive, download, store, validate
from hoopothesis.evaluate import backtest, metrics, tuning
from hoopothesis.evaluate.seasons import tune_roster_doubt, tune_season_change
from hoopothesis.forecast import make_forecast, model_for, season_change_for
from hoopothesis.models import BASELINE, MODELS, PREFERRED


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hoopothesis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    refresh = commands.add_parser("refresh", help="download new data, then rebuild the tables")
    refresh.add_argument("--all", action="store_true", help="also re-download past seasons")
    daily = commands.add_parser(
        "daily", help="refresh the data, then save a dated forecast of the upcoming season"
    )
    daily.add_argument(
        "--no-download", action="store_true", help="use the tables from the last refresh"
    )
    build = commands.add_parser("build", help="rebuild the tables without downloading")
    build.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD")
    for command in (daily, build):
        command.add_argument(
            "--publish", action="store_true", help="also copy the tables to the repository"
        )
    evaluate = commands.add_parser("evaluate", help="score every model on past seasons")
    evaluate.add_argument(
        "--seasons",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        default=(tuning.CHOOSE_FIRST, tuning.CHOOSE_LAST),
    )
    odds = commands.add_parser("simulate", help="print playoff and title odds for a season")
    odds.add_argument("--season", type=int, default=UPCOMING_SEASON)
    odds.add_argument(
        "--as-of", type=pd.Timestamp, metavar="YYYY-MM-DD", help="hide results from this date on"
    )
    tune = commands.add_parser("tune", help="refit every model's parameters and print them")
    tune.add_argument(
        "--forecast",
        action="store_true",
        help="fit the settings for the upcoming season, on every finished one",
    )
    args = parser.parse_args(argv)
    try:
        _run(args)
    except (httpx.HTTPError, validate.DataError) as error:
        raise SystemExit(f"Stopped, and kept the last good tables. {error}") from error


def _run(args: argparse.Namespace) -> None:
    if args.command == "evaluate":
        _evaluate(*args.seasons)
        return
    if args.command == "simulate":
        _simulate(args.season, args.as_of)
        return
    if args.command == "tune":
        _tune(forecast=args.forecast)
        return
    if args.command == "build":
        _show_sizes(store.build(as_of=args.as_of))
        if args.publish:
            _publish()
        return
    if args.command == "refresh" or not args.no_download:
        everything = args.command == "refresh" and args.all
        new = download.refresh(data_dir() / "raw", everything=everything)
        for name, count in new.items():
            print(f"{name}: {count} new or changed files")
        _show_sizes(store.build())
    if args.command == "daily":
        _save_forecast(UPCOMING_SEASON)
        if args.publish:
            _publish()


def _show_sizes(tables: dict[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")


def _publish() -> None:
    print(f"Published {len(store.publish())} new or changed table files.")


def _save_forecast(season: int) -> None:
    """Save today's forecast, unless today has one or nothing has changed since the last."""
    now = _now()
    # Game dates are Eastern, so forecasts are dated the same way.
    today = now.tz_convert("America/New_York").tz_localize(None).normalize()
    root, days = forecasts_dir(), archive.saved_days(forecasts_dir(), season)
    if today in days:
        print(f"Today's forecast is already saved in {archive.folder(root, season, today)}.")
        return
    forecast = make_forecast(**{name: store.load(name) for name in store.TABLES}, season=season)
    tables = forecast.tables
    if days:
        about, saved = archive.load(root, season, days[-1])
        about.pop("made_at")
        same_files = saved.keys() == tables.keys()
        if (
            same_files
            and about == forecast.about
            and all(_same(saved[name], tables[name]) for name in tables)
        ):
            print(f"Nothing has changed since the forecast of {days[-1]:%Y-%m-%d}.")
            return
    made_at = {"made_at": f"{now:%Y-%m-%dT%H:%M:%SZ}"}
    path = archive.save(root, season, today, made_at | forecast.about, tables)
    favorite = forecast.teams.iloc[0]
    print(f"Saved {path}. Favorite: {favorite['name']}, {favorite['title']:.0%} to win the title.")


def _now() -> pd.Timestamp:
    return pd.Timestamp.now("UTC")


def _same(saved: pd.DataFrame, new: pd.DataFrame) -> bool:
    """Whether a table would be saved as the same text."""
    return saved.to_csv(index=False) == new.to_csv(index=False)


def _game_log() -> backtest.GameLog:
    return backtest.prepare(**{name: store.load(name) for name in store.TABLES})


def _evaluate(first: int, last: int) -> None:
    log = _game_log().before(last + 1)
    predictions = {
        name: backtest.walk_forward(model(), log).predictions for name, model in MODELS.items()
    }
    table = metrics.scoreboard(predictions, BASELINE.name, first, last)
    print(f"{first}-{last}, compared with {BASELINE.name!r}:\n")
    print(table.to_string(index=False, float_format="{:.4f}".format))


def _simulate(season: int, as_of: pd.Timestamp | None) -> None:
    tables = {name: store.load(name) for name in store.TABLES}
    forecast = make_forecast(**tables, season=season, as_of=as_of)
    about = forecast.about
    played = f"{about['games_played']} of {about['games_scheduled']} games played"
    count = f"{about['simulated_seasons']:,} simulated seasons"
    print(f"{season}, {played}, {count}, {about['model']} model:\n")
    table = forecast.teams.drop(columns=["team", "strength", "strength_sd"])
    print(table.to_string(index=False, float_format="{:.3f}".format))


def _tune(*, forecast: bool) -> None:
    log = _game_log()
    last = LAST_COMPLETED_SEASON if forecast else tuning.TUNE_LAST
    season = last + 1  # the first one the result may predict
    print(f"Fitting on {tuning.TUNE_FIRST}-{last}. Current values are in brackets.\n")
    for name in MODELS:
        current = model_for(season, name)
        fitted = tuning.tune(current, log, last).parameters
        values = [f"{k}={v:.2f} ({current.parameters[k]:.2f})" for k, v in fitted.items()]
        print(f"{name}: {', '.join(values)}")
    model, games = model_for(season, PREFERRED.name), store.load("games")
    replay = backtest.walk_forward(model, log)
    change = tune_season_change(replay, log, games, tuning.TUNE_FIRST, last)
    print(f"Change after a forecast: {change:.2f} ({season_change_for(season):.2f})")
    doubt = tune_roster_doubt(model, log, games, tuning.TUNE_FIRST, last, change)
    print(f"Doubt before rosters are final: {doubt:.2f} ({model.roster_sd:.2f})")
