"""Command line entry point. Run `hoopothesis --help` for the list of commands."""

import argparse
from datetime import date

import pandas as pd

from hoopothesis.config import UPCOMING_SEASON, data_dir
from hoopothesis.data import download, store
from hoopothesis.evaluate import backtest, metrics, tuning
from hoopothesis.league.playoffs import playoff_format
from hoopothesis.models import BASELINE, MODELS, PREFERRED
from hoopothesis.sim import season_state, simulate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hoopothesis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    refresh = commands.add_parser("refresh", help="download new data, then rebuild the tables")
    refresh.add_argument("--all", action="store_true", help="also re-download past seasons")
    build = commands.add_parser("build", help="rebuild the tables without downloading")
    build.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD")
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
    commands.add_parser("tune", help="refit every model's parameters and print them")
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        _evaluate(*args.seasons)
        return
    if args.command == "simulate":
        _simulate(args.season, args.as_of)
        return
    if args.command == "tune":
        _tune()
        return
    if args.command == "refresh":
        new = download.refresh(data_dir() / "raw", everything=args.all)
        for name, count in new.items():
            print(f"{name}: {count} new or changed files")
        tables = store.build()
    else:
        tables = store.build(as_of=args.as_of)
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")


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
    log = _game_log()
    games = store.load("games").query("season == @season")
    state = season_state(games, as_of)
    rated = backtest.walk_forward(PREFERRED(), log).ratings_on(season, as_of)
    result = simulate(state, rated.subset(log.numbers(state.teams)), playoff_format(season))
    names = store.load("teams").query("season == @season").set_index("franchise_id")["name"]
    table = result.odds().assign(team=lambda t: t["team"].map(names))
    played = f"{state.played.sum()} of {len(state.played)} games played"
    print(f"{season}, {played}, {len(result):,} simulated seasons, {PREFERRED.name} model:\n")
    print(table.to_string(index=False, float_format="{:.3f}".format))


def _tune() -> None:
    log = _game_log()
    print(f"Fitting on {tuning.TUNE_FIRST}-{tuning.TUNE_LAST}. Current values are in brackets.\n")
    for name, model in MODELS.items():
        current = model()
        fitted = tuning.tune(current, log).parameters
        values = [f"{k}={v:.2f} ({current.parameters[k]:.2f})" for k, v in fitted.items()]
        print(f"{name}: {', '.join(values)}")
