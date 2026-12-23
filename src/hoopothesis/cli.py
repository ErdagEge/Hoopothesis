"""Command line entry point: `hoopothesis refresh` and `hoopothesis build`."""

import argparse
from datetime import date

from hoopothesis.config import data_dir
from hoopothesis.data import download, store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hoopothesis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    refresh = commands.add_parser("refresh", help="download new data, then rebuild the tables")
    refresh.add_argument("--all", action="store_true", help="also re-download past seasons")
    build = commands.add_parser("build", help="rebuild the tables without downloading")
    build.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD")
    args = parser.parse_args(argv)

    if args.command == "refresh":
        new = download.refresh(data_dir() / "raw", everything=args.all)
        for name, count in new.items():
            print(f"{name}: {count} new or changed files")
        tables = store.build()
    else:
        tables = store.build(as_of=args.as_of)
    for name, table in tables.items():
        print(f"{name}: {len(table):,} rows")
