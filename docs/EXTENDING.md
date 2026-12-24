# Extending Hoopothesis

The project is split into layers so new data, statistics and models can be added without
touching the rest. Each layer only knows about the ones before it.

```
sources -> data -> analysis, league, models -> sim -> app
```

`tests/test_architecture.py` enforces this. A new package under `src/hoopothesis/` fails the
tests until you list what it may not import, so the decision is always made on purpose.

## Add a dataset

1. Add a `Dataset` to `src/hoopothesis/data/sources.py` and include it in `DATASETS`:

   ```python
   PLAYER_BOXES = Dataset(
       name="player_boxes",
       url=f"{_WEHOOP}/player_box/parquet/player_box_{{key}}.parquet",
       keys=_PAST_SEASONS,
       suffix="parquet",
       live_keys=frozenset({str(LAST_COMPLETED_SEASON)}),
   )
   ```

   `uv run hoopothesis refresh` now downloads it and keeps dated snapshots.

2. Write a function in `clean.py` that turns the raw files into one tidy table. Use
   `franchise_ids()` for teams. Never join on source team IDs: ESPN reuses them.
3. Add the table to `store.TABLES` and `store.build()`.
4. Add a check to `validate.py` for something you know must be true, such as a row count.

SportsDataverse also publishes player box scores, play-by-play, lineups, shots and counted
possessions in the same format.

## Add a statistic

Add a function to `src/hoopothesis/analysis/` that takes clean tables and returns a table.
Keep it free of files, network calls and charts. Test it on simulated data where you know the
right answer, as `tests/test_analysis.py` does for the back-to-back regression.

## Add a page

Create `app/views/<name>.py` and list it in `PAGES` in `app/main.py`. Pages load tables, call
an analysis function and pass the result to a builder in `app/charts.py`. The tests open every
file in `app/views/` automatically.

## Add a model

Models arrive in phase 3 of the [build plan](ARCHITECTURE.md#8-build-plan), as a
`hoopothesis.models` package. They will share one interface, described in
[section 4](ARCHITECTURE.md#4-models). Every model expresses team strength in points above or
below average, so any of them can feed the simulator and be compared in the same backtest.

`games` already has what the first models need: results, home and neutral sites, rest days, and
the 2027 schedule in the same format.

## Change a league rule

- **Playoff format:** add a `PlayoffFormat` in `src/hoopothesis/league/playoffs.py` and return it
  from `playoff_format()` for the seasons that use it.
- **Tiebreakers:** the steps are listed in order in `src/hoopothesis/league/standings.py`, in
  `STEPS` and `_VALUES`. Change both together, and add a hand-written case to
  `tests/test_standings.py` that fails without the new rule.

`hoopothesis.league.replay` rebuilds each real postseason from the standings and stops with an
error if the rules call for a series that was never played.

## Start a new season

1. Add the season to `src/hoopothesis/data/reference/seasons.csv`.
2. Update `reference/teams.csv` for new, renamed or relocated teams. A relocated team keeps its
   `franchise_id`. An expansion team gets a new one.
3. Move the season constants in `config.py` forward.
4. Check the [WNBA standings page](https://www.wnba.com/standings) for changes to the tiebreakers
   or playoff format.
