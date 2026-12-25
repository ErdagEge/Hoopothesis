# Extending Hoopothesis

The project is split into layers so new data, statistics and models can be added without
touching the rest. Each layer only knows about the ones before it.

```
sources -> data -> analysis, league, models -> evaluate, sim -> forecast -> app
```

`tests/test_architecture.py` enforces this. A new package under `src/hoopothesis/` fails the
tests until you list what it may not import, so the decision is always made on purpose.

## Add a dataset

1. Add a `Dataset` to `src/hoopothesis/data/sources.py` and include it in `DATASETS`:

   ```python
   PLAY_BY_PLAY = Dataset(
       name="play_by_play",
       url=f"{_WEHOOP}/pbp/parquet/play_by_play_{{key}}.parquet",
       keys=_PAST_SEASONS,
       suffix="parquet",
       live_keys=frozenset({str(LAST_COMPLETED_SEASON)}),
   )
   ```

   `uv run hoopothesis refresh` now downloads it and keeps dated snapshots. List files that may
   not exist yet in `optional_keys`. Read the files with `latest_files()`, which skips those.

2. Write a function in `clean.py` that turns the raw files into one tidy table. Use
   `franchise_ids()` for teams. Never join on source team IDs: ESPN reuses them.
3. Add the table to `store.TABLES` and `store.build()`. It needs a `season` column and must be
   sorted by it, because the published copy keeps the upcoming season in a separate file.
4. Add a check to `validate.py` for something you know must be true, such as a row count.
5. Publish the new tables, and commit `published/` together with the code:

   ```bash
   uv run hoopothesis build --publish
   ```

   Do this after any change to what the tables contain. The online app only has the published ones,
   so code that needs a new column would break it. The tests on GitHub catch that.

SportsDataverse also publishes play-by-play, lineups, shots and counted possessions in the same
format.

## Add a statistic

Add a function to `src/hoopothesis/analysis/` that takes clean tables and returns a table.
Keep it free of files, network calls and charts. Test it on simulated data where you know the
right answer, as `tests/test_analysis.py` does for the back-to-back regression.

## Add a page

Create `app/views/<name>.py` and list it in `PAGES` in `app/main.py`. Pages load tables, call
an analysis function and pass the result to a builder in `app/charts.py`. The tests open every
file in `app/views/` automatically.

## Add a model

1. Subclass `Model` in `src/hoopothesis/models/` and write three methods:

   | Method | Job |
   |---|---|
   | `begin()` | Start a season from `self.prior` and `self.prior_variance` |
   | `learn(slate, results)` | Take in one day's results |
   | `estimate()` | Return strengths in points, and their covariance |

   The base class handles carrying strengths over the winter, expansion teams and home
   advantage. Parameters are dataclass fields.
   If your model has a parameter for how fast it reacts to results, name it in `reacts_through`.
   The simulator's sensitivity control changes that one. By default it's `preseason_sd`.

   A model that follows players gets each team's list in `self.rosters` when a season begins, and
   who played in `results.lineups`. Players are numbers there, and `GameLog.players` holds their
   IDs. Return them from `players_now()` and the Matchup page lists them. `models/players.py` is an
   example.
2. Add it to `MODELS` in `models/__init__.py`. The backtester, the simulator, the app pages, and
   the leakage and accuracy tests then include it. Add its formula to `FORMULAS` in
   `app/views/methods.py`, and labels for any new parameters to `PARAMETERS`.
3. Run `uv run hoopothesis tune` and copy the fitted values into the defaults. Then run
   `uv run hoopothesis tune --forecast` and copy those into `_PARAMETERS` in
   `src/hoopothesis/forecast/settings.py`. Only forecasts of the upcoming season use them.
4. Compare it on 2022-2024 with `uv run hoopothesis evaluate`. Look at 2025-2026 only once it's
   finished. Changing a model after seeing those seasons makes them useless as a check.

## Add a what-if change

1. Add a field to `Scenario` in `src/hoopothesis/sim/scenario.py`, with a default that changes
   nothing.
2. Apply it in `src/hoopothesis/sim/season.py`. If it needs its own random numbers, give it its
   own stream in `simulate()`. Otherwise it shifts the luck in every later game, and comparisons
   with the original forecast become noisy.
3. Add a control to `app/views/simulator.py` and a test to `tests/test_sim.py`.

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
4. Run `uv run hoopothesis tune --forecast`. Copy the values into `forecast/settings.py`, including
   the allowance for change and the extra doubt about rosters (`roster_sd`), and move
   `FITTED_THROUGH` forward. Leave the models' own defaults alone, because past seasons are scored
   with them.
5. Check the [WNBA standings page](https://www.wnba.com/standings) for changes to the tiebreakers
   or playoff format.
