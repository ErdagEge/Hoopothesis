# Hoopothesis

WNBA data analysis, win probability models and playoff simulation, with the math in front.

![Team ratings page](docs/team-ratings.jpg)

**Status:** everything in the first version is working, from the data pipeline to the 2027 forecast.
The first forecast was saved on December 25, 2026, more than four months before the season. The
[build plan](docs/ARCHITECTURE.md#8-build-plan) lists what could come next.

## Get started

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version for you.

```bash
uv run hoopothesis refresh
```

```bash
uv run streamlit run app/main.py
```

The first command downloads about 5 MB of free public data and builds the tables. The app
then runs entirely from those local files.

## What you can explore

| Page | Question it answers |
|---|---|
| Team ratings | How good was each team, after accounting for how fast it played? |
| Matchup | Who would win, by how much, and why? |
| Season simulator | Who makes the playoffs, who wins the title, and what would change that? |
| 2027 forecast | What did the model say before the games were played, and was it right? |
| Standings and playoffs | Who qualified, how were ties broken, and what happened next? |
| Franchise history | How has each franchise performed over time, wherever it has played? |
| League trends | How have home-court advantage, pace, efficiency and rest effects changed? |
| Model lab | Which model predicts best, and can its probabilities be trusted? |
| Methods | How is everything calculated, and what does it leave out? |

Every chart has a "Data and method" section with its numbers, formula and limits.

The standings follow the WNBA's published tiebreak procedure. Together with each season's
playoff format, they reproduce every playoff series from 2016 to 2026.

## Models

Four models rate every team in points compared with an average team: Elo, Efficiency,
Pythagorean and Bradley-Terry. They predict each day's games before seeing the results, and are
compared with a baseline that only knows about home court.

Parameters were fitted on 2010-2021. On 2025-2026, which was kept for a final check, every
model's error (Brier score) was 14% to 15% lower than the baseline's. The four are close to each
other, and the [full results](docs/ARCHITECTURE.md#phase-3-results) say where the differences are
too small to trust.

```bash
uv run hoopothesis evaluate --seasons 2025 2026
```

```bash
uv run hoopothesis tune
```

## Season simulator

The simulator plays out the rest of a season 10,000 times in about 0.1 seconds, with the real
schedule, tiebreakers and playoff format. You can change home advantage, make a team better or
worse, or decide games in advance, and see how the odds move.

```bash
uv run hoopothesis simulate --season 2026 --as-of 2026-08-01
```

Replaying past seasons shows how far to trust it. On 2010-2024, the win ranges shown in the app
held 85% of real totals, and honest ranges would have held 86%. On 2025-2026, the final check, they
held 80% against an expected 85%. The [full results](docs/ARCHITECTURE.md#phase-4-results) explain
the comparison and cover playoff odds too.

## 2027 forecast

```bash
uv run hoopothesis daily
```

This downloads the latest results, rebuilds the tables and saves a dated forecast in `forecasts/`.
It saves at most one a day, and none when nothing has changed. Saved forecasts are never replaced.
Commit and push them, so that the Git history proves they came before the games.

The forecast uses parameters refitted on 2010-2026. Past seasons keep the ones fitted on 2010-2021,
so their scores stay a fair test. Rosters aren't included, so a preseason forecast doesn't know
about trades, free agency or the draft.

## Data

The tables cover every season from 2003 to 2026, plus the full 2027 schedule.

| Table | One row per |
|---|---|
| `games` | game, played or scheduled, with rest days for both teams |
| `team_games` | team per completed game, with pace and efficiency |
| `teams` | franchise per season, with the name it used that year |

```python
from hoopothesis.data import store

games = store.load("games")
```

The build stops with an error if any season has the wrong number of games. Win-loss records
match ESPN's standings for 292 of 302 team-seasons. The other 10 are each one game short,
because five games from 2003 and 2004 are missing from the source.

Known problems in the raw data, and how each is handled, are listed in the
[architecture notes](docs/ARCHITECTURE.md#known-data-problems).

## Development

```bash
uv run pytest -n auto
```

```bash
uv run ruff check .
```

| Folder | Contents |
|---|---|
| `src/hoopothesis/data` | Download, clean, validate and store |
| `src/hoopothesis/analysis` | Statistics on the clean tables |
| `src/hoopothesis/league` | Standings, tiebreakers and playoff formats |
| `src/hoopothesis/models` | Team-strength models behind one interface |
| `src/hoopothesis/evaluate` | Backtests, scores and tuning |
| `src/hoopothesis/sim` | Season and playoff simulation, and what-if changes |
| `src/hoopothesis/forecast` | Forecasts of the upcoming season, and how they are scored |
| `forecasts` | Every saved forecast, by date |
| `app` | Streamlit pages and charts |
| `docs` | [Architecture and build plan](docs/ARCHITECTURE.md), [how to extend it](docs/EXTENDING.md) |

## Sources

- Game and box score data: [SportsDataverse / wehoop](https://github.com/sportsdataverse/wehoop-wnba-data),
  labeled CC BY 4.0
- 2027 schedule: ESPN's public scoreboard endpoint

This project isn't affiliated with the WNBA, ESPN or SportsDataverse.
