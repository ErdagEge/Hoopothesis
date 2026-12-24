# Hoopothesis

WNBA data analysis, win probability models and playoff simulation, with the math in front.

![Team ratings page](docs/team-ratings.jpg)

**Status:** the data pipeline, league explorer, league rules and win probability models are
working. The season simulator and a 2027 forecast come next. See the
[build plan](docs/ARCHITECTURE.md#8-build-plan).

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
| Standings and playoffs | Who qualified, how were ties broken, and what happened next? |
| Franchise history | How has each franchise performed over time, wherever it has played? |
| League trends | How have home-court advantage, pace, efficiency and rest effects changed? |
| Model lab | Which model predicts best, and can its probabilities be trusted? |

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
| `app` | Streamlit pages and charts |
| `docs` | [Architecture and build plan](docs/ARCHITECTURE.md), [how to extend it](docs/EXTENDING.md) |

## Sources

- Game and box score data: [SportsDataverse / wehoop](https://github.com/sportsdataverse/wehoop-wnba-data),
  labeled CC BY 4.0
- 2027 schedule: ESPN's public scoreboard endpoint

This project isn't affiliated with the WNBA, ESPN or SportsDataverse.
