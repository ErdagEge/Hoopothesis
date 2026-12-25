# Hoopothesis

WNBA data analysis, win probability models and playoff simulation, with the math in front.

![Team ratings page](docs/team-ratings.jpg)

**Status:** everything in the first version is working, from the data pipeline to the 2027 forecast,
and teams are now rated through their players. The first forecast was saved on December 25, 2026,
more than four months before the season. The [build plan](docs/ARCHITECTURE.md#8-build-plan) lists
what could come next.

## Get started

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version for you.

```bash
uv run hoopothesis refresh
```

```bash
uv run streamlit run app/main.py
```

The first command downloads about 10 MB of free public data and builds the tables. The app
then runs entirely from those local files. You can skip it: without them, the app uses the tables
that the daily job last published.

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

Five models rate every team in points compared with an average team: Players, Elo, Efficiency,
Pythagorean and Bradley-Terry. They predict each day's games before seeing the results, and are
compared with a baseline that only knows about home court.

Players is used for forecasts. It gives every player a value from box scores and results, follows
players to their next team, and adds up whoever has been playing lately. The other four only see
team results.

Parameters were fitted on 2010-2021. On 2022-2024, the seasons for choosing a model, the Players
model's error (Brier score) was 3.6% lower than that of Efficiency, the best of the others. On
2025-2026, which was kept for a final check, the two were level. Every model was 14% to 15% better
than the baseline there. The [full results](docs/ARCHITECTURE.md#phase-6-results) say where
differences are too small to trust.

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
held 88% of real totals, and honest ranges would have held 86%. On 2025-2026, the final check, they
held only 76%, so recent ranges were too narrow. The
[full results](docs/ARCHITECTURE.md#phase-6-results) cover playoff odds too, and
[phase 4](docs/ARCHITECTURE.md#phase-4-results) explains the comparison.

## 2027 forecast

```bash
uv run hoopothesis daily
```

This downloads the latest results, rebuilds the tables and saves a dated forecast in `forecasts/`.
It saves at most one a day, and none when nothing has changed. Saved forecasts are never replaced.

You don't have to run it yourself. A [GitHub job](.github/workflows/daily-forecast.yml) does every
morning, before the day's first game, and commits what it saves to `main`. That way the Git history
proves the forecasts came before the games. An online copy of the app picks up each one by itself.
On your own computer, run `git pull`.

The repository's Actions tab shows every run and has a button to start one by hand. To get an email
when a run fails, turn on email for Actions in your GitHub notification settings.

The forecast uses parameters refitted on 2010-2026. Past seasons keep the ones fitted on 2010-2021,
so their scores stay a fair test.

Before the season, the forecast uses ESPN's current rosters, so signings and trades show up in the
next forecast after ESPN lists them. Until rosters settle, expect it to be no better than a forecast
from last year's results: that is how it did when past seasons were replayed with old rosters.

## Put the app online

The repository is ready for [Streamlit Community Cloud](https://streamlit.io/cloud), which is free
and can host one app from a private repository. You need to do this part yourself, because it
involves signing in and granting access:

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. While this repository is private, open Settings, then Linked accounts, and connect under "Source
   control". Streamlit then gets GitHub's `repo` permission, which covers **all your private
   repositories**, not only this one. Making this repository public avoids that step.
3. Choose "Create app", then this repository, the branch `main` and the file `app/main.py`. Pick a
   web address. Under "Advanced settings", keep Python 3.12. No secrets are needed.
4. An app from a private repository starts out private. To let anyone open it, change who can view
   it under "Share".

Every push to `main` updates the app, including the daily one. After changes to the code in `src/`,
restart it with "Reboot" in its "Manage app" menu. The app goes to sleep after 12 hours without
visitors, and the next visitor wakes it up.

An online copy never downloads anything from the data sources. It reads the tables in `published/`,
which the daily job keeps up to date. On your computer, the tables you built yourself come first.

## Data

The tables cover every season from 2003 to 2026, plus the full 2027 schedule.

| Table | One row per |
|---|---|
| `games` | game, played or scheduled, with rest days for both teams |
| `team_games` | team per completed game, with pace and efficiency |
| `teams` | franchise per season, with the name it used that year |
| `player_games` | player listed for a completed game, with minutes and box-score value |
| `rosters` | player on each 2027 team today, according to ESPN |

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
| `published` | The clean tables, for online copies of the app |
| `app` | Streamlit pages and charts |
| `docs` | [Architecture and build plan](docs/ARCHITECTURE.md), [how to extend it](docs/EXTENDING.md) |

## Sources

- Game and box score data: [SportsDataverse / wehoop](https://github.com/sportsdataverse/wehoop-wnba-data),
  labeled CC BY 4.0
- 2027 schedule and current rosters: ESPN's public scoreboard and roster endpoints
- Box-score weights: [Box Plus/Minus 2.0](https://www.basketball-reference.com/about/bpm2.html) by
  Daniel Myers, on Basketball-Reference

This project isn't affiliated with the WNBA, ESPN or SportsDataverse.
