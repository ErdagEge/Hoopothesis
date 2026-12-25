# Hoopothesis: Architecture and Build Plan

Status: phases 1 (data and league explorer), 2 (league rules), 3 (models and evaluation), 4 (simulator) and 5 (2027 forecast) are built. Phase 6 is a list of extensions, and the first one, player-based strength, is built. Phase 7 put the app online at [hoopothesis.streamlit.app](https://hoopothesis.streamlit.app).

## 1. Scope

| Decision | Choice |
|---|---|
| Audience | Portfolio piece, run locally first, then online (phase 7) |
| Seasons | Replay 2026 to check results, then forecast 2027 |
| Refresh | Daily at most; no live in-game model at first |
| Model depth | Team-level first, then player-based strength |
| Betting odds | Not included |
| Explanations | Formulas shown and explained in the app |
| Interface | Streamlit on top of a standalone Python package |

## 2. Structure

```
src/hoopothesis/
  data/       download, clean, validate, store as Parquet          built
  analysis/   descriptive statistics                               built
  league/     season rules, standings, tiebreakers, bracket        built
  models/     team-strength models behind one shared interface     built
  evaluate/   backtests, metrics, calibration, tuning              built
  sim/        season and playoff Monte Carlo, scenarios            built
  forecast/   settings for real forecasts, making and scoring them built
app/          Streamlit pages: display and controls only           built
data/         raw/ (dated snapshots), clean/ (Parquet), not in git
forecasts/    one folder per saved forecast, kept in git
published/    a copy of the clean tables for online copies of the app, kept in git
tests/
```

Dependencies run one way:

- `app` may import everything; nothing imports `app`.
- `analysis`, `league`, `models`, `evaluate`, `sim` and `forecast` never touch the network or the file system. They receive tables and return results.
- `evaluate` and `sim` know the model interface, never a specific model.
- `forecast` sits on top of `models`, `evaluate` and `sim`. Only the app and the command line use it.

`tests/test_architecture.py` enforces this, so swapping Streamlit for FastAPI later only replaces `app/`.

**Tools:** uv, pandas, NumPy, SciPy, Parquet, Plotly, Streamlit, pytest. The clean tables are small enough (about 130,000 rows at most) that pandas alone is fast; DuckDB can query the same files if play-by-play data is added later.

## 3. Data

### Sources

| Need | Source |
|---|---|
| Games, team box scores and player box scores, 2003 onward | `sportsdataverse/wehoop-wnba-data` Parquet files |
| 2027 schedule | ESPN scoreboard endpoint, one request per month (`dates=202705`) |
| Current rosters | ESPN roster endpoint, one request per team |

The 2027 schedule was checked: 375 games, 25 home and 25 away for every team. The ESPN endpoints are undocumented, so each response is saved and the app always reads the local copy. ESPN only offers today's rosters, so the tables can't be rebuilt as of a day before 2026-12-25, when the first ones were saved.

**Every morning**, a GitHub job (`.github/workflows/daily-forecast.yml`) runs `hoopothesis daily --publish`, which downloads the schedule and results again, rebuilds the tables and saves a forecast. If a download or a check fails, it stops and keeps the last good tables. Box scores can arrive days after a result, and a forecast doesn't wait for them.

ESPN's own files for 2026 were run through the same code as a rehearsal. The result matched the wehoop tables exactly: 354 games, with no difference in any column.

### Clean tables

| Table | One row per | Key contents |
|---|---|---|
| `games` | game | Eastern date, season, phase, both franchises, scores, neutral site, status (final, forfeit, scheduled or postponed) |
| `team_games` | team per game | margin, possessions, offensive and defensive efficiency, rest days, back-to-back |
| `teams` | franchise per season | stable franchise ID, name, conference, debut flag |
| `player_games` | player listed for a completed game | minutes, and box-score production in points. Players who sat out are included, with zero minutes |
| `rosters` | player on an upcoming-season team | franchise, player ID and name, from ESPN today |

Possessions use the Basketball-Reference formula:

```
FGA + 0.4 * FTA - 1.07 * OREB / (OREB + opponent DREB) * (FGA - FGM) + TOV
```

It was checked against counted play-by-play possessions on 1,211 matched games. The error is the
average difference per team per game.

| Season | Simple formula (FGA - OREB + TOV + 0.44 FTA) | Formula used |
|---|---|---|
| 2007 | +1.9 | -1.0 |
| 2011 | +1.9 | -0.7 |
| 2016 | +3.0 | +0.4 |
| 2021 | +2.9 | +0.6 |
| 2026 | +3.4 | +0.8 |

The simple formula runs high because ESPN leaves out offensive rebounds credited to the team.
The remaining drift means about two possessions of the long-term rise in pace may not be real.

### Known data problems

Each one gets an explicit cleaning rule and a test.

| Problem found | Rule |
|---|---|
| ESPN gives the 2027 Comets ID 4, used by the Houston team that folded after 2008. The Sun were ID 18. | Use our own franchise ID, keyed on source ID **and season**. 2027 Houston continues Connecticut. |
| All-Star games are marked as regular season | Exclude by game type |
| Commissioner's Cup finals are marked as regular season | Keep as a separate phase: they affect rest but not standings |
| Five games from 2003 and 2004 are missing from the source | Recorded in `reference/seasons.csv`; any other gap stops the build |
| One 2011 game (CHI at IND, June 4) appears twice | Remove duplicates by date, teams and score |
| A 2018 forfeit (LV at WSH, Aug. 3) has a 0-0 score and no winner | Count as a Washington win; exclude from ratings |
| 2020 was played at a single site but isn't flagged neutral | Override to neutral |
| Postponed games stay in the file after a new game is added for the new date | Drop the old one, unless both its teams still lack a game. Then it counts as still to be played, on the last day of the season. This matches both postponements since 2003 |
| A canceled game makes the season shorter | The game count may be short by the number of canceled games, and by no more |
| Playoff games are listed before their teams are known, with negative team IDs | Leave them out until both teams are set |
| 2027 box scores and late schedule months don't exist yet | A missing file is allowed for those only; any other missing file is an error |
| ESPN's schedule files change constantly because they include ticket prices | Ignore the ticket fields when deciding whether to keep a new snapshot |
| Some box scores cover only part of a game, and one is all zeros | Use a box score only if its made shots add up to the final score. Coverage is 73%, 88% and 92% in 2003-2005 and at least 94% after |
| Three box scores have negative team turnovers | Use the player total instead |
| Player minutes are missing for 25%, 12% and 5% of games in 2003-2005, and for 6% at most after | Judge those games by the players who were expected to play. From 2009 on, the build stops if more than 2% of a finished season's games lack them |
| Player minutes add up to about 190 per team instead of 200 until 2008 | Use each player's share of the team's minutes |
| A team's first box score of a season can be missing (all of 2003 and one team in 2004) | Never use a later list instead, because that would reveal who joined or left. Use the last known players, with extra doubt |
| A player can be listed twice in one box score | Keep the row with more minutes |
| The order of a player list could reveal who played most | Sort by player ID, never by minutes. A test shuffles the lists and expects the same predictions |
| 2003-2005 used 20-minute halves and a 30-second shot clock | Pace and efficiency models start in 2006; score-only models start in 2003 |

## 4. Models

### Shared interface

Every model expresses strength as **points relative to an average team**. That gives the simulator margins, which the tiebreakers need, and makes models directly comparable.

A model walks through history one day at a time:

```
start_season(teams, debuts, rosters)  carry strengths over the winter and place new teams
ratings()                             strengths, their covariance, home advantage and game noise
update(slate, results)                learn from one day's results, and from who played
```

The backtester asks for `ratings()`, predicts the day's games, and only then calls `update()`. A model never holds a result it shouldn't know. `Ratings` turns strengths into margins and probabilities, breaks a single matchup into its parts, and samples plausible sets of strengths for the simulator.

For any matchup:

```
expected margin = strength(home) - strength(away) + home advantage
P(home win)     = normal CDF(expected margin / sigma)
```

Sigma combines game-to-game noise (SD 11.7 points) with uncertainty about the teams. The terms in the first line are also the explanation shown to the user.

### Foundational models

| Model | Input | Conversion to points |
|---|---|---|
| Margin-adjusted Elo | Results in sequence | Scale that makes Elo's own probability match the shared formula |
| Efficiency | Margins adjusted to the league's average pace, in one regression over all opponents | Already in points |
| Pythagorean | Points for and against | Expected win rate through the inverse normal CDF |
| Bradley-Terry | Wins and losses | Log-odds rescaled to points |

Pythagorean and Bradley-Terry don't naturally produce margins, so their conversion is an approximation. They serve mainly as interpretable benchmarks.

### Players model

This is the default since phase 6. A team is as strong as the players it is expected to use:

```
strength(team) = 5 * sum over players of (share of the team's minutes) * value
```

| Part | How it works |
|---|---|
| A player's value | Points per 40 minutes against an average player. After a season, each team's strength is shared out among its players. Box scores decide who did more, and the values add up to what the team achieved |
| Box-score weights | Those of [Box Plus/Minus 2.0](https://www.basketball-reference.com/about/bpm2.html), halfway between its values for guards and centers. They were made for the NBA and are used as published |
| Across seasons | A weighted average in which older seasons count less, plus 100 minutes at a newcomer's level. Values follow players to new teams |
| Newcomers | All start at the same value, 2 points per 40 minutes below average |
| Expected minutes | A recent average in which newer games count more. The usual minutes from earlier seasons count as one game, and first-year players start at 11 minutes, their average |
| Who is on the team | The players listed for the last game. Before a season's first game, those listed for that game, which teams announce in advance. If that list is missing, or the season hasn't started, the last known players: ESPN's current rosters for the upcoming season, last season's final list for earlier ones |
| Learning from results | The same regression as Efficiency, with players in place of teams. Each game is judged by who really played, and for how long |
| Doubt | Follows from the doubt about each player. Until a team's season starts there is extra doubt, because its roster can still change |

At most 12 players count for a team. If they aren't expected to fill 200 minutes, newcomers are assumed to play the rest, so a half-signed winter roster isn't mistaken for a full one.

The other models don't see any of this, and nothing about them changed.

### Shared assumptions

- **Home advantage** is the average regular-season home margin, with a three-season half-life. Predictions barely change for half-lives from 1 to 15 seasons. It fell from about 3-4 points in most 2000s seasons to 1.5 +/- 0.4 across 2021-26.
- **Preseason strength** is last season's rating pulled toward average, except in the Players model. The fitted models keep about half.
- **Expansion teams** are rated by their players in the Players model. In the others they start at the average strength of earlier expansion teams, with a spread of 5 points. Only debuts before the season being predicted count, plus one assumed team at -5. The five debut teams since 2006 averaged -10.6 (Chicago), -10.1 (Atlanta), +1.4 (Golden State), -8.7 (Toronto) and -4.8 (Portland) points per game.
- **Rest** is left out. Playing on back-to-back days costs about 2.1 points in 2010-2021 (standard error 0.9), but it affects only 36 games in 2022-2024 and the gain there could be noise.

### Later models

GLMs, Kalman filters and Bayesian hierarchical models fit the same interface and supply uncertainty directly. In-game win probability needs a separate interface because it predicts from game state, not a matchup.

## 5. Simulator

For each simulated season:

1. Draw one set of team strengths from the model's estimate and its uncertainty, plus an allowance of 1.75 points per team for later change. Keep them to the end, so a misjudged team is misjudged in every game.
2. Keep completed games and simulate the remaining margins. Tied margins are resolved as overtime.
3. Build the standings and apply the tiebreakers.
4. Play the bracket: 1v8 and 4v5 on one side, 2v7 and 3v6 on the other.

**Output:** playoff, seed, Finals and title probabilities, and win distributions. With 10,000 seasons, simulation luck moves a chance by at most about 1 point.

**Speed:** 10,000 seasons of the 2027 schedule, with tiebreakers and playoffs, take about 0.1 seconds on this Mac. A test fails if it ever takes 2 seconds.

**Replays:** a forecast can start from any morning of a past season. Later results are hidden, and playoff series continue from their score that day.

**Allowance for change:** ratings describe a team today, but injuries, trades and form move it afterwards. Without an allowance, win ranges were slightly too narrow. The value was fitted to win totals from 2010-2021, where anything from 1.5 to 2 points did about equally well. The 2027 forecast uses 2.0, refitted through 2026.

### Tiebreakers

1. Head-to-head winning percentage
2. Winning percentage against teams at .500 or better at the end of the season
3. Head-to-head point differential
4. Overall point differential

**Source:** the "Tiebreak Procedure" section of the [WNBA standings page](https://www.wnba.com/standings), read on 2026-12-24. For ties of three or more teams, it says that teams are eliminated at each step, and that the process starts again from step 1 as soon as any team is eliminated.

**Evidence:** applied to actual results, these rules reproduce every playoff series in all 11 seasons from 2016 to 2026. Swapping steps 2 and 3 fails in 2025 (Seattle and Golden State). No season in that period needed steps 3 or 4, or a restart after step 1 failed, so hand-written tests cover those.

Two points the page leaves open:

| Question | What we do | How much it matters |
|---|---|---|
| Where do eliminated teams go? | They compete for the next place, starting from step 1 among themselves | The other reading ranks all the tied teams at once by the step that separated them. Both give the same playoff seeds in every season since 2016. In 3,000 simulated 2027 seasons, seeds 1 to 8 differed in 2.8% and the qualifying teams in 0.8% |
| What if all four steps are level? | Random draw | Very rare |

### Playoff formats

Stored as per-season configuration.

| Seasons | Format |
|---|---|
| 2016-2021 | Two single-game rounds with byes, then best-of-5, best-of-5; reseeded |
| 2022-2024 | Best-of-3 (2-1), best-of-5, best-of-5 |
| 2025-2027 | Best-of-3 (1-1-1), best-of-5 (2-2-1), best-of-7 (2-2-1-1-1) |

The 2027 series lengths are official. Its home-game pattern is assumed unchanged. Seasons before 2016 seeded teams by conference and aren't supported, so `playoff_format` refuses them.

### What-if scenarios

A scenario is a small set of changes applied on top of a fitted model:

| Control | Effect |
|---|---|
| Home advantage | Replaces the fitted value |
| Team adjustment | Adds or subtracts points, optionally between two dates |
| Rating sensitivity | Changes how fast ratings react; triggers a refit |
| Locked result | Fixes the winner; the margin is drawn to match |

Baseline and scenario use the same random numbers, so differences come from the change and not from simulation noise. Finished games never change, and a team adjustment without an end date also applies in the playoffs.

## 6. Evaluation

**No leakage.** Models only receive games before the prediction date. A test alters future results and confirms that earlier predictions don't change.

| Seasons | Use |
|---|---|
| 2003-2009 | Warm-up |
| 2010-2021 | Tuning, always predicting forward in time |
| 2022-2024 | Choosing between models |
| 2025-2026 | Final check, run once per finished model |
| 2027 | Genuinely unseen: forecasts are saved before games are played |

An untuned Elo was scored on 2010-2026 combined during planning, so 2025-26 was not perfectly untouched. 2027 is the cleanest test.

**Game-level metrics:** Brier score, log loss, margin error and calibration curves with uncertainty bands.

**Tuning:** parameters minimize the average surprise at the actual margins (Gaussian log score). Margins say more than wins and losses, so they pin the parameters down with fewer games. Run it with `hoopothesis tune`.

**Model comparisons:** paired bootstrap, resampling by date. A model replaces a simpler one only when the improvement is distinguishable from noise.

### Phase 3 results

Brier score, where lower is better:

| Model | 2010-2021 (tuning) | 2022-2024 (choosing) | 2025-2026 (final check) |
|---|---|---|---|
| Efficiency | 0.2123 | 0.2081 | 0.2110 |
| Pythagorean | 0.2133 | 0.2094 | 0.2116 |
| Elo | 0.2143 | 0.2107 | 0.2100 |
| Bradley-Terry | 0.2163 | 0.2113 | 0.2123 |
| Home court only | 0.2431 | 0.2492 | 0.2466 |

- **Every model clearly beats the baseline** in every period.
- **Efficiency is the default.** It led on 2010-2021 and 2022-2024. Its error was 1.0% lower than Elo's on 2010-2021 (95% interval 0.3% to 1.7%) and 1.3% lower on 2022-2024 (-0.2% to 2.7%). It also estimates its own uncertainty, which the simulator needs.
- **The final check didn't confirm that lead.** Elo was 0.5% better on 2025-2026, well within noise. Treat the two as equally good. The default stays, because changing it now would turn the final check into another round of choosing.
- **Pace adjustment is worth little.** Efficiency with plain margins had a 0.08% higher Brier score on 2010-2021.
- **Win probabilities are well calibrated** on 2025-2026, but actual margins were about 9% more spread out than predicted. Phase 5 refitted the noise for 2027.
- **Elo's row was scored twice.** Phase 4 changed how unsure Elo is about each team, because its preseason win ranges were too narrow in 2010-2024. Its 2025-2026 score is therefore not a first look, though it barely moved (0.2101 before).

### Phase 4 results

**Season-level metrics:** playoff-qualification Brier score and coverage of win-total ranges, measured in preseason and at 25%, 50% and 75% of the season. Title odds are reported but can't be validated properly with one champion a year.

These are for Efficiency. Each cell lists the four points in the season in that order.

Range columns count how often the real win total fell inside the 80% range shown in the app. Wins are whole numbers, so that range holds more than 80% of simulated seasons. "Expected" is the share it really holds, which is what an honest range should match.

| Seasons | Team-seasons | Real wins inside the 80% range | Expected | Average miss (wins) | Playoff Brier | Same chance for every team |
|---|---|---|---|---|---|---|
| 2010-2021 (fitting) | 144 | 81, 85, 85, 91% | 83, 85, 87, 90% | 4.1, 2.8, 2.0, 1.2 | 0.173, 0.086, 0.060, 0.045 | 0.222 |
| 2022-2024 | 36 | 78, 83, 89, 86% | 83, 84, 86, 89% | 5.1, 3.3, 1.8, 1.3 | 0.200, 0.174, 0.082, 0.099 | 0.222 |
| 2025-2026 (final check) | 28 | 82, 79, 75, 82% | 83, 83, 86, 88% | 6.0, 3.4, 2.9, 1.4 | 0.201, 0.064, 0.039, 0.009 | 0.243 |

Playoff scores start in 2016, when teams stopped qualifying by conference.

- **Ranges are honest on 2010-2024**, holding 85% on average against 86% expected. Those seasons were used to set or check the allowance.
- **They were slightly too narrow on 2025-2026**, holding 80% on average against 85% expected. With 28 team-seasons that could be chance. Margins were also more spread out than predicted in those seasons, so phase 5 refitted the noise and the allowance together for 2027.
- **Preseason playoff odds are only modestly better than guessing.** They improve quickly once games are played.

### Phase 5 results

**Two sets of parameters.** Past seasons keep the values fitted on 2010-2021, so their scores stay honest. The 2027 forecast uses values refitted on 2010-2026 with `hoopothesis tune --forecast`. A test checks that no past season gets the refitted values.

| Efficiency | Fitted through 2021 | Fitted through 2026 |
|---|---|---|
| Share of last season's strength kept | 0.55 | 0.55 |
| Doubt about a team before the season (points) | 4.1 | 4.2 |
| Randomness of one game (points) | 11.7 | 11.8 |
| Allowance for later change (points) | 1.75 | 2.0 |

- **Little changed.** The wider margins of 2025-2026 moved the noise by only 0.1 points, because 15 earlier seasons outweigh them. If 2027 margins are as spread out as in those two seasons, its ranges will again be slightly too narrow.
- **How many past seasons to learn from hardly matters.** Fitting on the last 3, 5, 8, 12 or all seasons gave almost the same average surprise per game on 2016-2026 (3.952 to 3.954). All seasons are used because that is the most stable choice.

**The forecast archive.** Each forecast is a dated folder, `forecasts/2027/<date>/`, with the settings, the team chances, the chances for every unplayed game and, since phase 6, every team's players. ESPN only offers today's rosters, so that last file is the lasting record of who was on each team. A forecast is never replaced, and nothing is saved on a day when nothing changed. The files are plain text in Git, so the commit history shows when each one was published. A date only becomes independent evidence once the forecast is pushed.

**The daily job.** GitHub runs it at 12:17 and 14:17 UTC, which is 8:17 and 10:17 in New York during the season. In 2026 the box-score files were usually updated by 6:30 there, and no 2027 game starts before noon. The second run is a second try, because GitHub can delay or drop scheduled jobs when it is busy. It stops if the day already has a forecast. Each run starts from an empty checkout and downloads everything, so nothing on any one computer is needed. Forecasts came out identical after rounding errors were added on purpose, so running on different machines doesn't create false changes. The runs cost nothing, because GitHub doesn't charge public repositories for its standard machines.

**The track record.** Each finished game is scored with the last forecast saved on or before its date, against the home-court baseline. Forfeits don't count, as in the backtest. Replaying 2026 mornings this way gives the same predictions as the backtest.

**Check for 2027.** The first forecast was saved on 2026-12-25, before the season's first game on 2027-05-07.

### Phase 6 results

**Player-based strength** was the first extension, because preseason forecasts ignored trades, free agency and the draft. The design was settled on 2010-2021, compared once with Efficiency on 2022-2024, and then scored on 2025-2026.

| | 2010-2021 (tuning) | 2022-2024 (choosing) | 2025-2026 (final check) |
|---|---|---|---|
| Brier score: Players | 0.2060 | 0.2006 | 0.2107 |
| Brier score: Efficiency | 0.2123 | 0.2081 | 0.2110 |
| Improvement, with 95% interval | 2.9% (1.9 to 4.0) | 3.6% (1.1 to 6.2) | 0.1% (-2.6 to 2.9) |
| Average miss of preseason win totals: Players | 3.6 | 3.6 | 5.3 |
| Average miss of preseason win totals: Efficiency | 4.1 | 5.1 | 6.0 |
| Preseason playoff Brier: Players | 0.117 | 0.165 | 0.157 |
| Preseason playoff Brier: Efficiency | 0.173 | 0.200 | 0.201 |

- **Players is the new default.** It beat Efficiency on the choosing seasons by more than noise can explain, which is this project's rule.
- **The final check didn't confirm the lead for single games.** The two models were level on 2025-2026. Players was 3.0% better in 2025 and 2.6% worse in 2026, the only one of the 17 seasons since 2010 in which it lost. No data problem was found in 2026. Going back now would turn the final check into another round of choosing, so the default stays, and 2027 decides.
- **The gain before a season depends on knowing the roster.** The preseason rows above use opening-day rosters. With last season's final rosters instead, which is what a winter forecast has, the average miss was 4.1, 5.2 and 6.4 wins: no better than Efficiency. A 2027 forecast should improve as signings and trades appear on ESPN's rosters.
- **Win ranges were too narrow on 2025-2026.** They held 76% of real totals against an expected 86% (Efficiency: 80% against 85%). On 2010-2024 they held 88% against 86%. Actual margins on 2025-2026 were about 10% more spread out than predicted, as for the other models.

What made the difference, measured on 2010-2021:

| Version | Change in Brier score against Efficiency |
|---|---|
| Rosters fixed on opening day | -0.0009, could be noise |
| Current rosters and minutes, no box scores | -0.0021 |
| Box scores added, with a simple rating (Game Score) | -0.0056 |
| Box scores with Box Plus/Minus weights | -0.0065 |
| The same, simplified (used) | -0.0061 |

A head start for second- and third-year players was tried too. It made no measurable difference on 2022-2024, so it was left out.

| Players | Fitted through 2021 | Fitted through 2026 |
|---|---|---|
| Weight of a season compared with the next one | 0.54 | 0.35 |
| Doubt about a player before the season (points per 40 minutes) | 1.96 | 2.0 |
| Randomness of one game (points) | 11.6 | 11.7 |
| How far below average newcomers start (points per 40 minutes) | 2.0 | 2.0 |
| Games until a game's minutes count for a third | 6.8 | 7.3 |
| Extra doubt while a roster can still change (points) | 3.3 | 3.8 |
| Allowance for later change (points) | 1.75 | 2.0 |

The extra doubt was fitted by replaying preseasons with last season's final rosters.

**What could improve it:** a value for newcomers that depends on their draft position, injury reports, and minutes for stars that aren't scaled down before a season, when 14 or 15 players share them.

**Saved forecasts.** The one from 2026-12-25 was made with Efficiency and stays as it is. Later ones use Players. Each forecast records its model, and the track record scores whatever was saved.

## 7. App pages

| Page | Purpose |
|---|---|
| Team ratings, Franchise history, League trends | Margins, pace, efficiency, home advantage and rest trends |
| Standings and playoffs | Final standings, how each tie was broken, and playoff results |
| Matchup | Win probability for any two teams, with a point-by-point breakdown and the players behind it |
| Season simulator | Playoff, seed and title odds for 2016-2027, from any date, with what-if changes marked against the original forecast |
| 2027 forecast | Every saved forecast, how the chances moved, and a live track record against the baseline |
| Model lab | Backtests, calibration, season-long forecasts and model comparison |
| Methods | Formulas, fitted parameters, assumptions and known limits |

### Online

The app runs on Streamlit Community Cloud. In December 2026 it was the free host that fit: it takes one app from a private repository, reads `uv.lock`, and updates the app after each push. Hugging Face needs a paid plan for apps like this one, and Render puts free apps to sleep after 15 minutes.

- **Data comes from the repository.** The daily job copies the clean tables to `published/`, and the app reads them when `data/clean` doesn't exist. It never depends on ESPN or wehoop being reachable when a visitor arrives. Finished seasons and the upcoming one are separate files, and only files with changes are written. A season's daily updates should add about 10 MB to the repository.
- **Memory is the tight limit.** The host guarantees 690 MB. The app used 708 MB after opening every page once. It now peaks at about 580 MB with four visitors, and 640 MB when they try many settings, because seasons are simulated in blocks, visitors share one copy of the tables and fewer backtests are kept. The simulated results are identical. These numbers were measured on a Mac. On the host, every page opened and switching models and seasons caused no trouble on 2026-12-25, but only the owner can see how much memory it uses there.
- **The project itself may not be installed there**, only its dependencies. `app/find_package.py` adds `src` to the import path.
- **The data source must be credited**, because its license is CC BY 4.0. The Methods page does.

## 8. Build plan

Each phase ends with something usable and a clear finish line.

| Phase | Build | Done when |
|---|---|---|
| **1. Data** (done) | Project setup, download, cleaning, clean tables, League Explorer | Every problem in section 3 has a passing test; game counts match each season's schedule |
| **2. League rules** (done) | Standings, tiebreakers, bracket formats | Playoff seeding for 2016-2026 is reproduced; hand-written cases cover the untested rules |
| **3. Models and evaluation** (done) | Backtester first, then Elo, efficiency, Pythagorean, Bradley-Terry; Matchup and Model Lab pages | The leakage test passes; every model is scored against the baseline |
| **4. Simulator** (done) | Season and playoff simulation, scenarios, Simulator page | The 2026 replay completes with checked season-level calibration; 10,000 seasons run in under 2 seconds |
| **5. 2027 forecast** (done) | Daily refresh command, dated forecast archive, Methods page | A preseason 2027 forecast is saved before May 7 |
| **6. Extensions** | One at a time. Done: player-based strength. Open: GLM, Kalman filter, Bayesian model, in-game model | It beats the current best model under section 6 |
| **7. Online** (done) | Tables published by the daily job, less memory, credits for the data | Anyone can open the app, and it shows each morning's forecast without help |

The backtester comes before the models so that no model is judged by eye.

## 9. Main risks

| Risk | Response |
|---|---|
| Offseason roster changes make preseason ratings stale | The Players model follows ESPN's current rosters and adds doubt until they are final; teams can be adjusted by hand |
| ESPN is slow to list a signing or trade | The forecast is only as current as ESPN's rosters. Every download is kept, so a forecast can be checked against what was known |
| Season odds are overconfident | Win-total coverage is tracked in Model Lab and the simulator allows for later change; both were refitted for 2027 and need refitting before each new season. Ranges were too narrow on 2025-2026, so watch this in 2027 |
| The daily job stops without anyone noticing | GitHub can email the owner when a run fails, if that is turned on in their notification settings. In a public repository, GitHub also switches off scheduled jobs after 60 days without any activity, so check the Actions tab if the updates stop. A missed day can't be made up, but the track record then uses the last forecast before each game |
| Free sources change or disappear | Dated local snapshots; the app never downloads from the sources |
| A bad change goes straight to the online app | GitHub runs all tests on every pull request (`.github/workflows/tests.yml`), once with the published tables and once with fresh data. It doesn't block merging, because that would also block the daily job's commits |
| Tests start failing because the season starts or players move | Tests that expect certain numbers use the tables as they were before the season, and pick players from the current rosters instead of naming them |
| The online host changes its limits or closes | Nothing in the code depends on that host except one short file. Any host that runs Python can serve the app from a copy of the repository |
| Tiebreaker details are wrong or change | Rules are isolated in `league/` and follow the WNBA standings page; check that page again before each season |
