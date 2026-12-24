# Hoopothesis: Architecture and Build Plan

Status: phases 1 (data and league explorer) and 2 (league rules) are built. Phases 3 to 6 are planned.

## 1. Scope

| Decision | Choice |
|---|---|
| Audience | Portfolio piece, run locally first |
| Seasons | Replay 2026 to check results, then forecast 2027 |
| Refresh | Daily at most; no live in-game model at first |
| Model depth | Team-level first; player-based strength later |
| Betting odds | Not included |
| Explanations | Formulas shown and explained in the app |
| Interface | Streamlit on top of a standalone Python package |

## 2. Structure

```
src/hoopothesis/
  data/       download, clean, validate, store as Parquet          built
  analysis/   descriptive statistics                               built
  league/     season rules, standings, tiebreakers, bracket        built
  models/     team-strength models behind one shared interface     phase 3
  evaluate/   backtests, metrics, calibration                      phase 3
  sim/        season and playoff Monte Carlo, scenarios            phase 4
app/          Streamlit pages: display and controls only           built
data/         raw/ (dated snapshots), clean/ (Parquet), not in git
tests/
```

Dependencies run one way:

- `app` may import everything; nothing imports `app`.
- `analysis`, `league`, `models` and `sim` never touch the network or the file system. They receive tables and return results.
- `sim` knows the model interface, never a specific model.

`tests/test_architecture.py` enforces this, so swapping Streamlit for FastAPI later only replaces `app/`.

**Tools:** uv, pandas, NumPy, Parquet, Plotly, Streamlit, pytest. The clean tables are small enough (about 11,500 rows at most) that pandas alone is fast; DuckDB can query the same files if play-by-play data is added later.

## 3. Data

### Sources

| Need | Source |
|---|---|
| Games and team box scores, 2003 onward | `sportsdataverse/wehoop-wnba-data` Parquet files |
| 2027 schedule | ESPN scoreboard endpoint, one request per month (`dates=202705`) |

The 2027 schedule was checked: 375 games, 25 home and 25 away for every team. The ESPN endpoint is undocumented, so each response is saved and the app always reads the local copy.

### Clean tables

| Table | One row per | Key contents |
|---|---|---|
| `games` | game | Eastern date, season, phase, both franchises, scores, neutral site, status |
| `team_games` | team per game | margin, possessions, offensive and defensive efficiency, rest days, back-to-back |
| `teams` | franchise per season | stable franchise ID, name, conference, debut flag |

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
| Postponed games stay in the file | Filter by status |
| Some box scores cover only part of a game, and one is all zeros | Use a box score only if its made shots add up to the final score. Coverage is 73%, 88% and 92% in 2003-2005 and at least 94% after |
| Three box scores have negative team turnovers | Use the player total instead |
| 2003-2005 used 20-minute halves and a 30-second shot clock | Pace and efficiency models start in 2006; score-only models start in 2003 |

## 4. Models

### Shared interface

Every model expresses strength as **points relative to an average team**. That gives the simulator margins, which the tiebreakers need, and makes models directly comparable.

```
fit(games_before_date)      -> fitted state
strengths(state)            -> mean and uncertainty per team, in points
predict(state, matchup)     -> expected margin, spread, win probability, breakdown
sample(state, n)            -> n plausible sets of team strengths
```

For any matchup:

```
expected margin = strength(home) - strength(away) + home advantage + rest effect
P(home win)     = normal CDF(expected margin / sigma)
```

Sigma combines game-to-game noise (SD about 11-13 points in 2021-26) with uncertainty about the teams. The terms in the first line are also the explanation shown to the user.

### Foundational models

| Model | Input | Conversion to points |
|---|---|---|
| Margin-adjusted Elo | Results in sequence | Fitted points-per-Elo scale |
| Efficiency differential | Opponent-adjusted net rating | Multiply by expected pace / 100 |
| Pythagorean | Points for and against | Expected win rate through the inverse normal CDF |
| Bradley-Terry | Wins and losses | Log-odds rescaled to points |

Pythagorean and Bradley-Terry don't naturally produce margins, so their conversion is an approximation. They serve mainly as interpretable benchmarks.

### Shared assumptions

- **Home advantage** is estimated separately and weighted toward recent seasons. It fell from about 3-4 points in most 2000s seasons to 1.5 +/- 0.4 across 2021-26.
- **Preseason strength** is last season's rating pulled toward average. The amount is fitted.
- **Expansion teams** start below average with wide uncertainty. The five debut teams since 2006 averaged -10.6 (Chicago), -10.1 (Atlanta), +1.4 (Golden State), -8.7 (Toronto) and -4.8 (Portland) points per game. That is too few to fit precisely, so this is a stated assumption.
- **Rest** is included only if it improves held-out predictions.

### Later models

GLMs, Kalman filters and Bayesian hierarchical models fit the same interface and supply uncertainty directly. In-game win probability needs a separate interface because it predicts from game state, not a matchup.

## 5. Simulator

For each simulated season:

1. Draw one set of team strengths, so uncertainty carries through the whole season.
2. Keep completed games and simulate the remaining margins. Tied margins are resolved as overtime.
3. Build the standings and apply the tiebreakers.
4. Play the bracket: 1v8 and 4v5 on one side, 2v7 and 3v6 on the other.

**Output:** playoff, seed, Finals and title probabilities; win distributions; and the Monte Carlo error on each.

**Speed:** a throwaway prototype ran 10,000 seasons of the real 2027 schedule, with tiebreakers and playoffs, in about 0.55 seconds on this Mac. No compiled code is needed. In the finished `league/` code, standings, tiebreakers and the bracket take about 0.04 seconds of that.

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

Baseline and scenario use the same random numbers, so differences come from the change and not from simulation noise.

## 6. Evaluation

**No leakage.** Models only receive games before the prediction date. A test alters future results and confirms that earlier predictions don't change.

| Seasons | Use |
|---|---|
| 2003-2009 | Warm-up |
| 2010-2021 | Tuning, always predicting forward in time |
| 2022-2024 | Choosing between models |
| 2025-2026 | Final check, run once per finished model |
| 2027 | Genuinely unseen: forecasts are saved before games are played |

An untuned Elo has already been scored on 2010-2026 combined, so 2025-26 is not perfectly untouched. 2027 is the cleanest test.

**Game-level metrics:** Brier score, log loss, margin error and calibration curves with uncertainty bands. The untuned Elo scored a Brier of 0.214, against 0.247 for a baseline that only knows the home-win rate.

**Model comparisons:** paired bootstrap, resampling by date. A model replaces a simpler one only when the improvement is distinguishable from noise.

**Season-level metrics:** playoff-qualification Brier score and coverage of win-total ranges, measured in preseason and at 25%, 50% and 75% of the season. Title odds are reported but can't be validated properly with one champion a year.

## 7. App pages

| Page | Purpose |
|---|---|
| League Explorer | Margins, pace, efficiency, home advantage and rest trends |
| Standings and playoffs | Final standings, how each tie was broken, and playoff results |
| Matchup | Win probability for any two teams, with a point-by-point breakdown |
| Season Simulator | Playoff, seed and title odds, with scenario controls beside the baseline |
| Model Lab | Backtests, calibration and model comparison |
| Methods | Formulas, assumptions and known limits |

## 8. Build plan

Each phase ends with something usable and a clear finish line.

| Phase | Build | Done when |
|---|---|---|
| **1. Data** (done) | Project setup, download, cleaning, clean tables, League Explorer | Every problem in section 3 has a passing test; game counts match each season's schedule |
| **2. League rules** (done) | Standings, tiebreakers, bracket formats | Playoff seeding for 2016-2026 is reproduced; hand-written cases cover the untested rules |
| **3. Models and evaluation** | Backtester first, then Elo, efficiency, Pythagorean, Bradley-Terry; Matchup and Model Lab pages | The leakage test passes; every model is scored against the baseline |
| **4. Simulator** | Season and playoff simulation, scenarios, Simulator page | The 2026 replay completes with checked season-level calibration; 10,000 seasons run in under 2 seconds |
| **5. 2027 forecast** | Daily refresh command, dated forecast archive, Methods page | A preseason 2027 forecast is saved before May 7 |
| **6. Extensions** | One at a time: GLM, Kalman filter, Bayesian model, player-based strength, in-game model | It beats the current best model under section 6 |

The backtester comes before the models so that no model is judged by eye.

## 9. Main risks

| Risk | Response |
|---|---|
| Offseason roster changes make preseason ratings stale | Wide preseason uncertainty and manual team adjustments; player-based strength is the leading extension |
| Season odds are overconfident | Check win-total coverage and widen the strength uncertainty if needed |
| Free sources change or disappear | Dated local snapshots; the app never reads from the network |
| Tiebreaker details are wrong or change | Rules are isolated in `league/` and follow the WNBA standings page; check that page again before each season |
