"""Playoff and title odds from thousands of simulated seasons, with what-if changes."""

import charts
import numpy as np
import pandas as pd
import streamlit as st
from backtests import backtest_for, load_backtests, load_history, simulated
from tables import load_tables, season_names

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.forecast import season_change_for
from hoopothesis.league.playoffs import FIRST_LEAGUE_WIDE_SEASON
from hoopothesis.league.standings import season_standings
from hoopothesis.models import BASELINE, MODELS, PREFERRED
from hoopothesis.sim import Adjustment, Scenario, season_state

COUNT = 10_000
CHANCES = {"Title": "title", "Finals": "finals", "Playoffs": "playoffs", "Top seed": "top_seed"}

st.title("Season simulator")
st.write("Who makes the playoffs, who wins the title, and what would change that?")

log, _ = load_backtests()
season_box, date_box, model_box = st.columns([1, 2, 1], gap="large")
season = season_box.selectbox(
    "Season", range(UPCOMING_SEASON, FIRST_LEAGUE_WIDE_SEASON - 1, -1), key="season"
)
rated_models = [name for name in MODELS if name != BASELINE.name]
model_name = model_box.selectbox("Model", rated_models, index=rated_models.index(PREFERRED.name))
games = load_tables()["games"].query("season == @season")
names = season_names(season)
finished = games["home_win"].notna().all()
if games["home_win"].notna().any():
    dates = log.mornings(season)
    as_of = date_box.select_slider(
        "Results known before",
        dates,
        value=dates[0] if finished else dates[-1],
        format_func=lambda day: f"{day:%b} {day.day}",
        key=f"date-{season}",
    )
else:
    as_of = None
    date_box.markdown("**Preseason.** No games have been played yet.")

state = season_state(games, as_of)
ahead = np.flatnonzero(~state.played)
fitted = backtest_for(season, model_name).ratings_on(season, as_of).home_advantage


postponed = set(games.loc[games["status"] == "postponed", "game_id"])


def game_label(index: int, winner: str, loser: str) -> str:
    day = pd.Timestamp(state.date[index])
    when = "postponed" if state.game_id[index] in postponed else f"{day:%b} {day.day}"
    return f"{names['name'][winner]} beat {names['name'][loser]}, {when}"


with st.expander("What if?"):
    st.caption(
        "Change something and compare it with the original forecast. Finished games stay as they "
        "were."
    )
    left, right = st.columns(2, gap="large")
    home_advantage = left.slider(
        "Home advantage (points)",
        0.0,
        8.0,
        round(fitted, 1),
        0.1,
        key=f"home-{season}-{as_of}-{model_name}",
    )
    sensitivity = right.slider(
        "How strongly ratings react to new results",
        0.25,
        4.0,
        1.0,
        0.25,
        format="%.2fx",
        help="1x is the fitted value. Higher values trust new results more and last season less.",
        key="sensitivity",
    )
    changed_teams = left.multiselect(
        "Make teams better or worse",
        sorted(names.index, key=names["name"].get),
        format_func=names["name"].get,
        key=f"teams-{season}",
    )
    adjustments = []
    season_days = [pd.Timestamp(day) for day in np.unique(state.date)]
    for team in changed_teams:
        points = left.slider(
            f"{names['name'][team]} (points per game)", -10.0, 10.0, -3.0, 0.5, key=f"by-{team}"
        )
        window = left.select_slider(
            f"When it applies to {names['name'][team]}",
            season_days,
            (season_days[0], season_days[-1]),
            format_func=lambda day: f"{day:%b} {day.day}",
            help="A change that reaches the last day also applies in the playoffs.",
            key=f"window-{season}-{team}",
        )
        end = None if window[1] == season_days[-1] else window[1]
        adjustments.append(Adjustment(team, points, window[0], end))
    options = {}
    for i in ahead:
        home, away = state.teams[state.home[i]], state.teams[state.away[i]]
        options[game_label(i, home, away)] = (state.game_id[i], home)
        options[game_label(i, away, home)] = (state.game_id[i], away)
    picked = right.multiselect(
        "Decide games in advance",
        list(options),
        placeholder="Type a team or a date",
        disabled=not options,
        key=f"locked-{season}-{as_of}",
    )
    locked = dict(options[label] for label in picked)
    if len(locked) < len(picked):
        right.warning("You picked both results of one game. The last one counts.")

moved_home = round(fitted, 1) != home_advantage
scenario = Scenario(home_advantage if moved_home else None, tuple(adjustments), locked)
changed = moved_home or bool(adjustments) or bool(locked) or sensitivity != 1

original = simulated(season, as_of, model_name, COUNT)
result = simulated(season, as_of, model_name, COUNT, sensitivity, scenario) if changed else original
odds = result.odds().set_index("team")
before = original.odds().set_index("team")
if finished:
    real = season_standings(games)[0].set_index("franchise_id")

played = int(state.played.sum())
st.subheader("Chances")
st.caption(
    f"From {COUNT:,} simulated seasons, with {played} of {len(state.played)} regular-season games "
    "already played. Simulation luck can move a chance by about 1 point."
)
measure = st.segmented_control(
    "Chance of", list(CHANCES), default="Title", required=True, label_visibility="collapsed"
)
column = CHANCES[measure]
ranked = odds.sort_values([column, "wins"], ascending=False)
charts.show(
    charts.chances(
        ranked.index.map(names["name"]),
        ranked[column],
        before.loc[ranked.index, column] if changed else None,
    )
)

with st.expander("Data and method"):
    table = 100 * odds[["title", "finals", "semifinals", "playoffs", "top_seed"]]
    table.insert(0, "name", table.index.map(names["name"]))
    if changed:
        table["title_change"] = 100 * (odds["title"] - before["title"])
        table["playoffs_change"] = 100 * (odds["playoffs"] - before["playoffs"])
    percent = {"format": "%.1f%%"}
    change = {"format": "%+.1f"}
    st.dataframe(
        table,
        hide_index=True,
        height="content",
        column_config={
            "name": "Team",
            "title": st.column_config.NumberColumn("Title", **percent),
            "finals": st.column_config.NumberColumn("Finals", **percent),
            "semifinals": st.column_config.NumberColumn("Semifinals", **percent),
            "playoffs": st.column_config.NumberColumn("Playoffs", **percent),
            "top_seed": st.column_config.NumberColumn("Top seed", **percent),
            "title_change": st.column_config.NumberColumn("Title, change in points", **change),
            "playoffs_change": st.column_config.NumberColumn(
                "Playoffs, change in points", **change
            ),
        },
    )
    st.latex(
        r"s^{(k)} \sim \mathcal{N}(\hat{s}, \Sigma) \qquad "
        r"m_g^{(k)} = s_{\text{home}}^{(k)} - s_{\text{away}}^{(k)} + h + \varepsilon_g, \quad "
        r"\varepsilon_g \sim \mathcal{N}(0, \sigma^2)"
    )
    st.markdown(
        "Each simulated season $k$ draws one set of team strengths $s$ from what the model "
        "believes, $\\hat{s}$, and how unsure it is, $\\Sigma$, plus an allowance of "
        f"{season_change_for(season)} points for teams changing later on. Those strengths last "
        "all season. Every remaining game then gets a margin $m$, with home advantage $h$ and luck "
        "$\\varepsilon$. The WNBA's tiebreakers set the seeds, and the playoffs are played game by "
        "game in that season's format. A what-if forecast reuses the same luck in every game, so "
        "it differs only because of your changes."
    )
    st.markdown(
        "The Players model uses each team's latest list of players, but it can't know about later "
        "trades, injuries or players coming back. The other models know past results and nothing "
        "else. You can estimate the effect of news under 'What if?'."
    )

ranges_side, places_side = st.columns(2, gap="large")
with ranges_side:
    st.subheader("Wins")
    st.caption(
        "Average, with a range that held at least 80% of simulated seasons"
        + (". Diamonds are what really happened." if finished else "")
    )
    by_wins = odds.sort_values("wins", ascending=False)
    charts.show(
        charts.win_ranges(
            by_wins.index.map(names["name"]),
            by_wins["wins"],
            by_wins["wins_low"],
            by_wins["wins_high"],
            real.loc[by_wins.index, "wins"] if finished else None,
        )
    )
with places_side:
    st.subheader("Final standings")
    st.caption("Chance of finishing in each place. The top eight make the playoffs.")
    places = result.places().loc[by_wins.index]
    charts.show(charts.place_grid(names["abbreviation"].loc[places.index], places))

if finished:
    st.subheader("How chances changed during the season")
    st.caption("From the original forecast, updated every week")
    history = load_history(season, model_name)
    champion = history.groupby("team")["title"].last().idxmax()
    order = sorted(names.index, key=names["name"].get)
    team = st.selectbox(
        "Team",
        order,
        index=order.index(champion),
        format_func=names["name"].get,
        width=280,
        key=f"history-{season}",
    )
    mine = history[history["team"] == team]
    charts.show(
        charts.chance_history(mine["date"], {"Playoffs": mine["playoffs"], "Title": mine["title"]})
    )
