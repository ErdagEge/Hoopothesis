"""The upcoming season's saved forecasts, and how they turned out."""

import charts
import pandas as pd
import streamlit as st
from backtests import backtest_for
from saved import load_saved
from tables import load_tables, season_names

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.evaluate import metrics
from hoopothesis.forecast import FITTED_THROUGH, last_predictions
from hoopothesis.models import BASELINE

season = UPCOMING_SEASON
st.title(f"{season} forecast")
st.write("What did the model say before the games were played, and was it right?")

saved = load_saved(season)
if not saved:
    st.write("No forecast has been saved yet. Save one, then reload this page:")
    st.code("uv run hoopothesis daily", language="bash")
    st.stop()


def day_name(day: pd.Timestamp) -> str:
    return f"{day:%B} {day.day}, {day.year}"


names = season_names(season)["name"]
games = load_tables()["games"].query("season == @season")
day = st.selectbox("Forecast saved on", list(saved)[::-1], format_func=day_name, width=280)
about, tables = saved[day]

st.subheader("Chances")
st.caption(
    f"Made with the {about['model']} model, with {about['games_played']} of "
    f"{about['games_scheduled']} regular-season games played. The Season simulator page shows "
    "today's chances and lets you change things."
)
percent = {
    name: st.column_config.ProgressColumn(
        label, format="%.0f%%", min_value=0, max_value=100, color="primary"
    )
    for name, label in {"playoffs": "Playoffs", "finals": "Finals", "title": "Title"}.items()
}
teams = tables["teams"]
st.dataframe(
    teams.assign(
        **100 * teams[list(percent)],
        likely=teams["wins_low"].astype(str) + " to " + teams["wins_high"].astype(str),
    ),
    hide_index=True,
    height="content",
    column_order=["name", "strength", "wins", "likely", *percent],
    column_config={
        "name": "Team",
        "strength": st.column_config.NumberColumn("Strength (points)", format="%+.1f"),
        "wins": st.column_config.NumberColumn("Average wins", format="%.1f"),
        "likely": "Likely wins (80% range)",
        **percent,
    },
)

if len(saved) > 1:
    st.subheader("How chances have changed")
    st.caption("From every forecast saved so far")
    team = st.selectbox("Team", teams["team"], format_func=names.get, width=280)
    history = pd.concat([t["teams"].assign(date=d) for d, (_, t) in saved.items()])
    mine = history[history["team"] == team]
    charts.show(
        charts.chance_history(mine["date"], {"Playoffs": mine["playoffs"], "Title": mine["title"]})
    )

st.subheader("Next games")
upcoming = tables["games"].head(10)
at_home = upcoming["home_win_probability"] >= 0.5
st.dataframe(
    pd.DataFrame(
        {
            "date": upcoming["date"],
            "game": upcoming["away"].map(names) + " at " + upcoming["home"].map(names),
            "favorite": upcoming["home"].where(at_home, upcoming["away"]).map(names),
            "chance": 100
            * upcoming["home_win_probability"].where(at_home, 1 - upcoming["home_win_probability"]),
            "margin": upcoming["expected_margin"].abs(),
        }
    ),
    hide_index=True,
    height="content",
    column_config={
        "date": st.column_config.DateColumn("Date", format="MMM D"),
        "game": "Game",
        "favorite": "Favorite",
        "chance": st.column_config.NumberColumn("Chance to win", format="%.0f%%"),
        "margin": st.column_config.NumberColumn("Expected margin", format="%.1f"),
    },
)

st.subheader("Track record")
predictions = last_predictions({d: t["games"] for d, (_, t) in saved.items()}, games)
if predictions.empty:
    opening = games["date"].min()
    st.write(
        f"No forecast games have been played yet. The season opens on {day_name(opening)}. From "
        "then on, this section scores the last forecast saved before each game."
    )
else:
    baseline = backtest_for(season, BASELINE.name).predictions.set_index("game_id")
    simple = baseline.loc[predictions["game_id"]].reset_index()
    model, reference = metrics.summary(predictions), metrics.summary(simple)
    st.caption(
        f"The last forecast saved before each of {model['games']} finished games, compared with "
        "a baseline that only knows about home court. Lower errors are better."
    )
    tiles = st.columns(3)
    for tile, (key, label, style) in zip(
        tiles,
        (
            ("brier", "Error (Brier score)", ".3f"),
            ("margin_miss", "Average margin miss", ".1f"),
            ("favorite_won", "Favorite won", ".0%"),
        ),
        strict=True,
    ):
        tile.metric(label, format(model[key], style))
        tile.caption(f"Baseline: {reference[key]:{style}}")
    gap = metrics.compare(
        metrics.brier(predictions["home_win_probability"], predictions["home_win"]),
        metrics.brier(simple["home_win_probability"], simple["home_win"]),
        predictions["date"],
    )
    if gap["low"] < 0 < gap["high"]:
        st.write("There aren't enough games yet to tell the model and the baseline apart.")
    chart_side, _ = st.columns([2, 1])
    chart_side.markdown("**When it says 70%, does the home team win 70% of the time?**")
    with chart_side:
        charts.show(
            charts.calibration(
                metrics.calibration(
                    predictions["home_win_probability"].to_numpy(),
                    predictions["home_win"].to_numpy(),
                )
            )
        )

with st.expander("Data and method"):
    parameters = ", ".join(
        f"{name.replace('_', ' ')} {value:g}" for name, value in about["parameters"].items()
    )
    st.markdown(
        f"This forecast uses results through {day_name(pd.Timestamp(about['results_through']))} "
        f"and the {about['model']} model, fitted on seasons through {FITTED_THROUGH} "
        f"({parameters}). Team chances come from {about['simulated_seasons']:,} simulated seasons."
    )
    st.markdown(
        "A job on GitHub makes a forecast every morning and saves it if anything has changed. A "
        "saved forecast is never replaced. The files are in the project's `forecasts` folder, so "
        "its Git history shows when each one was published. Run `git pull` to get the latest."
    )
    st.markdown(
        "Game chances treat every game as if it were played on the day of the forecast. Only the "
        "last forecast before a game counts in the track record."
    )
