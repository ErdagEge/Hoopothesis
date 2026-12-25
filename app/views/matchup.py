"""Win probability for any two teams, with the reasoning behind it."""

import charts
import numpy as np
import pandas as pd
import streamlit as st
from backtests import load_backtests, team_number
from tables import load_tables, season_names

from hoopothesis.config import FIRST_MODERN_RULES_SEASON, UPCOMING_SEASON
from hoopothesis.models import BASELINE, MODELS, PREFERRED

st.title("Matchup")
st.write("Who would win, by how much, and why?")

log, backtests = load_backtests()
rated_models = [name for name in MODELS if name != BASELINE.name]

season_box, date_box, model_box = st.columns([1, 2, 1], gap="large")
season = season_box.selectbox("Season", range(UPCOMING_SEASON, FIRST_MODERN_RULES_SEASON - 1, -1))
model_name = model_box.selectbox("Model", rated_models, index=rated_models.index(PREFERRED.name))
games = load_tables()["games"].query("season == @season")
if games["status"].eq("scheduled").all():
    date = None
    date_box.markdown("**Preseason.** No games have been played yet.")
else:
    dates = [day.date for day in log.days if day.season == season]
    date = date_box.select_slider(
        "Ratings on the morning of",
        dates,
        value=dates[-1],
        format_func=lambda day: f"{day:%b} {day.day}",
        key=f"date-{season}",
    )


def ratings_for(name: str):
    backtest = backtests[name]
    return backtest.preseason[season] if date is None else backtest.ratings[date]


ratings = ratings_for(model_name)
teams = season_names(season)
strongest = sorted(teams.index, key=lambda team: -ratings.strength[team_number(log, team)])
home_box, away_box, court_box = st.columns([2, 2, 1], gap="large", vertical_alignment="bottom")
home = home_box.selectbox(
    "Home team", strongest, format_func=teams["name"].get, key=f"home-{season}"
)
away = away_box.selectbox(
    "Away team",
    [team for team in strongest if team != home],
    format_func=teams["name"].get,
    key=f"away-{season}",
)
neutral = court_box.toggle("Neutral site")

sides = team_number(log, home), team_number(log, away)
game = ratings.matchup(*sides, neutral=neutral)
chance = game.home_win_probability
favorite = home if game.expected_margin >= 0 else away
nickname = teams["abbreviation"]

st.subheader("Prediction")
tiles = st.columns(3)
tiles[0].metric(f"{teams['name'][home]} win", f"{chance:.0%}")
tiles[1].metric(f"{teams['name'][away]} win", f"{1 - chance:.0%}")
tiles[2].metric("Expected margin", f"{nickname[favorite]} by {abs(game.expected_margin):.1f}")

curve_side, parts_side = st.columns(2, gap="large")
with curve_side:
    st.markdown("**Likely results**")
    st.caption("Each side's area is that team's chance of winning")
    margins = np.linspace(-40, 40, 161)
    charts.show(
        charts.margin_curve(margins, game.density(margins), nickname[home], nickname[away], chance)
    )
with parts_side:
    st.markdown("**Where the margin comes from**")
    st.caption(f"Points in favor of {teams['name'][home]}")
    parts = pd.Series(
        {
            f"{nickname[home]} strength": game.home_strength,
            f"{nickname[away]} strength": -game.away_strength,
            "Home court": game.home_advantage,
            "Expected margin (total)": game.expected_margin,
        }
    )
    charts.show(charts.ranked_bars(parts.index, parts, "Points"))

with st.expander("Data and method"):
    st.latex(
        r"m = s_{\text{home}} - s_{\text{away}} + h"
        r"\qquad P(\text{home win}) = \Phi\!\left(\frac{m}{\sigma}\right)"
    )
    st.markdown(
        "Each strength $s$ is in points compared with an average team, so a strong opponent "
        "counts against you. $h$ is home advantage, an average of past home margins in which "
        f"recent seasons count more. $\\Phi$ is the normal curve, and $\\sigma$ is "
        f"{game.spread:.1f} points here. It covers both the randomness of a single game "
        f"({ratings.noise:.1f} points) and doubt about how good each team really is."
    )
    st.markdown(
        "The models know only past results. They don't know about injuries, trades or free "
        "agency, which matters most before a season starts."
    )

st.subheader("What each model says")
views = []
for name in rated_models:
    view = ratings_for(name).matchup(*sides, neutral=neutral)
    views.append(
        {
            "model": name,
            "home": 100 * view.home_win_probability,
            "away": 100 * (1 - view.home_win_probability),
            "margin": view.expected_margin,
        }
    )
st.dataframe(
    views,
    hide_index=True,
    column_config={
        "model": "Model",
        "home": st.column_config.NumberColumn(f"{teams['name'][home]} win", format="%.0f%%"),
        "away": st.column_config.NumberColumn(f"{teams['name'][away]} win", format="%.0f%%"),
        "margin": st.column_config.NumberColumn(
            f"Margin for {teams['name'][home]}", format="%+.1f"
        ),
    },
)
