"""Win probability for any two teams, with the reasoning behind it."""

import charts
import numpy as np
import pandas as pd
import streamlit as st
from backtests import backtest_for, load_backtests, team_number
from tables import load_tables, player_names, season_names

from hoopothesis.config import FIRST_MODERN_RULES_SEASON, UPCOMING_SEASON
from hoopothesis.models import BASELINE, MODELS, PREFERRED

st.title("Matchup")
st.write("Who would win, by how much, and why?")

log, _ = load_backtests()
rated_models = [name for name in MODELS if name != BASELINE.name]

season_box, date_box, model_box = st.columns([1, 2, 1], gap="large")
season = season_box.selectbox("Season", range(UPCOMING_SEASON, FIRST_MODERN_RULES_SEASON - 1, -1))
model_name = model_box.selectbox("Model", rated_models, index=rated_models.index(PREFERRED.name))
games = load_tables()["games"].query("season == @season")
if games["home_win"].isna().all():
    date = None
    date_box.markdown("**Preseason.** No games have been played yet.")
else:
    dates = log.mornings(season)
    date = date_box.select_slider(
        "Ratings on the morning of",
        dates,
        value=dates[-1],
        format_func=lambda day: f"{day:%b} {day.day}",
        key=f"date-{season}",
    )


def ratings_for(name: str):
    backtest = backtest_for(season, name)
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
        "Only the Players model knows who is on each team. The others know past results and "
        "nothing else, so a trade reaches them slowly, through the games after it. No model reads "
        "injury reports."
    )

if ratings.players is not None:
    st.subheader("The players behind it")
    st.caption(
        "Expected from each player in the next game. The points they add make up the team's "
        "strength." + (" Rosters can still change before the season." if date is None else "")
    )
    people = ratings.players
    listed = pd.DataFrame(
        {
            "team": people.team,
            "player": player_names().reindex(log.players[people.player]).to_numpy(),
            "minutes": people.minutes,
            "value": people.value,
            "points": people.minutes / 40 * people.value,
        }
    )
    listed = listed[listed["minutes"] > 0].sort_values("minutes", ascending=False)
    # Adding zero turns -0.0 into 0.0.
    listed[["value", "points"]] = listed[["value", "points"]].round(1) + 0.0
    for side, number, team in zip(st.columns(2, gap="large"), sides, (home, away), strict=True):
        side.markdown(f"**{teams['name'][team]}**")
        side.dataframe(
            listed[listed["team"] == number],
            hide_index=True,
            height="content",
            column_order=["player", "minutes", "points", "value"],
            column_config={
                "player": "Player",
                "minutes": st.column_config.NumberColumn("Minutes", format="%.0f"),
                "points": st.column_config.NumberColumn("Points added", format="%+.1f"),
                "value": st.column_config.NumberColumn("Per 40 minutes", format="%+.1f"),
            },
        )
    with st.expander("Data and method"):
        st.markdown(
            "Points are compared with an average player. A value starts from earlier seasons: the "
            "box score decides who did more, and a team's values add up to what the team "
            "achieved. Every result then moves the values of those who played, by how long they "
            "played. Box scores miss a lot of defense, so treat a single player's value as a "
            "rough guide. The team totals are what past games have tested."
        )
        st.markdown(
            "Minutes are a recent average in which newer games count more. The list of players "
            "comes from the team's last game, from its first game before that, and from ESPN's "
            f"current rosters for {UPCOMING_SEASON} teams that haven't played yet. Who was missing "
            "from the last game is missing here too."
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
