"""Standings, tiebreaks and playoff results for one season."""

from itertools import groupby

import streamlit as st
from tables import load_tables, season_names

from hoopothesis.config import LAST_COMPLETED_SEASON
from hoopothesis.league.playoffs import FIRST_LEAGUE_WIDE_SEASON, playoff_format
from hoopothesis.league.replay import replay_playoffs
from hoopothesis.league.standings import RANDOM_DRAW, STEPS, season_standings


@st.cache_data
def standings(games):
    return season_standings(games)


@st.cache_data
def playoffs(games):
    return replay_playoffs(games)


def ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    return f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th') }"


def step_text(step) -> str:
    """One tiebreak step in words, best team first."""
    if step.step == RANDOM_DRAW:
        return "Every step was level, so the order here is a random draw."
    is_pct = step.step in STEPS[:2]
    values = sorted(step.values.items(), key=lambda item: -item[1])
    shown = [
        f"{names[team]} {f'{value:.3f}'.removeprefix('0') if is_pct else f'{value:+.0f}'}"
        for team, value in values
    ]
    outcome = "" if len(step.kept) < len(step.values) else " (still level)"
    return f"{step.step}: {', '.join(shown)}{outcome}"


st.title("Standings and playoffs")
st.write("Who qualified, how were ties broken, and what happened next?")

chooser, _ = st.columns([1, 5])
season = chooser.selectbox("Season", range(LAST_COMPLETED_SEASON, FIRST_LEAGUE_WIDE_SEASON - 1, -1))
games = load_tables()["games"].query("season == @season")
names = season_names(season)["name"]
table, steps = standings(games)

st.subheader("Regular season")
st.caption("The top eight teams qualify, regardless of conference.")
places = playoff_format(season).teams
shown = table.assign(name=table["franchise_id"].map(names), qualified=table["place"] <= places)
st.dataframe(
    shown,
    column_order=[
        "place",
        "name",
        "wins",
        "losses",
        "win_pct",
        "games_behind",
        "point_differential",
        "qualified",
    ],
    hide_index=True,
    height="content",
    column_config={
        "place": st.column_config.NumberColumn("Place", width="small"),
        "name": "Team",
        "wins": "Wins",
        "losses": "Losses",
        "win_pct": st.column_config.NumberColumn("Win percentage", format="%.3f"),
        "games_behind": st.column_config.NumberColumn("Games behind", format="%.1f"),
        "point_differential": st.column_config.NumberColumn("Point differential", format="%+d"),
        "qualified": st.column_config.CheckboxColumn("Playoffs"),
    },
)

st.subheader("How ties were broken")
if steps:
    for place, group in groupby(steps, key=lambda step: step.place):
        group = list(group)
        winner = group[-1].kept[0]
        others = [names[team] for team in group[0].values if team != winner]
        st.markdown(f"**{ordinal(place)}: {names[winner]}** over {' and '.join(others)}")
        st.markdown("\n".join(f"- {step_text(step)}" for step in group))
else:
    st.write("No teams finished with the same record.")
with st.expander("The tiebreak procedure"):
    st.markdown(
        "\n".join(f"{number}. {step}" for number, step in enumerate(STEPS, 1))
        + "\n\nWhen more than two teams are tied, teams are eliminated at each step. As soon as "
        "any team is eliminated, the process starts again from step 1. Teams that lose out "
        "then compete for the next place in the same way. The procedure comes from the "
        "[WNBA standings page](https://www.wnba.com/standings). It doesn't say what happens if "
        "all four steps are level, so a random draw is used."
    )

st.subheader("Playoffs")
if season == 2020:
    st.caption("Every 2020 game was played at one site, so nobody had home-court advantage.")
results = playoffs(games)
rounds = playoff_format(season).rounds
for column, playoff_round in zip(st.columns(len(rounds), gap="medium"), rounds, strict=True):
    with column:
        length = len(playoff_round.hosts)
        st.markdown(f"**{playoff_round.name}**")
        st.caption("Single game" if length == 1 else f"Best of {length}")
        for series in results[results["round"] == playoff_round.name].itertuples():
            with st.container(border=True):
                for seed, team, wins in (
                    (series.higher_seed, series.higher, series.higher_wins),
                    (series.lower_seed, series.lower, series.lower_wins),
                ):
                    line = f"{wins} · {names[team]} ({seed})"
                    st.markdown(f"**{line}**" if team == series.winner else line)
st.caption("Games won come first and seeds are in parentheses. Winners are in bold.")
