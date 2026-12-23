"""League-wide trends across seasons."""

import charts
import streamlit as st
from tables import PHASES, load_tables

from hoopothesis.analysis import rest, summaries
from hoopothesis.config import FIRST_MODERN_RULES_SEASON, FIRST_SEASON, LAST_COMPLETED_SEASON

SEASON = st.column_config.NumberColumn("Season", format="%d")


@st.cache_data
def back_to_back_effect(games):
    return rest.back_to_back_effect(games)


st.title("League trends")
st.write("How has the league changed, and what does it mean for predicting games?")

range_box, phase_box, _ = st.columns([3, 2, 1], gap="large")
first, last = range_box.slider(
    "Seasons",
    FIRST_SEASON,
    LAST_COMPLETED_SEASON,
    (FIRST_MODERN_RULES_SEASON, LAST_COMPLETED_SEASON),
)
phase = phase_box.segmented_control("Games", list(PHASES), default="Regular season", required=True)

data = load_tables()
in_range = data["games"][data["games"]["season"].between(first, last)]
team_games = data["team_games"][data["team_games"]["season"].between(first, last)]
games = in_range[in_range["phase"] == PHASES[phase]]
trends = summaries.season_trends(team_games[team_games["phase"] == PHASES[phase]])
court_margins = summaries.home_court_margins(games)["home_margin"]

played = int(trends["games"].sum())
tiles = st.columns(4)
tiles[0].metric("Games", f"{played:,}")
if len(court_margins):
    edge = summaries.home_edge(court_margins)
    tiles[1].metric("Average home margin", f"{edge['home_margin']:+.1f} points")
    tiles[2].metric("Home team wins", f"{edge['home_win_rate']:.0%}")
close = (trends["share_within_5"] * trends["games"]).sum() / played
tiles[3].metric("Decided by 5 points or fewer", f"{close:.0%}")

st.subheader("Home-court advantage")
if len(court_margins):
    home = summaries.home_advantage(games)
    missing = " 2020 is absent because every game was played at one site." * (first <= 2020 <= last)
    st.caption(f"Average home margin, with 95% confidence intervals.{missing}")
    if PHASES[phase] == "playoffs":
        st.caption(
            "In the playoffs the better team hosts more games, so this mixes home court with "
            "team quality."
        )
    charts.show(charts.season_intervals(home, "home_margin", "Points"))
    with st.expander("Data and method"):
        st.dataframe(
            home[["season", "games", "home_margin", "low", "high", "home_win_rate"]],
            hide_index=True,
            column_config={
                "season": SEASON,
                "games": "Games",
                "home_margin": st.column_config.NumberColumn("Home margin", format="%+.1f"),
                "low": st.column_config.NumberColumn("95% low", format="%+.1f"),
                "high": st.column_config.NumberColumn("95% high", format="%+.1f"),
                "home_win_rate": st.column_config.NumberColumn("Home wins", format="percent"),
            },
        )
        st.latex(r"\bar{m} \pm 1.96\,\frac{s}{\sqrt{n}}")
        st.markdown(
            "Here $\\bar{m}$ is the average home margin, $s$ its standard deviation and $n$ the "
            "number of games. One season is a small sample, so single-year jumps are mostly "
            "noise. Neutral-site games are excluded, including all of 2020."
        )
else:
    st.info("Every game in this range was at a neutral site. Choose more seasons.")

pace_side, efficiency_side = st.columns(2, gap="large")
with pace_side:
    st.subheader("Pace")
    st.caption("Possessions per team per 40 minutes")
    charts.show(charts.season_line(trends, "pace", "Possessions"))
with efficiency_side:
    st.subheader("Scoring efficiency")
    st.caption("Points per 100 possessions")
    charts.show(charts.season_line(trends, "efficiency", "Points"))
if first < FIRST_MODERN_RULES_SEASON:
    st.caption(
        "The jump in pace in 2006 is a rule change: 20-minute halves with a 30-second shot "
        "clock became 10-minute quarters with a 24-second clock."
    )
with st.expander("Data and method"):
    st.dataframe(
        trends[["season", "games", "pace", "efficiency", "box_score_coverage"]],
        hide_index=True,
        column_config={
            "season": SEASON,
            "games": "Games",
            "pace": st.column_config.NumberColumn("Pace", format="%.1f"),
            "efficiency": st.column_config.NumberColumn("Efficiency", format="%.1f"),
            "box_score_coverage": st.column_config.NumberColumn(
                "Games with full box scores", format="percent"
            ),
        },
    )
    st.markdown(
        "Possessions are estimated from box scores. Against play-by-play counts, the estimate "
        "was about 1 possession low in 2007 and 1 high in 2026, so roughly 2 possessions of the "
        "long-term rise in pace may come from the estimate rather than the game."
    )

st.subheader("Playing on back-to-back days")
st.caption("Change in the tired team's margin, with 95% confidence intervals. Regular season only.")
effect = back_to_back_effect(in_range)
if effect["games"].min() >= 20:
    charts.show(charts.effects(effect, "Points"))
else:
    st.info("Too few back-to-backs in this range to estimate an effect. Choose more seasons.")
with st.expander("Data and method"):
    st.dataframe(
        effect,
        hide_index=True,
        column_config={
            "situation": "Tired team",
            "games": "Games",
            "effect": st.column_config.NumberColumn("Effect", format="%+.1f"),
            "low": st.column_config.NumberColumn("95% low", format="%+.1f"),
            "high": st.column_config.NumberColumn("95% high", format="%+.1f"),
        },
    )
    st.latex(
        r"\text{margin} = s_{\text{home}} - s_{\text{away}} + h"
        r" + b_1\,[\text{home tired}] + b_2\,[\text{away tired}] + \varepsilon"
    )
    st.markdown(
        "Tired teams may also be weaker teams, so comparing raw margins would mislead. This "
        "regression estimates every team's strength $s$ each season, home advantage $h$ and the "
        "back-to-back costs together. An interval that crosses zero means the data can't "
        "rule out no effect."
    )
    st.dataframe(
        rest.back_to_back_rate(team_games),
        hide_index=True,
        column_config={
            "season": SEASON,
            "back_to_back_rate": st.column_config.NumberColumn(
                "Team games on back-to-backs", format="percent"
            ),
        },
    )

st.subheader("Winning margins")
st.caption("How many games were won by each margin")
distribution = summaries.margin_distribution(games)
charts.show(charts.margin_columns(distribution))
with st.expander("Data and method"):
    st.dataframe(
        distribution[["winning_margin", "home", "away"]],
        hide_index=True,
        column_config={
            "winning_margin": "Winning margin",
            "home": "Home wins",
            "away": "Away wins",
        },
    )
    st.markdown("Includes neutral-site games, where one team is still listed as the home team.")
