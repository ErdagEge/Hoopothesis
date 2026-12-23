"""Team ratings for one season."""

import charts
import streamlit as st
from tables import PHASES, load_tables, season_names

from hoopothesis.analysis.summaries import team_summary
from hoopothesis.config import FIRST_MODERN_RULES_SEASON

team_games = load_tables()["team_games"]

st.title("Team ratings")
st.write("How good was each team, after accounting for how fast it played?")

season_box, phase_box, _ = st.columns([1, 2, 3])
season = season_box.selectbox("Season", sorted(team_games["season"].unique(), reverse=True))
phase = phase_box.segmented_control("Games", list(PHASES), default="Regular season", required=True)

chosen = team_games[(team_games["season"] == season) & (team_games["phase"] == PHASES[phase])]
table = team_summary(chosen).join(season_names(season), on="franchise_id")
rated = table.dropna(subset=["net_rating"])

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Net rating")
    st.caption("Points better or worse than opponents, per 100 possessions")
    charts.show(
        charts.ranked_bars(rated["name"], rated["net_rating"], "Points per 100 possessions")
    )
with right:
    st.subheader("Offense and defense")
    st.caption("Top right is best: scores efficiently and defends well")
    charts.show(charts.offense_defense(rated))

st.subheader("All teams")
st.dataframe(
    table[["name", "wins", "losses", "margin", "net_rating", "off_rating", "def_rating", "pace"]],
    hide_index=True,
    height="content",
    column_config={
        "name": "Team",
        "wins": "Wins",
        "losses": "Losses",
        "margin": st.column_config.NumberColumn("Margin per game", format="%+.1f"),
        "net_rating": st.column_config.NumberColumn("Net rating", format="%+.1f"),
        "off_rating": st.column_config.NumberColumn("Offensive rating", format="%.1f"),
        "def_rating": st.column_config.NumberColumn("Defensive rating", format="%.1f"),
        "pace": st.column_config.NumberColumn("Pace", format="%.1f"),
    },
)

coverage = chosen["possessions"].notna().mean()
if coverage < 1:
    st.caption(
        f"Ratings use the {coverage:.0%} of games with a complete box score. "
        "Wins, losses and margin use every game played."
    )
if season == 2018 and PHASES[phase] == "regular":
    st.caption(
        "Las Vegas forfeited its August 3 game at Washington. It counts in the official "
        "standings but not here, because it wasn't played."
    )
if season < FIRST_MODERN_RULES_SEASON:
    st.caption("Before 2006 the league played 20-minute halves with a 30-second shot clock.")

with st.expander("How ratings are calculated"):
    st.markdown(
        "Teams that play faster score and allow more points, so raw totals mislead. Ratings "
        "divide points by **possessions**, estimated from each box score:"
    )
    st.latex(
        r"\text{Poss} = \text{FGA} + 0.4\,\text{FTA} - 1.07\,"
        r"\frac{\text{OREB}}{\text{OREB} + \text{Opp DREB}}\,(\text{FGA} - \text{FGM})"
        r" + \text{TOV}"
    )
    st.latex(
        r"\text{Net rating} = 100\,\frac{\text{Points scored}}{\text{Poss}}"
        r" - 100\,\frac{\text{Points allowed}}{\text{Poss}}"
    )
    st.markdown(
        "In five seasons checked against play-by-play, the estimate averaged within about "
        "one possession per game of the true count. **Pace** is possessions per 40 minutes. "
        "These ratings describe what happened. They aren't adjusted for opponent strength."
    )
