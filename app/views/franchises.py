"""One franchise across every season, through relocations and renames."""

import charts
import streamlit as st
from tables import load_tables

from hoopothesis.analysis.summaries import franchise_history
from hoopothesis.config import UPCOMING_SEASON

data = load_tables()
teams = data["teams"]
regular = data["team_games"].query("phase == 'regular'")


def label(franchise_id: str) -> str:
    """Latest name, plus earlier names or the year the team folded."""
    identities = teams[teams["franchise_id"] == franchise_id].sort_values("season")
    names = list(dict.fromkeys(identities["name"]))
    last = identities["season"].max()
    if last < UPCOMING_SEASON:
        return f"{names[-1]} (folded after {last})"
    if len(names) > 1:
        return f"{names[-1]} (formerly {', '.join(names[:-1])})"
    return names[-1]


st.title("Franchise history")
st.write("How has each franchise performed over time, wherever it has played?")

labels = {label(franchise_id): franchise_id for franchise_id in teams["franchise_id"].unique()}
chooser, _ = st.columns([3, 2])
franchise_id = labels[chooser.selectbox("Franchise", sorted(labels))]

history = franchise_history(regular, franchise_id).merge(
    teams[teams["franchise_id"] == franchise_id], on="season"
)
st.subheader("Average margin per game")
st.caption("Regular season. Above zero means the team outscored its opponents.")
charts.show(
    charts.season_line(
        history,
        "margin",
        "Points per game",
        number="+.1f",
        zero_line=True,
        names=history["season"].astype(str) + " " + history["name"],
    )
)

with st.expander("Data and method"):
    st.dataframe(
        history[["season", "name", "conference", "games", "margin"]],
        hide_index=True,
        column_config={
            "season": st.column_config.NumberColumn("Season", format="%d"),
            "name": "Name",
            "conference": "Conference",
            "games": "Games",
            "margin": st.column_config.NumberColumn("Margin per game", format="%+.1f"),
        },
    )
    st.markdown(
        "History follows the franchise, not the city. The Connecticut Sun become the Houston "
        "Comets in 2027 and keep their record. The original Comets, who folded after 2008, "
        "are a separate franchise. Data starts in 2003, so earlier seasons aren't shown."
    )
