"""Hoopothesis web app. Run with `uv run streamlit run app/main.py`."""

from pathlib import Path

import find_package  # noqa: F401  must come first
import streamlit as st
from tables import load_tables

from hoopothesis.config import UPCOMING_SEASON

# To add a page, write app/views/<name>.py and list it here.
PAGES = [
    st.Page("views/teams.py", title="Team ratings", default=True),
    st.Page("views/matchup.py", title="Matchup"),
    st.Page("views/simulator.py", title="Season simulator"),
    st.Page("views/forecast.py", title=f"{UPCOMING_SEASON} forecast"),
    st.Page("views/standings.py", title="Standings and playoffs"),
    st.Page("views/franchises.py", title="Franchise history"),
    st.Page("views/trends.py", title="League trends"),
    st.Page("views/model_lab.py", title="Model lab"),
    st.Page("views/methods.py", title="Methods"),
]

st.set_page_config(page_title="Hoopothesis", layout="wide")
st.logo(Path(__file__).parent / "logo.svg", size="large")
page = st.navigation(PAGES, position="top")

try:
    load_tables()
except FileNotFoundError:
    st.title("No data yet")
    st.write("Download the WNBA data, then reload this page:")
    st.code("uv run hoopothesis refresh", language="bash")
    st.stop()

page.run()
