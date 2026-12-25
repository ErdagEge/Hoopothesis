"""Facts about the real downloaded data. Skipped until `hoopothesis refresh` has run."""

import pytest

from hoopothesis.config import LAST_COMPLETED_SEASON
from hoopothesis.data import validate

pytestmark = pytest.mark.realdata


def test_all_checks_pass(tables):
    validate.check_games(tables["games"])


def test_2027_gives_every_team_25_home_and_25_away_games(tables):
    upcoming = tables["games"].query("season == 2027")
    assert set(upcoming["home"].value_counts()) == {25}
    assert set(upcoming["away"].value_counts()) == {25}


def test_every_team_game_has_a_mirror_image(tables):
    pairs = tables["team_games"].groupby("game_id")
    assert (pairs.size() == 2).all()
    assert (pairs["margin"].sum() == 0).all()
    assert (pairs["is_home"].sum() == 1).all()


def test_efficiency_values_are_plausible(tables):
    rated = tables["team_games"].dropna(subset=["possessions"])
    assert rated["pace"].between(50, 105).all()
    assert rated["off_rating"].between(40, 165).all()


def test_box_scores_are_nearly_complete_from_2006(tables):
    # The current season's can come in late.
    boxes = tables["team_games"]
    recent = boxes[boxes["season"].between(2006, LAST_COMPLETED_SEASON)]
    assert (
        recent.groupby("season")["possessions"].count().div(recent.groupby("season").size()).min()
        > 0.94
    )


def test_known_results(tables):
    games = tables["games"]
    by_date = games.set_index("date")
    forfeit = by_date.loc["2018-08-03"].query("home == 'mystics'").iloc[0]
    assert forfeit["status"] == "forfeit"
    assert forfeit["home_win"]
    assert len(by_date.loc["2011-06-04"].query("home == 'fever'")) == 1
