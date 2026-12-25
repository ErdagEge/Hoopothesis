"""One test for each known problem in the raw data."""

import pandas as pd
import pytest

from hoopothesis.config import UPCOMING_SEASON
from hoopothesis.data import clean

from .conftest import COMETS, LYNX, MYSTICS, STORM, SUN, raw_box, raw_games


def team_games(games: pd.DataFrame, *boxes: dict) -> pd.DataFrame:
    return clean.build_team_games(games, pd.DataFrame(boxes)).set_index("franchise_id")


def test_all_star_and_postponed_games_are_dropped():
    games = clean.build_games(
        raw_games(
            {},
            {"type_abbreviation": "ALLSTAR", "home_id": 98, "away_id": 99},
            {"status_type_name": "STATUS_POSTPONED", "home_score": 0, "away_score": 0},
        )
    )
    assert games["game_id"].tolist() == ["1"]


def test_cup_final_is_kept_apart_from_the_regular_season_but_affects_rest():
    games = clean.build_games(
        raw_games(
            {"type_abbreviation": "CC", "game_date": "2024-06-25"},
            {"game_date": "2024-06-26"},
        )
    )
    assert games["phase"].tolist() == ["cup_final", "regular"]
    assert games.loc[1, "home_days_since_last"] == 1


def test_repeated_game_is_counted_once():
    assert len(clean.build_games(raw_games({}, {}))) == 1


def test_two_scheduled_games_are_not_mistaken_for_repeats():
    upcoming = {
        "status_type_name": "STATUS_SCHEDULED",
        "status_type_completed": False,
        "home_score": 0,
        "away_score": 0,
    }
    games = clean.build_games(raw_games(upcoming, {**upcoming, "game_date": "2024-06-03"}))
    assert games["status"].tolist() == ["scheduled", "scheduled"]
    assert games["home_score"].isna().all()
    assert games["home_win"].isna().all()


def test_forfeit_is_a_home_win_without_a_margin_and_is_not_a_played_game():
    games = clean.build_games(
        raw_games(
            {
                "status_type_name": "STATUS_FORFEIT",
                "home_id": MYSTICS,
                "home_score": 0,
                "away_score": 0,
            },
            {"home_id": MYSTICS, "game_date": "2024-06-02"},
        )
    )
    forfeit, following = games.iloc[0], games.iloc[1]
    assert forfeit["home_win"]
    assert pd.isna(forfeit["home_margin"])
    assert pd.isna(following["home_days_since_last"])
    assert set(team_games(games, raw_box(2, MYSTICS, 80))["game_id"]) == {"2"}


def test_2020_is_neutral():
    games = clean.build_games(raw_games({"season": 2020, "game_date": "2020-08-01"}, {}))
    assert games["neutral"].tolist() == [True, False]


def test_new_comets_continue_the_sun_not_the_original_comets():
    games = clean.build_games(
        raw_games(
            {"season": 2008, "game_date": "2008-06-01", "home_id": COMETS},
            {"season": 2026, "game_date": "2026-06-01", "home_id": SUN},
            {"season": 2027, "game_date": "2027-06-01", "home_id": COMETS},
        )
    )
    assert games["home"].tolist() == ["original_comets", "sun", "sun"]


def test_unknown_team_and_unknown_final_status_are_errors():
    with pytest.raises(ValueError, match="Unknown .team ID, season."):
        clean.build_games(raw_games({"home_id": 12345}))
    with pytest.raises(ValueError, match="Unknown final status"):
        clean.build_games(raw_games({"status_type_name": "STATUS_SOMETHING_NEW"}))


def test_rest_restarts_each_season_and_counts_home_and_away_games():
    games = clean.build_games(
        raw_games(
            {"game_date": "2024-06-01"},
            {"game_date": "2024-06-02", "home_id": SUN, "away_id": LYNX},
            {"season": 2025, "game_date": "2025-06-01"},
        )
    )
    assert games.loc[1, "away_days_since_last"] == 1
    assert games.loc[[0, 2], "home_days_since_last"].isna().all()


def test_overtime_is_counted_for_halves_and_quarters():
    games = clean.build_games(
        raw_games(
            {
                "season": 2004,
                "game_date": "2004-06-01",
                "status_period": 3,
                "format_regulation_periods": 2,
            },
            {"status_period": 6},
        )
    )
    assert games["overtimes"].tolist() == [1, 2]
    played = team_games(games, raw_box(1, LYNX, 80))
    assert set(played["minutes"]) == {45, 50}


def test_possessions_match_a_hand_calculation():
    row = team_games(
        clean.build_games(raw_games({})),
        raw_box(1, LYNX, 80),
        raw_box(1, STORM, 70),
    ).loc["lynx"]
    # Offensive rebound share is 10 / (10 + 30). Misses are 70 - 40 = 30 and 70 - 35 = 35.
    lynx = 70 + 0.4 * 20 - 1.07 * 0.25 * 30 + 13
    storm = 70 + 0.4 * 20 - 1.07 * 0.25 * 35 + 13
    assert row["possessions"] == pytest.approx((lynx + storm) / 2)
    assert row["off_rating"] == pytest.approx(100 * 80 / row["possessions"])
    assert row["pace"] == pytest.approx(row["possessions"])


def test_each_team_is_paired_with_its_opponents_rebounds():
    row = team_games(
        clean.build_games(raw_games({})),
        raw_box(1, LYNX, 80, defensive_rebounds=40),
        raw_box(1, STORM, 70, defensive_rebounds=20),
    ).loc["lynx"]
    lynx = 70 + 0.4 * 20 - 1.07 * 10 / (10 + 20) * 30 + 13
    storm = 70 + 0.4 * 20 - 1.07 * 10 / (10 + 40) * 35 + 13
    assert row["possessions"] == pytest.approx((lynx + storm) / 2)


@pytest.mark.parametrize(
    "broken",
    [{"field_goals_made": 20}, {"field_goals_made": 0, "field_goals_attempted": 0}],
    ids=["partial", "all zeros"],
)
def test_incomplete_box_score_gives_no_efficiency_but_keeps_the_result(broken):
    table = team_games(
        clean.build_games(raw_games({})),
        raw_box(1, LYNX, 80, **broken),
        raw_box(1, STORM, 70),
    )
    assert table["possessions"].isna().all()
    assert table["margin"].to_dict() == {"lynx": 10, "storm": -10}


def test_negative_team_turnovers_do_not_lower_the_total():
    games = clean.build_games(raw_games({}))
    normal = team_games(games, raw_box(1, LYNX, 80, total_turnovers=12), raw_box(1, STORM, 70))
    broken = team_games(games, raw_box(1, LYNX, 80, total_turnovers=3), raw_box(1, STORM, 70))
    assert broken["possessions"].equals(normal["possessions"])


def test_espn_schedule_uses_the_eastern_date():
    event = {
        "id": "1",
        "date": "2027-05-08T02:00Z",
        "season": {"year": 2027, "type": 2},
        "status": {"period": 0, "type": {"name": "STATUS_SCHEDULED", "completed": False}},
        "competitions": [
            {
                "type": {"abbreviation": "STD"},
                "venue": {"fullName": "Arena"},
                "competitors": [
                    {"homeAway": "away", "team": {"id": str(LYNX)}, "score": "0"},
                    {"homeAway": "home", "team": {"id": str(COMETS)}, "score": "0"},
                ],
            }
        ],
    }
    game = clean.build_games(clean.parse_espn_schedule({"events": [event]})).iloc[0]
    assert game["date"] == pd.Timestamp("2027-05-07")
    assert (game["home"], game["away"], game["status"]) == ("sun", "lynx", "scheduled")


def test_playoff_games_without_teams_are_left_out():
    decided = {"season_type": 3, "type_abbreviation": "RD16"}
    games = clean.build_games(raw_games(decided, {**decided, "home_id": -1, "away_id": -2}))
    assert games["game_id"].tolist() == ["1"]


def test_only_canceled_regular_season_games_shorten_a_season():
    canceled = {"status_type_name": "STATUS_CANCELED", "status_type_completed": False}
    postponed = {**canceled, "status_type_name": "STATUS_POSTPONED"}
    raw = raw_games({}, postponed, canceled, {**canceled, "season_type": 3}, {"season": 2023})
    assert clean.canceled(raw, 2024) == 1
    assert clean.canceled(raw, 2023) == 0


def test_a_postponed_game_is_kept_only_while_its_season_lacks_it():
    postponed = {"status_type_name": "STATUS_POSTPONED", "status_type_completed": False}
    this_season = {**postponed, "season": UPCOMING_SEASON, "game_date": "2027-06-01"}
    following = {"season": UPCOMING_SEASON, "game_date": "2027-06-02"}
    games = clean.build_games(
        raw_games(postponed, this_season, {**this_season, "type_abbreviation": "CC"}, following)
    )
    assert games["status"].tolist() == ["postponed", "final"]
    assert games["game_id"].tolist() == ["2", "4"]
    # It wasn't played, so it isn't a game before the next one.
    assert games["home_days_since_last"].isna().all()
    assert games["home_win"].isna().tolist() == [True, False]


def test_games_without_a_new_date_are_told_from_replaced_ones():
    # a-b has a new date. The other two don't, so every team is one game short.
    postponed = pd.DataFrame({"home": ["a", "a", "b"], "away": ["b", "c", "d"]}, index=[7, 8, 9])
    short = pd.Series(1, index=list("abcd"))
    assert clean.without_new_date(postponed, short) == [8, 9]
    assert clean.without_new_date(postponed, short * 0) == []
    assert clean.without_new_date(postponed, pd.Series([1, 0, 1, 0], list("abcd"))) == [8]
