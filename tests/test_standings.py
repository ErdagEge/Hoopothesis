"""The tiebreak procedure, one rule at a time.

Real seasons never tested steps 3 and 4 or the restart, so these cases are built by hand. Each
is set up so that skipping or reordering a rule gives a different answer.
"""

import numpy as np
import pandas as pd
import pytest

from hoopothesis.league.standings import RANDOM_DRAW, STEPS, Season, rank, season_standings

HEAD_TO_HEAD, GOOD_TEAMS, HEAD_TO_HEAD_MARGIN, OVERALL_MARGIN = STEPS


def season(results: dict[str, tuple[int, int, int]], versions: int = 1) -> Season:
    """Build a season from pairs: {"AB": (wins for A, wins for B, A's total margin)}."""
    teams = len(set("".join(results)))
    wins, margin = np.zeros((2, versions, teams, teams))
    for (first, second), (won, lost, points) in results.items():
        a, b = ord(first) - ord("A"), ord(second) - ord("A")
        wins[:, a, b], wins[:, b, a] = won, lost
        margin[:, a, b], margin[:, b, a] = points, -points
    return Season(wins=wins, margin=margin, games=(wins + wins.swapaxes(1, 2))[0])


def solve(results) -> tuple[str, list]:
    """The order of finish as letters, and the tiebreak steps used."""
    trace = []
    order = rank(season(results), np.random.default_rng(0), trace)[0]
    return "".join(chr(ord("A") + team) for team in order), trace


def test_step_1_head_to_head_record_beats_a_better_margin():
    order, trace = solve({"AB": (2, 1, -30), "AC": (2, 1, 0), "BC": (3, 0, 50)})
    assert order == "ABC"
    assert [step.step for step in trace] == [HEAD_TO_HEAD]


def test_step_2_record_against_good_teams_beats_head_to_head_margin():
    # A won its games against C, who finished 4-2. B won its games against D, who finished 2-4.
    order, trace = solve(
        {
            "AB": (1, 1, -20),
            "AC": (2, 0, 2),
            "AD": (0, 2, -2),
            "BC": (0, 2, -2),
            "BD": (2, 0, 2),
            "CD": (2, 0, 2),
        }
    )
    assert order == "CABD"
    assert trace[-1].step == GOOD_TEAMS


def test_step_2_counts_teams_at_exactly_500():
    # A and B are 5-3. D, at exactly 4-4, is the only other team that counts on this step.
    # Leaving D out would send the tie to head-to-head margin, which favors B.
    order, trace = solve(
        {
            "AB": (1, 1, -20),
            "AC": (2, 0, 2),
            "AD": (2, 0, 2),
            "AE": (0, 2, -2),
            "BC": (2, 0, 2),
            "BD": (0, 2, -2),
            "BE": (2, 0, 2),
            "CD": (1, 1, 0),
            "CE": (2, 0, 2),
            "DE": (1, 1, 0),
        }
    )
    assert order == "ABDCE"
    assert [step.step for step in trace if step.place == 1] == [HEAD_TO_HEAD, GOOD_TEAMS]


def test_step_3_head_to_head_margin_beats_overall_margin():
    order, trace = solve({"AB": (1, 1, 3), "AC": (2, 0, 2), "BC": (2, 0, 60)})
    assert order == "ABC"
    assert trace[-1].step == HEAD_TO_HEAD_MARGIN


def test_step_4_overall_margin():
    order, trace = solve({"AB": (1, 1, 0), "AC": (2, 0, 2), "BC": (2, 0, 60)})
    assert order == "BAC"
    assert [step.step for step in trace] == list(STEPS)


def test_a_complete_tie_is_drawn_at_random():
    level = {"AB": (1, 1, 0), "AC": (2, 0, 10), "BC": (2, 0, 10)}
    order = rank(season(level, versions=4000), np.random.default_rng(0))
    assert np.mean(order[:, 0] == 0) == pytest.approx(0.5, abs=0.03)
    assert (order[:, 2] == 2).all()
    assert solve(level)[1][-1].step == RANDOM_DRAW


def test_procedure_restarts_at_step_1_after_an_elimination():
    # A, B and C beat each other in a circle, so step 1 can't separate them. Step 2 eliminates
    # C. Back at step 1, A beat B. Continuing to step 3 instead would favor B.
    order, trace = solve(
        {
            "AB": (2, 1, -30),
            "BC": (2, 1, 10),
            "AC": (1, 2, -5),
            "AD": (2, 0, 2),
            "BD": (2, 0, 2),
            "CD": (0, 2, -2),
            "AE": (0, 2, -2),
            "BE": (0, 2, -2),
            "CE": (2, 0, 2),
            "DE": (6, 0, 6),
        }
    )
    assert order == "DABCE"
    first = [step for step in trace if step.place == 2]
    assert [step.step for step in first] == [HEAD_TO_HEAD, GOOD_TEAMS, HEAD_TO_HEAD]
    assert first[1].kept == (0, 1)


def test_teams_left_over_start_again_among_themselves():
    # In the three-way tie A is best, then B, then C. But once A is placed, C beat B.
    order, _ = solve(
        {
            "AB": (1, 2, 0),
            "AC": (3, 0, 9),
            "BC": (1, 2, 0),
            "AD": (0, 2, -2),
            "BD": (1, 1, 0),
            "CD": (2, 0, 2),
            "DE": (0, 2, -2),
        }
    )
    assert order == "EACBD"


def test_a_team_is_not_eliminated_for_games_it_has_not_played():
    # Part-way through a season, A and B have split their games and C has met neither. C has no
    # head-to-head record, which is not the same as a record of zero.
    order, trace = solve(
        {
            "AB": (1, 1, 0),
            "AD": (1, 1, -5),
            "BD": (1, 1, -5),
            "CE": (2, 2, 30),
            "DE": (0, 2, -2),
        }
    )
    assert order.startswith("EC")
    assert [step.step for step in trace if step.place == 2] == list(STEPS)


def literal_procedure(one: Season) -> list[int]:
    """A slow, plain reading of the published text, to check the fast version against."""
    wins, margin, games = one.wins[0], one.margin[0], one.games
    pct = [wins[t].sum() / games[t].sum() for t in range(len(games))]

    def value(step: int, team: int, tied: list[int]) -> float:
        everyone = range(len(games))
        rivals = [
            [o for o in tied if o != team],
            [o for o in everyone if pct[o] >= 0.5 and o != team],
            [o for o in tied if o != team],
            list(everyone),
        ][step]
        if step < 2:
            return sum(wins[team][o] for o in rivals) / sum(games[team][o] for o in rivals)
        return sum(margin[team][o] for o in rivals)

    def best(tied: list[int]) -> int:
        if len(tied) == 1:
            return tied[0]
        for step in range(4):
            values = {team: value(step, team, tied) for team in tied}
            left = [team for team in tied if values[team] == max(values.values())]
            if len(left) < len(tied):
                return best(left)
        raise AssertionError("complete tie")

    order, unplaced = [], list(range(len(games)))
    while unplaced:
        top = max(pct[t] for t in unplaced)
        order.append(best([t for t in unplaced if pct[t] == top]))
        unplaced.remove(order[-1])
    return order


def test_fast_ranking_matches_a_literal_reading_of_the_rules():
    # Short seasons between few teams, so that most of them contain ties.
    rng = np.random.default_rng(3)
    versions, teams, meetings = 400, 7, 3
    upper = np.triu(np.ones((teams, teams)), 1)
    wins = rng.binomial(meetings, 0.5, (versions, teams, teams)) * upper
    wins += np.tril((meetings - wins).swapaxes(1, 2), -1)
    margin = rng.normal(0, 20, (versions, teams, teams)) * upper
    margin -= margin.swapaxes(1, 2)
    games = meetings * (1 - np.eye(teams))

    fast = rank(Season(wins, margin, games), rng)
    tied = 0
    for i in range(versions):
        one = Season(wins[[i]], margin[[i]], games)
        assert fast[i].tolist() == literal_procedure(one)
        tied += len(set(one.win_pct[0])) < teams - 1
    assert tied > versions / 2


def games_table(*rows: tuple) -> pd.DataFrame:
    columns = ["home", "away", "home_margin", "home_win", "status", "phase"]
    return pd.DataFrame(rows, columns=columns).assign(season=2024)


def test_real_standings_count_a_forfeit_but_not_other_phases_or_unplayed_games():
    table, _ = season_standings(
        games_table(
            ("lynx", "storm", 10, True, "final", "regular"),
            ("storm", "lynx", None, True, "forfeit", "regular"),
            ("lynx", "sun", 4, True, "final", "regular"),
            ("lynx", "storm", 50, True, "final", "cup_final"),
            ("lynx", "storm", 50, True, "final", "playoffs"),
            ("lynx", "storm", None, None, "scheduled", "regular"),
        )
    )
    table = table.set_index("franchise_id")
    assert table.loc["lynx", ["wins", "losses", "point_differential"]].tolist() == [2, 1, 14]
    assert table.loc["storm", ["wins", "losses", "point_differential"]].tolist() == [1, 1, -10]
    assert table.loc["storm", "games_behind"] == 0.5


def test_standings_refuse_mixed_seasons():
    games = games_table(("lynx", "storm", 1, True, "final", "regular"))
    with pytest.raises(ValueError, match="exactly one season"):
        season_standings(pd.concat([games, games.assign(season=2025)]))


@pytest.mark.realdata
def test_2025_seventh_seed_was_decided_on_step_2(tables):
    # Seattle and Golden State split their games. Golden State had the better head-to-head
    # margin, but Seattle was seeded seventh, which only this order of steps explains.
    games = tables["games"].query("season == 2025")
    table, trace = season_standings(games)
    assert table["franchise_id"].tolist()[6:8] == ["storm", "valkyries"]
    assert [step.step for step in trace if step.place == 7] == [HEAD_TO_HEAD, GOOD_TEAMS]
