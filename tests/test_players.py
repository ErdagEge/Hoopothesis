"""The model that rates teams through their players, on small leagues that can be checked."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hoopothesis.evaluate.backtest import Backtest, GameLog, prepare, walk_forward
from hoopothesis.models import Efficiency, Players, Ratings, players
from hoopothesis.models.players import ROTATION, shares

from .conftest import NOISE, PLAYERS, league, simulated_tables
from .test_models import share_inside_intervals


@pytest.fixture
def full_minutes(monkeypatch):
    """Expect newcomers to play the 20 minutes everyone plays here, so that lineups never change."""
    monkeypatch.setattr(players, "NEWCOMER_MINUTES", 20.0)


def run(tables: dict, **parameters: float) -> tuple[GameLog, Backtest]:
    log = prepare(**tables)
    return log, walk_forward(Players(**parameters), log)


def two_seasons(moves: dict[int, str]) -> dict:
    """A league whose second season has the same strengths, after some players changed teams."""
    tables = simulated_tables(np.tile(league(), (2, 1)), rounds=60)
    listed = tables["player_games"]
    for player, team in moves.items():
        moving = listed["season"].eq(2011) & listed["player_id"].eq(player)
        games = listed[listed["season"].eq(2011) & listed["franchise_id"].eq(team)]
        games = games.drop_duplicates("game_id").assign(player_id=player)
        listed = pd.concat([listed[~moving], games])
    keys = ["date", "game_id", "franchise_id", "player_id"]
    return {**tables, "player_games": listed.sort_values(keys, ignore_index=True)}


def test_shares_fill_the_team_minutes_with_the_likeliest_players():
    # 14 players who usually play 20 minutes: only 12 count, and they split all 200.
    many = np.full((1, 14), 20.0)
    many[0, 13] = 30
    part = shares(many)[0]
    assert (part > 0).sum() == ROTATION
    assert part.sum() == pytest.approx(1)
    assert part[13] == pytest.approx(30 / 250)
    # Three players can't fill a team, so the rest stays open.
    assert shares(np.array([[30.0, 30.0, 40.0]])).sum() == pytest.approx(0.5)


def test_players_add_up_to_the_team():
    log, result = run(simulated_tables(league(2), rounds=20))
    for ratings in (result.preseason[2011], result.final):
        people = ratings.players
        points = np.bincount(people.team, people.minutes / 40 * people.value)
        assert points == pytest.approx(ratings.strength)
        assert np.bincount(people.team, people.minutes) == pytest.approx(200)
    assert set(log.players[result.final.players.player]) == set(range(12 * PLAYERS))


def test_with_fixed_lineups_it_agrees_with_the_efficiency_model(full_minutes):
    # Ten players with equal minutes carry the same doubt as one team rating this wide.
    tables = simulated_tables(league(), rounds=30)
    team_sd = 5 * 2.0 * np.sqrt(PLAYERS * 0.1**2)
    _, by_player = run(tables, preseason_sd=2.0, noise=NOISE)
    by_team = walk_forward(Efficiency(preseason_sd=team_sd, noise=NOISE), prepare(**tables))
    for column in ("expected_margin", "spread"):
        assert by_player.predictions[column].to_numpy() == pytest.approx(
            by_team.predictions[column].to_numpy()
        )


def test_stated_doubt_is_honest():
    model = Players(preseason_sd=5.0 / np.sqrt(25 * PLAYERS * 0.1**2), noise=NOISE)
    assert share_inside_intervals(model) == pytest.approx(0.95, abs=0.03)


def test_a_player_takes_her_value_to_her_next_team():
    # The five busiest players of the best team move to the worst one.
    order = np.argsort(league()[0])
    worst, best = order[0], order[-1]
    moves = {PLAYERS * int(best) + n: f"team{worst:02}" for n in range(5)}
    _, stayed = run(two_seasons({}))
    _, moved = run(two_seasons(moves))
    change = moved.preseason[2011].strength - stayed.preseason[2011].strength
    assert change[worst] > 1
    assert change[best] < -1
    assert np.argmax(change) == worst
    assert np.argmin(change) == best


def test_newcomers_start_below_average(full_minutes):
    tables = two_seasons({})
    listed = tables["player_games"]
    new = listed["season"].eq(2011) & listed["franchise_id"].eq("team00")
    listed.loc[new, "player_id"] += 10_000
    log, result = run(tables, newcomer_gap=3.0)
    before, people = result.preseason[2011], result.preseason[2011].players
    newcomers = log.players[people.player] >= 10_000
    average = np.average(people.value, weights=people.minutes)
    assert average == pytest.approx(0)
    assert people.value[newcomers].std() == pytest.approx(0)
    others = people.value[~newcomers]
    # Everyone else is average together, so newcomers are 3 points behind them.
    assert people.value[newcomers][0] - others.mean() == pytest.approx(-3, abs=0.3)
    assert before.strength[0] < 0


def test_box_scores_only_decide_who_did_more_on_a_team():
    tables = two_seasons({})
    listed = tables["player_games"]
    listed["production"] = 8.0
    _, even = run(tables)
    star = listed["player_id"].eq(0)
    listed.loc[star, "production"] = 16.0
    log, uneven = run(tables)
    a, b = even.preseason[2011], uneven.preseason[2011]
    # The team is as strong as before, but more of it is down to her.
    assert b.strength == pytest.approx(a.strength, abs=0.05)
    mine = b.players.player == log.players.searchsorted(0)
    assert (b.players.value - a.players.value)[mine] > 5
    mates = (b.players.team == 0) & ~mine
    assert (b.players.value - a.players.value)[mates].max() < 0


def test_a_missing_player_leaves_the_next_lineup():
    tables = simulated_tables(league(), rounds=20)
    listed = tables["player_games"]
    middle = tables["games"]["date"].iloc[60]
    gone = listed["player_id"].eq(3) & listed["date"].ge(middle)
    tables["player_games"] = listed[~gone]
    log, result = run(tables)
    number = log.players.searchsorted(3)
    # The morning of that game nobody knows yet. The next morning they do.
    mornings = sorted(result.ratings)
    first = mornings.index(middle)
    assert number in result.ratings[mornings[first]].players.player
    people = result.ratings[mornings[first + 1]].players
    assert number not in people.player
    # Her place is empty. It isn't taken by a second copy of a teammate.
    assert len(set(people.player)) == len(people.player) == 12 * PLAYERS - 1


def test_expected_minutes_follow_recent_games():
    tables = simulated_tables(league(), rounds=13)
    listed = tables["player_games"]
    last_three = listed["date"].isin(sorted(listed["date"].unique())[-3:])
    listed.loc[last_three & listed["player_id"].eq(0), "minutes"] = 0.0
    log, result = run(tables, memory=2.0)
    people = result.final.players
    mine, mate = (people.minutes[people.player == log.players.searchsorted(p)] for p in (0, 1))
    # Both start from a newcomer's 11 minutes. A game k games ago counts exp(-k / 2).
    weight = np.exp(-np.arange(13) / 2)
    assert mine / mate == pytest.approx((11 + 20 * weight[3:].sum()) / (11 + 20 * weight.sum()))


def test_each_season_is_counted_once():
    """With `carry` at zero, only the season before should decide who did more on a team."""
    tables = simulated_tables(np.tile(league(), (3, 1)), rounds=10)
    listed = tables["player_games"]
    log, before = run(tables, carry=0.0)
    listed.loc[listed["season"].eq(2010) & listed["player_id"].eq(0), "production"] += 20
    _, after = run(tables, carry=0.0)
    me = log.players.searchsorted(0)
    change = [
        (after.preseason[season].players.value - before.preseason[season].players.value)[me]
        for season in (2011, 2012)
    ]
    assert change[0] > 5
    assert change[1] == pytest.approx(0, abs=0.01)


def test_without_a_first_list_a_team_keeps_last_seasons_players():
    # A newcomer replaces player 0 in 2011, and team00's first box score of that year is missing.
    tables = simulated_tables(league(2), rounds=10)
    listed = tables["player_games"]
    listed.loc[listed["season"].eq(2011) & listed["player_id"].eq(0), "player_id"] = 999
    mine = listed["season"].eq(2011) & listed["franchise_id"].eq("team00")
    first = listed.loc[mine, "game_id"].iloc[0]
    tables["player_games"] = listed[~(mine & listed["game_id"].eq(first))]
    log, result = run(tables)

    def players_of(ratings: Ratings) -> set[int]:
        people = ratings.players
        return set(log.players[people.player[people.team == 0]])

    assert players_of(result.preseason[2011]) == set(range(PLAYERS))
    assert players_of(result.final) == set(range(1, PLAYERS)) | {999}
    # Nobody knows whether last season's list still holds, so there is extra doubt until one does.
    assert log.rosters[2011].settled.tolist() == [False] + 11 * [True]


def test_a_team_without_any_list_counts_as_newcomers():
    tables = simulated_tables(league(), rounds=10)
    listed = tables["player_games"]
    tables["player_games"] = listed[listed["franchise_id"].ne("team00")]
    _, result = run(tables)
    assert result.preseason[2010].strength == pytest.approx(0)


def test_games_without_box_scores_still_teach(full_minutes):
    tables = simulated_tables(league(), rounds=30)
    listed = tables["player_games"]
    opening = listed.groupby("franchise_id")["game_id"].transform("first")
    tables["player_games"] = listed[listed["game_id"].eq(opening)]
    _, few = run(tables)
    tables["player_games"] = listed
    _, all_of_them = run(tables)
    assert few.final.strength == pytest.approx(all_of_them.final.strength)
    assert np.abs(few.final.strength).max() > 1


def test_doubt_about_a_roster_ends_when_the_season_starts():
    tables = simulated_tables(league(2), rounds=10)
    listed, games = tables["player_games"], tables["games"]
    unplayed = games["season"].eq(2011)
    games[["home_score", "away_score"]] = games[["home_score", "away_score"]].astype("Int64")
    games.loc[unplayed, ["home_score", "away_score"]] = pd.NA
    games.loc[unplayed, "status"] = "scheduled"
    now = listed[listed["season"].eq(2010)].drop_duplicates("player_id").assign(season=2011)
    # One team has only three players under contract.
    now = now[~(now["franchise_id"].eq("team04") & now["player_id"].ge(43))]
    tables["rosters"] = now[["season", "franchise_id", "player_id", "name"]]
    tables["player_games"] = listed[listed["season"].eq(2010)]
    spread = []
    for doubt in (0.0, 3.0):
        _, result = run(tables, roster_sd=doubt)
        spread.append(result.preseason[2011].covariance.diagonal())
    assert spread[1] - spread[0] == pytest.approx(9.0)
    # Three players at 20 minutes leave the other 140 open.
    people = result.preseason[2011].players
    assert people.minutes[people.team == 4].sum() == pytest.approx(60)

    games.loc[games.index[unplayed][:6], ["home_score", "away_score"]] = 80, 70
    games.loc[games.index[unplayed][:6], "status"] = "final"
    _, started = run(tables, roster_sd=3.0)
    assert started.final.covariance.diagonal().max() < spread[1].min()


def test_a_winter_replay_is_sure_of_a_roster_after_the_first_game():
    log = prepare(**simulated_tables(league(2), rounds=10)).with_last_rosters()
    sure, unsure = (walk_forward(Players(roster_sd=sd), log) for sd in (0.0, 3.0))
    gap = [
        b.covariance.diagonal() - a.covariance.diagonal()
        for a, b in ((sure.preseason[2011], unsure.preseason[2011]), (sure.final, unsure.final))
    ]
    assert gap[0] == pytest.approx(9.0)
    assert gap[1] == pytest.approx(0.0)


@pytest.mark.realdata
def test_winter_rosters_are_last_seasons_final_ones(tables):
    log = prepare(**tables)
    winter = log.with_last_rosters()
    listed = tables["player_games"].query("season == 2024")
    lynx = listed[listed["franchise_id"].eq("lynx")]
    last = set(lynx.loc[lynx["game_id"].eq(lynx["game_id"].iloc[-1]), "player_id"])
    number = log.numbers(np.array(["lynx"]))[0]
    row = winter.rosters[2025].players[number]
    assert set(log.players[row[row >= 0]]) == last
    assert not winter.rosters[2025].settled.any()
    # A new team has no last season, so it keeps its opening-day roster.
    valkyries = log.numbers(np.array(["valkyries"]))[0]
    same = [rosters.rosters[2025].players[valkyries].tolist() for rosters in (log, winter)]
    assert same[0] == same[1]
    known = replace(Players(), roster_sd=0.0)
    assert not np.allclose(
        walk_forward(known, winter).preseason[2025].strength,
        walk_forward(known, log).preseason[2025].strength,
    )
