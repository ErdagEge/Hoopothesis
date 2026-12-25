import numpy as np
import pytest

from hoopothesis.league.playoffs import play_bracket, playoff_format
from hoopothesis.league.replay import replay_playoffs

SEASONS = range(2016, 2028)
REAL_SEASONS = range(2016, 2027)
CHAMPIONS = {
    2016: "sparks",
    2017: "lynx",
    2018: "storm",
    2019: "mystics",
    2020: "storm",
    2021: "sky",
    2022: "aces",
    2023: "aces",
    2024: "liberty",
    2025: "aces",
}


def matchups(season: int, upsets: set[tuple[int, int]] = frozenset()) -> list[set]:
    """Seed pairings in each round when the better seed wins, except in the listed upsets."""
    order = np.arange(1, 13)[None, :]  # team number equals seed

    def decide(_, higher, lower):
        return np.array([[(a, b) not in upsets for a, b in zip(higher[0], lower[0], strict=True)]])

    results = play_bracket(order, playoff_format(season), decide)
    return [
        {(int(a), int(b)) for a, b in zip(r.higher_seed[0], r.lower_seed[0], strict=True)}
        for r in results
    ]


@pytest.mark.parametrize("season", SEASONS)
def test_every_format_has_eight_teams_and_one_final(season):
    rules = playoff_format(season)
    assert rules.teams == 8
    assert sorted(seed for r in rules.rounds for seed in r.joins) == list(range(1, 9))
    assert all(len(r.hosts) % 2 == 1 for r in rules.rounds)
    assert matchups(season)[-1] == {(1, 2)}


def test_fixed_bracket_does_not_reseed_after_an_upset():
    # 8 beats 1 and inherits its place, so it meets the winner of 4 v 5, not the 2 seed.
    rounds = matchups(2026, upsets={(1, 8)})
    assert rounds[0] == {(1, 8), (4, 5), (2, 7), (3, 6)}
    assert rounds[1] == {(4, 8), (2, 3)}


def test_older_format_reseeds_every_round():
    rounds = matchups(2019, upsets={(5, 8), (3, 8)})
    assert rounds[0] == {(5, 8), (6, 7)}
    assert rounds[1] == {(3, 8), (4, 6)}
    assert rounds[2] == {(1, 8), (2, 4)}


def test_versions_of_a_season_are_independent():
    rng = np.random.default_rng(0)
    order = np.array([rng.permutation(15) for _ in range(500)])
    coin = rng.random((500, 7)) < 0.5

    def play(rows):
        columns = iter(np.split(coin[rows], [4, 6], axis=1))
        rounds = play_bracket(order[rows], playoff_format(2026), lambda *_: next(columns))
        return rounds[-1].winner[:, 0]

    together = play(np.arange(500))
    assert together[:40].tolist() == [play(np.array([i]))[0] for i in range(40)]
    assert (together[:, None] == order[:, :8]).any(axis=1).all()


def test_conference_era_is_refused():
    with pytest.raises(ValueError, match="qualified by conference"):
        playoff_format(2015)


@pytest.mark.realdata
@pytest.mark.parametrize("season", REAL_SEASONS)
def test_rules_reproduce_every_real_series(tables, season):
    """Matchups, home games, series lengths and champion all follow from the standings."""
    replay = replay_playoffs(tables["games"].query("season == @season"))
    rounds = {r.name: r for r in playoff_format(season).rounds}
    played = tables["games"].query("season == @season and phase == 'playoffs'")

    assert replay[["higher_wins", "lower_wins"]].sum().sum() == len(played)
    for series in replay.itertuples():
        hosts = rounds[series.round].hosts
        assert hosts.startswith(series.hosts)
        assert max(series.higher_wins, series.lower_wins) == len(hosts) // 2 + 1
    if season in CHAMPIONS:
        assert replay["winner"].iloc[-1] == CHAMPIONS[season]


@pytest.mark.realdata
def test_a_series_that_was_never_played_is_an_error(tables):
    games = tables["games"].query("season == 2026")
    first_round = games["phase"].eq("playoffs") & games["home"].isin(["lynx", "liberty"])
    with pytest.raises(ValueError, match="the rules expect lynx v liberty"):
        replay_playoffs(games[~first_round])
