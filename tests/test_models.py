"""Models are tested on simulated leagues, where the true strengths are known."""

from dataclasses import replace

import numpy as np
import pytest

from hoopothesis.evaluate.backtest import prepare, walk_forward
from hoopothesis.models import MODELS, Model, Ratings, Results, Slate
from hoopothesis.models.ratings import BradleyTerry, Efficiency, Elo, Pythagorean

from .conftest import HOME_ADVANTAGE, NOISE, league, simulated_tables

RATED = [name for name in MODELS if name != "Home court only"]


@pytest.mark.parametrize("name", RATED)
def test_recovers_known_strengths_in_points(name):
    truth = league()
    model = replace(MODELS[name](), preseason_sd=6.0, noise=NOISE)
    final = walk_forward(model, prepare(**simulated_tables(truth, rounds=300))).final
    # Elo keeps reacting to every game, so it never settles as closely as the others.
    closeness = 0.8 if name == "Elo" else 0.9
    assert np.corrcoef(final.strength, truth[0])[0, 1] > closeness
    assert np.polyfit(truth[0], final.strength, 1)[0] == pytest.approx(1, abs=0.25)
    assert final.home_advantage == pytest.approx(HOME_ADVANTAGE, abs=0.8)
    assert final.strength.mean() == pytest.approx(0)


def test_home_advantage_uses_regular_season_games_and_favors_recent_ones():
    model = MODELS["Home court only"]()
    model.reset(2)
    everyone, nobody = np.ones(2, dtype=bool), np.zeros(2, dtype=bool)
    slate = Slate(np.array([0, 0, 0]), np.array([1, 1, 1]), np.array([1.0, 0.0, 1.0]))

    def season(margin: float) -> None:
        # One ordinary game, one at a neutral site and one in the playoffs.
        home_points = np.array([80 + margin, 120, 120])
        regular = np.array([True, True, False])
        model.start_season(everyone, nobody)
        model.update(slate, Results(home_points, np.full(3, 80.0), np.full(3, 80.0), regular))

    season(2)
    assert model.home_advantage == pytest.approx(2)
    season(6)
    assert 4 < model.home_advantage < 6


def share_inside_intervals(model: Model) -> float:
    """How often a model's 95% intervals hold the truth, across many simulated leagues."""
    inside = []
    for seed in range(60):
        truth = league(seed=seed)
        log = prepare(**simulated_tables(truth, rounds=40, seed=seed))
        rated = walk_forward(model, log).final
        # Differences between teams are what predictions use.
        gap = (rated.strength - rated.strength[0])[1:]
        cov = rated.covariance
        sd = np.sqrt(np.diag(cov) + cov[0, 0] - 2 * cov[0])[1:]
        inside.append(np.abs(gap - (truth[0] - truth[0, 0])[1:]) < 1.96 * sd)
    return float(np.mean(inside))


@pytest.mark.parametrize("model", [Efficiency, BradleyTerry])
def test_stated_doubt_about_strengths_is_honest(model):
    share = share_inside_intervals(model(preseason_sd=5.0, noise=NOISE))
    assert share == pytest.approx(0.95, abs=0.03)


@pytest.mark.parametrize("model", [Elo, Pythagorean])
def test_approximate_doubt_is_never_overconfident(model):
    assert share_inside_intervals(model()) > 0.93


@pytest.mark.parametrize("name", MODELS)
def test_probabilities_match_margins(name):
    log = prepare(**simulated_tables(league(2), rounds=30))
    games = walk_forward(MODELS[name](), log).predictions
    assert games["home_win_probability"].between(0, 1, inclusive="neither").all()
    favored = games["expected_margin"] > 0
    assert (favored == (games["home_win_probability"] > 0.5)).all()


def test_swapping_home_and_away_at_a_neutral_site_flips_the_probability():
    rng = np.random.default_rng(0)
    root = rng.normal(size=(4, 4))
    ratings = Ratings(np.array([6.0, 1.0, -2.0, -5.0]), root @ root.T, 2.0, 11.0)
    neutral = np.zeros(3)
    a, b = np.array([0, 1, 2]), np.array([3, 2, 0])
    forward = ratings.win_probability(Slate(a, b, neutral))
    assert forward + ratings.win_probability(Slate(b, a, neutral)) == pytest.approx(1)
    assert (ratings.win_probability(Slate(a, b, neutral + 1)) > forward).all()


def test_elo_doubt_starts_wide_and_settles():
    log = prepare(**simulated_tables(league(), rounds=40))
    result = walk_forward(Elo(), log)
    doubt = [np.sqrt(r.covariance.diagonal()) for r in (result.preseason[2010], result.final)]
    assert doubt[0] == pytest.approx(Elo().preseason_sd)
    assert doubt[1] == pytest.approx(Elo().settled_sd)


@pytest.mark.parametrize("name", RATED)
def test_sensitivity_changes_how_fast_ratings_move(name):
    tables = simulated_tables(league(), rounds=5)
    log = prepare(**tables)
    moved = [
        np.abs(walk_forward(MODELS[name]().with_sensitivity(f), log).final.strength).mean()
        for f in (0.5, 1.0, 2.0)
    ]
    assert moved[0] < moved[1] < moved[2]
    same = walk_forward(MODELS[name](), log).final.strength
    assert np.abs(same).mean() == pytest.approx(moved[1])


def test_a_matchup_adds_up_and_agrees_with_the_slate():
    ratings = Ratings(np.array([6.0, 1.0]), np.diag([4.0, 9.0]), 2.0, 11.0)
    game = ratings.matchup(0, 1)
    assert game.expected_margin == pytest.approx(6 - 1 + 2)
    slate = Slate(np.array([0]), np.array([1]), np.ones(1))
    assert game.home_win_probability == pytest.approx(ratings.win_probability(slate)[0])
    assert ratings.matchup(0, 1, neutral=True).expected_margin == pytest.approx(5)
    # The area under the curve to the right of zero is the chance of a home win.
    margins = np.linspace(-90, 90, 20_001)
    density = game.density(margins)
    home_side = density[margins > 0].sum() * (margins[1] - margins[0])
    assert home_side == pytest.approx(game.home_win_probability, abs=0.001)


def test_doubt_about_the_teams_pulls_probabilities_toward_even():
    strength, slate = np.array([8.0, 0.0]), Slate(np.array([0]), np.array([1]), np.zeros(1))
    sure = Ratings(strength, np.zeros((2, 2)), 0.0, 11.0).win_probability(slate)
    unsure = Ratings(strength, 25 * np.eye(2), 0.0, 11.0).win_probability(slate)
    assert 0.5 < unsure[0] < sure[0]


def test_sampled_strengths_match_the_ratings():
    covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
    ratings = Ratings(np.array([3.0, -3.0]), covariance, 2.0, 11.0)
    draws = ratings.sample(100_000, np.random.default_rng(0))
    assert draws.mean(axis=0) == pytest.approx(ratings.strength, abs=0.05)
    assert np.cov(draws.T) == pytest.approx(covariance, abs=0.15)


def test_efficiency_ignores_pace():
    # The same margin over twice as many possessions is half as impressive.
    tables = simulated_tables(league(), rounds=1)
    games, boxes = tables["games"], tables["team_games"]
    games["home_score"], games["away_score"] = 90, 80
    boxes["possessions"] = [60.0, 120.0] * (len(games) // 2)
    log = prepare(**tables)
    strength = walk_forward(Efficiency(), log).final.strength
    winners = strength[log.days[0].slate.home]
    assert winners[0] == pytest.approx(2 * winners[1])


def test_elo_rewards_upsets_and_big_wins_more():
    def gain(gap: float, margin: int) -> float:
        tables = simulated_tables(np.zeros((1, 2)), rounds=1)
        tables["games"]["home_score"] = 80 + margin
        tables["games"]["away_score"] = 80
        log = prepare(**tables)
        model = Elo()
        model.reset(2)
        model.start_season(log.active[2010], log.debuts[2010])
        home = log.days[0].slate.home[0]
        model._elo[home] += gap
        before = model._elo[home]
        model.update(log.days[0].slate, log.results)
        return model._elo[home] - before

    assert gain(-200, 10) > gain(0, 10) > gain(200, 10) > 0
    assert gain(0, 20) > gain(0, 5) > 0


def test_preseason_ratings_shrink_and_new_teams_start_below_average():
    tables = simulated_tables(league(2, count=6), rounds=30)
    games, teams = tables["games"], tables["teams"]
    # team05 joins in the second season.
    first = games["season"].eq(2010) & games[["home", "away"]].eq("team05").any(axis=1)
    tables["games"] = games[~first]
    teams.loc[teams["franchise_id"].eq("team05"), "is_debut_season"] = [False, True]
    tables["teams"] = teams[~(teams["season"].eq(2010) & teams["franchise_id"].eq("team05"))]

    model = Efficiency(carry=0.5)
    log = prepare(**tables)
    before = walk_forward(model, log.before(2011)).final.strength
    after = walk_forward(model, log).preseason[2011]
    returning, new = slice(0, 5), 5
    gaps = np.diff(after.strength[returning]) / np.diff(before[returning])
    assert gaps == pytest.approx(0.5)
    assert after.strength[new] < after.strength[returning].mean() - 3
    assert after.covariance[new, new] > after.covariance[0, 0]
    assert after.strength.mean() == pytest.approx(0)
