import numpy as np
import pandas as pd
import pytest

from hoopothesis import cli
from hoopothesis.evaluate import metrics, tuning
from hoopothesis.evaluate.backtest import prepare, walk_forward
from hoopothesis.models import BASELINE, MODELS

from .conftest import league, simulated_tables

RATED = [name for name in MODELS if name != BASELINE.name]


def altered(tables: dict, date: pd.Timestamp) -> dict:
    """The same tables with every result from `date` onward replaced."""
    games, boxes = tables["games"].copy(), tables["team_games"].copy()
    late = games["date"].ge(date) & games["status"].eq("final")
    games.loc[late, "home_score"] = 60
    games.loc[late, "away_score"] = 100
    if "home_margin" in games:
        games.loc[late, "home_margin"] = -40
        games.loc[late, "home_win"] = False
    boxes["possessions"] = boxes["possessions"].astype(float)
    boxes.loc[boxes["game_id"].isin(games.loc[late, "game_id"]), "possessions"] = 50.0
    # Other minutes and numbers, and a shorter list. Only the list for a team's first game of a
    # season is allowed to be known early.
    players = tables["player_games"].copy()
    players["production"] = players["production"].astype(float)
    late = players["date"].ge(date)
    players.loc[late, "minutes"] = np.random.default_rng(0).permutation(
        players.loc[late, "minutes"]
    )
    players.loc[late, "production"] = 30.0
    sides = [games.assign(franchise_id=games[side]) for side in ("home", "away")]
    order = pd.concat(sides).sort_values(["date", "game_id"])
    first = order.groupby(["season", "franchise_id"])["game_id"].first()
    team_season = pd.MultiIndex.from_frame(players[["season", "franchise_id"]])
    opening = players["game_id"].to_numpy() == first.reindex(team_season).to_numpy()
    place = players.groupby(["game_id", "franchise_id"]).cumcount()
    players = players[~(late & ~opening & place.isin([0, 3]))]
    return {**tables, "games": games, "team_games": boxes, "player_games": players}


def check_no_leakage(name: str, tables: dict, date: pd.Timestamp) -> None:
    columns = ["expected_margin", "spread", "home_win_probability"]
    actual, changed = (
        walk_forward(MODELS[name](), prepare(**t)).predictions
        for t in (tables, altered(tables, date))
    )
    # Predictions for games on the date itself must not know that day's results either.
    known = actual["date"] <= date
    assert known.any() and (~known).any()
    pd.testing.assert_frame_equal(actual.loc[known, columns], changed.loc[known, columns])
    # The changed results must reach later predictions, or this test would prove nothing.
    assert (actual.loc[~known, "expected_margin"] != changed.loc[~known, "expected_margin"]).any()


@pytest.mark.parametrize("name", MODELS)
def test_changing_the_future_never_changes_the_past(name):
    tables = simulated_tables(league(2), rounds=30)
    check_no_leakage(name, tables, pd.Timestamp(2011, 5, 15))


@pytest.mark.parametrize("name", MODELS)
def test_a_missing_first_box_score_is_not_replaced_by_a_later_one(name):
    tables = simulated_tables(league(2), rounds=30)
    listed = tables["player_games"]
    date = pd.Timestamp(2011, 5, 15)
    unknown = listed["season"].eq(2011) & listed["date"].lt(date)
    check_no_leakage(name, {**tables, "player_games": listed[~unknown]}, date)


@pytest.mark.realdata
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("date", ["2003-06-01", "2008-07-06", "2024-05-14", "2026-09-10"])
def test_no_leakage_in_real_seasons(tables, name, date):
    check_no_leakage(name, tables, pd.Timestamp(date))


@pytest.mark.parametrize("name", MODELS)
def test_the_order_of_a_player_list_gives_nothing_away(name):
    tables = simulated_tables(league(2), rounds=10)
    shuffled = tables["player_games"].sample(frac=1, random_state=0)
    ordered, mixed = (
        walk_forward(MODELS[name](), prepare(**{**tables, "player_games": p})).predictions
        for p in (tables["player_games"], shuffled)
    )
    pd.testing.assert_frame_equal(ordered, mixed)


@pytest.mark.realdata
def test_real_player_lists_are_not_sorted_by_what_happened(tables):
    keys = ["date", "game_id", "franchise_id", "player_id"]
    listed = tables["player_games"][keys]
    pd.testing.assert_frame_equal(listed, listed.sort_values(keys, ignore_index=True))


def test_scheduled_games_are_predicted_but_teach_nothing():
    tables = simulated_tables(league(), rounds=20)
    games = tables["games"]
    future = games["date"] > games["date"].iloc[60]
    games[["home_score", "away_score"]] = games[["home_score", "away_score"]].astype("Int64")
    games.loc[future, ["home_score", "away_score"]] = pd.NA
    games.loc[future, "status"] = "scheduled"
    result = walk_forward(MODELS["Efficiency"](), prepare(**tables))
    ahead = result.predictions[future]
    assert ahead["home_win_probability"].notna().all()
    assert ahead["home_win"].isna().all()
    assert metrics.played(result.predictions, 2010, 2010)["home_win"].notna().all()
    mornings = [r.strength for day, r in result.ratings.items() if day > games["date"].iloc[60]]
    assert all((m == mornings[0]).all() for m in mornings)


def test_a_day_can_be_half_finished():
    tables = simulated_tables(league(), rounds=20)
    games = tables["games"]
    today = games["date"].iloc[60]
    is_today = games["date"].eq(today)
    waiting = games[is_today].index[3:]
    later = games["date"] > today
    games[["home_score", "away_score"]] = games[["home_score", "away_score"]].astype("Int64")

    def run(unplayed):
        copy = games.copy()
        copy.loc[unplayed, ["home_score", "away_score"]] = pd.NA
        copy.loc[unplayed, "status"] = "scheduled"
        return walk_forward(MODELS["Elo"](), prepare(**{**tables, "games": copy}))

    half, none = run(later | games.index.isin(waiting)), run(later | is_today)
    # The day's own predictions are the same, but only teams that finished have new ratings.
    same = ["expected_margin", "home_win_probability"]
    pd.testing.assert_frame_equal(
        half.predictions.loc[is_today, same], none.predictions.loc[is_today, same]
    )
    names = np.unique(games[["home", "away"]].to_numpy(dtype=str))
    idle = np.isin(names, games.loc[waiting, ["home", "away"]].to_numpy(dtype=str))
    changed = ~np.isclose(np.diff(half.final.strength), np.diff(none.final.strength))
    assert changed.any()
    gaps = [r.final.strength[idle] - r.final.strength[idle][0] for r in (half, none)]
    assert gaps[0] == pytest.approx(gaps[1])


def test_tuning_never_sees_later_seasons():
    log = prepare(**simulated_tables(league(3), rounds=5))
    assert {day.season for day in log.before(2012).days} == {2010, 2011}
    assert set(log.before(2012).games["season"]) == {2010, 2011}
    assert len(log.before(2012).results.margin) == len(log.before(2012).games)


def test_tuning_recovers_the_noise():
    log = prepare(**simulated_tables(np.zeros((3, 12)), rounds=60))
    fitted = tuning.tune(BASELINE(), log, last=2011)
    assert fitted.noise == pytest.approx(11.0, abs=0.7)


def test_scores_by_hand():
    chance, won = np.array([0.8, 0.8]), np.array([1, 0])
    assert metrics.brier(chance, won) == pytest.approx([0.04, 0.64])
    assert metrics.log_loss(chance, won) == pytest.approx([-np.log(0.8), -np.log(0.2)])


def test_calibration_by_hand():
    table = metrics.calibration(np.array([0.72, 0.78, 0.71, 0.79, 0.1]), np.array([1, 1, 1, 0, 0]))
    assert table["games"].tolist() == [1, 4]
    assert table["actual"].tolist() == [0, 0.75]
    assert table["predicted"].tolist() == pytest.approx([0.1, 0.75])
    # Published Wilson interval for 3 out of 4.
    assert table.loc[1, ["low", "high"]].tolist() == pytest.approx([0.301, 0.954], abs=0.001)


def test_scoreboard_ranks_models_and_measures_gain_over_the_reference():
    won = np.tile([1.0, 0.0], 50)
    table = pd.DataFrame(
        {
            "season": 2024,
            "date": np.repeat(np.arange(25), 4),
            "home_win": won,
            "margin": np.where(won == 1, 8, -8),
            "expected_margin": 0.0,
            "spread": 11.0,
        }
    )
    even = table.assign(home_win_probability=0.5)
    sharp = table.assign(home_win_probability=np.where(won == 1, 0.8, 0.2))
    board = metrics.scoreboard({"even": even, "sharp": sharp}, "even", 2024, 2024)
    assert board["model"].tolist() == ["sharp", "even"]
    assert board["brier"].tolist() == pytest.approx([0.04, 0.25])
    assert board.loc[0, ["gain", "gain_low", "gain_high"]].tolist() == pytest.approx([0.84] * 3)


@pytest.mark.realdata
def test_evaluate_command_prints_every_model(tables, capsys):
    cli.main(["evaluate", "--seasons", "2023", "2023"])
    printed = capsys.readouterr().out
    assert all(name in printed for name in MODELS)


def test_comparison_intervals_cover_the_truth_and_respect_shared_days():
    # Games on a day share a shock, so treating them as independent would be overconfident.
    rng = np.random.default_rng(0)
    dates = pd.Series(np.repeat(np.arange(120), 4))
    covered = []
    for seed in range(300):
        loss = 0.1 + np.repeat(rng.normal(0, 1, 120), 4) + rng.normal(0, 1, 480)
        result = metrics.compare(loss, np.zeros(480), dates, draws=500, seed=seed)
        covered.append(result["low"] <= 0.1 <= result["high"])
    assert np.mean(covered) == pytest.approx(0.95, abs=0.04)


@pytest.mark.realdata
@pytest.mark.parametrize("name", RATED)
def test_every_model_beats_the_baseline(tables, name):
    log = prepare(**tables).before(tuning.CHOOSE_LAST + 1)
    model, baseline = (
        metrics.played(
            walk_forward(MODELS[n](), log).predictions, tuning.TUNE_FIRST, tuning.CHOOSE_LAST
        )
        for n in (name, BASELINE.name)
    )
    won = baseline["home_win"].to_numpy()
    result = metrics.compare(
        metrics.log_loss(model["home_win_probability"].to_numpy(), won),
        metrics.log_loss(baseline["home_win_probability"].to_numpy(), won),
        baseline["date"],
    )
    assert result["high"] < 0
