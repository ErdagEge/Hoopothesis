import pandas as pd
import pytest

from hoopothesis.data import clean, validate

from .conftest import raw_games


def test_expected_games_allow_only_for_known_gaps():
    assert validate.expected_regular_games(2003) == 236  # 238 scheduled, 2 absent at source
    assert validate.expected_regular_games(2026) == 330
    assert validate.expected_regular_games(2027) == 375


def test_missing_games_and_missing_teams_are_reported():
    with pytest.raises(validate.DataError) as error:
        validate.check_games(clean.build_games(raw_games({})))
    assert "2024 has 1 regular-season games, expected 240" in str(error.value)
    assert "teams don't match" in str(error.value)


@pytest.mark.realdata
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda g: g.iloc[1:], "expected"),
        (lambda g: pd.concat([g, g.iloc[[0]]]), "duplicate"),
        (lambda g: g.assign(away=g["home"]), "plays itself"),
        (lambda g: g.assign(home_margin=0), "tied"),
        (lambda g: g.assign(home_score=pd.NA), "no score"),
    ],
)
def test_damaged_real_data_is_rejected(tables, change, message):
    with pytest.raises(validate.DataError, match=message):
        validate.check_games(change(tables["games"]))
