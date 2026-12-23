import pandas as pd
from charts import label_positions


def test_label_moves_away_from_a_point_just_above_it():
    x, y = pd.Series([0.0, 0.5]), pd.Series([0.0, 1.0])
    lower, upper = label_positions(x, y, width=3, height=1)
    assert lower == "bottom center"
    assert upper == "top center"


def test_neighbouring_labels_do_not_share_a_side():
    x, y = pd.Series([0.0, 1.5]), pd.Series([0.0, 0.0])
    first, second = label_positions(x, y, width=3, height=1)
    assert {first, second} == {"top center", "bottom center"}


def test_isolated_labels_all_go_on_top():
    x, y = pd.Series([0.0, 50.0]), pd.Series([0.0, 50.0])
    assert label_positions(x, y, width=3, height=1) == ["top center"] * 2
