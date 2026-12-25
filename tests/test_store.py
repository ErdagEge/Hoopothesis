import pandas as pd
import pytest

from hoopothesis.data import store

pytestmark = pytest.mark.realdata


@pytest.fixture
def published(tables, tmp_path, monkeypatch):
    """A computer with published tables and nothing else, and a function to publish others."""
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path / "missing"))
    monkeypatch.setenv("HOOPOTHESIS_PUBLISHED", str(tmp_path / "published"))

    def publish(changed: dict[str, pd.DataFrame]) -> list[str]:
        (tmp_path / "built" / "clean").mkdir(parents=True, exist_ok=True)
        for name, table in {**tables, **changed}.items():
            table.to_parquet(tmp_path / "built" / "clean" / f"{name}.parquet", index=False)
        return sorted(path.name for path in store.publish(tmp_path / "built"))

    return publish


def test_published_tables_are_the_same_tables(tables, published):
    assert len(published({})) == 2 * len(store.TABLES)
    for name in store.TABLES:
        pd.testing.assert_frame_equal(store.load(name), tables[name])


def test_only_files_with_changes_are_published_again(tables, published):
    published({})
    assert published({}) == []
    games = tables["games"].copy()
    games.loc[games.index[-1], "neutral"] = ~games["neutral"].iloc[-1]
    assert published({"games": games}) == ["games.upcoming.parquet"]
    pd.testing.assert_frame_equal(store.load("games"), games)


def test_tables_built_here_come_first(tables, published, tmp_path, monkeypatch):
    published({"games": tables["games"].head(10)})
    assert len(store.load("games")) == 10
    (tmp_path / "newer" / "clean").mkdir(parents=True)
    tables["games"].to_parquet(tmp_path / "newer" / "clean" / "games.parquet")
    monkeypatch.setenv("HOOPOTHESIS_DATA", str(tmp_path / "newer"))
    assert len(store.load("games")) == len(tables["games"])


def test_a_table_out_of_order_is_not_published(tables, published):
    with pytest.raises(ValueError, match="sorted by season"):
        published({"games": tables["games"].iloc[::-1].reset_index(drop=True)})
