import json
from dataclasses import replace
from datetime import date

import httpx
import pytest

from hoopothesis.data import download
from hoopothesis.data.sources import Dataset

THINGS = Dataset(
    "things", "https://example.test/{key}", ("old", "live"), "json", live_keys=frozenset({"live"})
)


class Source:
    """A fake website that records what was requested."""

    def __init__(self):
        self.content = {"old": b"[1]", "live": b"[2]"}
        self.requests = []

    def client(self) -> httpx.Client:
        def answer(request):
            key = request.url.path.strip("/")
            self.requests.append(key)
            return httpx.Response(200, content=self.content[key])

        return httpx.Client(transport=httpx.MockTransport(answer))


def run(tmp_path, source, day, **options):
    return download.refresh(
        tmp_path, datasets=[THINGS], client=source.client(), today=date(2026, 1, day), **options
    )


def test_only_live_files_are_downloaded_again(tmp_path):
    source = Source()
    assert run(tmp_path, source, 1) == {"things": 2}
    source.requests.clear()
    run(tmp_path, source, 2)
    assert source.requests == ["live"]
    run(tmp_path, source, 3, everything=True)
    assert sorted(source.requests) == ["live", "live", "old"]


def test_a_snapshot_is_added_only_when_content_changes(tmp_path):
    source = Source()
    run(tmp_path, source, 1)
    assert run(tmp_path, source, 2) == {"things": 0}
    source.content["live"] = b"[3]"
    assert run(tmp_path, source, 3) == {"things": 1}

    newest = download.latest(tmp_path, THINGS, "live")
    earlier = download.latest(tmp_path, THINGS, "live", as_of=date(2026, 1, 2))
    assert json.loads(newest.read_text()) == [3]
    assert json.loads(earlier.read_text()) == [2]


def test_an_error_page_never_becomes_a_snapshot(tmp_path):
    source = Source()
    source.content["live"] = b"<!DOCTYPE html>"
    with pytest.raises(ValueError, match="did not return valid json"):
        run(tmp_path, source, 1)
    assert not download.snapshots(tmp_path, THINGS, "live")


def test_missing_snapshot_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="hoopothesis refresh"):
        download.latest(tmp_path, THINGS, "old")


def test_a_file_that_may_not_exist_yet_is_skipped_until_it_does(tmp_path):
    source, status = Source(), {"live": 404, "old": 200}

    def answer(request):
        key = request.url.path.strip("/")
        return httpx.Response(status[key], content=source.content[key])

    def refresh(dataset):
        client = httpx.Client(transport=httpx.MockTransport(answer))
        return download.refresh(tmp_path, datasets=[dataset], client=client)

    waiting = replace(THINGS, optional_keys=frozenset({"live"}))
    assert refresh(waiting) == {"things": 1}
    assert [path.parent.name for path in download.latest_files(tmp_path, waiting)] == ["old"]
    with pytest.raises(httpx.HTTPStatusError):
        refresh(THINGS)
    with pytest.raises(FileNotFoundError):
        download.latest_files(tmp_path, THINGS)
    status["live"] = 200
    assert refresh(waiting) == {"things": 1}
    assert len(download.latest_files(tmp_path, waiting)) == 2


def test_changes_in_ignored_fields_alone_are_not_saved(tmp_path):
    def refresh(day, content):
        source = Source()
        source.content["live"] = json.dumps(content).encode()
        return download.refresh(
            tmp_path,
            datasets=[replace(THINGS, ignored_fields=frozenset({"tickets"}))],
            client=source.client(),
            today=date(2026, 1, day),
        )

    game = {"events": [{"score": 1, "tickets": 700}]}
    assert refresh(1, game) == {"things": 2}
    assert refresh(2, {"events": [{"score": 1, "tickets": 699}]}) == {"things": 0}
    assert refresh(3, {"events": [{"score": 2, "tickets": 699}]}) == {"things": 1}
