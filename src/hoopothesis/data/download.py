"""Download datasets into dated local snapshots.

A new snapshot is written only when the content changed, so `data/raw/` is a history
of what each source said and when, and old results can be reproduced.
"""

import io
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

from hoopothesis.data.sources import DATASETS, Dataset

_WORKERS = 8


def snapshots(raw_dir: Path, dataset: Dataset, key: str) -> list[Path]:
    """All saved snapshots for one file, oldest first."""
    return sorted((raw_dir / dataset.name / key).glob(f"*.{dataset.suffix}"))


def latest(raw_dir: Path, dataset: Dataset, key: str, as_of: date | None = None) -> Path:
    """Newest snapshot, or the newest one taken on or before `as_of`."""
    found = snapshots(raw_dir, dataset, key)
    if as_of is not None:
        found = [path for path in found if path.stem <= as_of.isoformat()]
    if not found:
        raise FileNotFoundError(
            f"No {dataset.name} snapshot for {key}. Run `uv run hoopothesis refresh`."
        )
    return found[-1]


def latest_files(raw_dir: Path, dataset: Dataset, as_of: date | None = None) -> list[Path]:
    """Newest snapshot of every file, leaving out optional ones that don't exist yet."""
    files = []
    for key in dataset.keys:
        try:
            files.append(latest(raw_dir, dataset, key, as_of))
        except FileNotFoundError:
            if key not in dataset.optional_keys:
                raise
    return files


def _check_readable(dataset: Dataset, content: bytes, url: str) -> None:
    """Reject error pages and truncated files before they become a snapshot."""
    try:
        if dataset.suffix == "parquet":
            pq.read_metadata(io.BytesIO(content))
        elif dataset.suffix == "json":
            json.loads(content)
    except Exception as error:
        raise ValueError(f"{url} did not return valid {dataset.suffix}") from error


def _without(value: Any, fields: frozenset[str]) -> Any:
    """Parsed JSON without some fields, at any depth."""
    if isinstance(value, dict):
        return {key: _without(v, fields) for key, v in value.items() if key not in fields}
    if isinstance(value, list):
        return [_without(v, fields) for v in value]
    return value


def _same_content(dataset: Dataset, old: bytes, new: bytes) -> bool:
    if old == new or not dataset.ignored_fields:
        return old == new
    before, after = (_without(json.loads(text), dataset.ignored_fields) for text in (old, new))
    return before == after


def _fetch(client: httpx.Client, raw_dir: Path, dataset: Dataset, key: str, today: date) -> bool:
    url = dataset.url_for(key)
    response = client.get(url)
    if response.status_code == httpx.codes.NOT_FOUND and key in dataset.optional_keys:
        return False
    response.raise_for_status()
    _check_readable(dataset, response.content, url)

    saved = snapshots(raw_dir, dataset, key)
    if saved and _same_content(dataset, saved[-1].read_bytes(), response.content):
        return False
    target = raw_dir / dataset.name / key / f"{today.isoformat()}.{dataset.suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted download never leaves a partial snapshot.
    partial = target.with_suffix(".partial")
    partial.write_bytes(response.content)
    partial.replace(target)
    return True


def refresh(
    raw_dir: Path,
    *,
    everything: bool = False,
    datasets: Iterable[Dataset] = DATASETS,
    today: date | None = None,
    client: httpx.Client | None = None,
) -> dict[str, int]:
    """Download missing and still-changing files. Returns new snapshots per dataset."""
    today = today or date.today()
    jobs = [
        (dataset, key)
        for dataset in datasets
        for key in dataset.keys
        if everything or key in dataset.live_keys or not snapshots(raw_dir, dataset, key)
    ]
    new = {dataset.name: 0 for dataset in datasets}
    owned = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        with ThreadPoolExecutor(_WORKERS) as pool:
            changed = pool.map(lambda job: _fetch(client, raw_dir, *job, today), jobs)
            for (dataset, _), was_new in zip(jobs, changed, strict=True):
                new[dataset.name] += was_new
    finally:
        if owned:
            client.close()
    return new
