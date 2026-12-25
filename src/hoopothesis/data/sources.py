"""Every external dataset the project uses.

To add a source, add one `Dataset` here. Downloading, snapshotting and change
detection then work without further code. See docs/EXTENDING.md.
"""

from dataclasses import dataclass

from hoopothesis.config import FIRST_SEASON, LAST_COMPLETED_SEASON, UPCOMING_SEASON

_WEHOOP = "https://raw.githubusercontent.com/sportsdataverse/wehoop-wnba-data/main/wnba"
_ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba"

_PAST_SEASONS = tuple(str(s) for s in range(FIRST_SEASON, LAST_COMPLETED_SEASON + 1))
_UPCOMING_MONTHS = tuple(
    f"{UPCOMING_SEASON}{month:02d}" for month in range(5, 12)
)  # playoffs end by November


@dataclass(frozen=True)
class Dataset:
    """A remote dataset split into files, one per key (a season or a month)."""

    name: str
    url: str  # contains "{key}"
    keys: tuple[str, ...]
    suffix: str
    # Keys that may still change, so they are downloaded again on every refresh.
    live_keys: frozenset[str] = frozenset()
    # Keys that may not exist yet. They are left out until they do.
    optional_keys: frozenset[str] = frozenset()
    # JSON fields that change all the time and aren't used. Alone, they don't make a new snapshot.
    ignored_fields: frozenset[str] = frozenset()

    def url_for(self, key: str) -> str:
        return self.url.format(key=key)


SCHEDULES = Dataset(
    name="schedules",
    url=f"{_WEHOOP}/schedules/parquet/wnba_schedule_{{key}}.parquet",
    keys=_PAST_SEASONS,
    suffix="parquet",
    live_keys=frozenset({str(LAST_COMPLETED_SEASON)}),
)

TEAM_BOXES = Dataset(
    name="team_boxes",
    url=f"{_WEHOOP}/team_box/parquet/team_box_{{key}}.parquet",
    keys=(*_PAST_SEASONS, str(UPCOMING_SEASON)),
    suffix="parquet",
    live_keys=frozenset({str(LAST_COMPLETED_SEASON), str(UPCOMING_SEASON)}),
    optional_keys=frozenset({str(UPCOMING_SEASON)}),  # published once the season starts
)

# wehoop has no schedule for the upcoming season yet. ESPN rejects date ranges for this
# endpoint but accepts whole months.
UPCOMING_SCHEDULE = Dataset(
    name="upcoming_schedule",
    url=f"{_ESPN}/scoreboard?dates={{key}}&limit=500",
    keys=_UPCOMING_MONTHS,
    suffix="json",
    live_keys=frozenset(_UPCOMING_MONTHS),
    optional_keys=frozenset(_UPCOMING_MONTHS[-2:]),
    ignored_fields=frozenset({"tickets"}),
)

DATASETS = (SCHEDULES, TEAM_BOXES, UPCOMING_SCHEDULE)
