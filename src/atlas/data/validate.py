"""Data quality: cleaning, validation and gap detection.

The goal is not to make bad data look good. It is to make the quality of
every observation explicit before any intelligence engine consumes it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta

from ..models import Candle, utc_now
from ..timeframes import duration_seconds


@dataclass(frozen=True)
class Gap:
    start: datetime
    end: datetime
    seconds: float


@dataclass(frozen=True)
class QualityReport:
    symbol: str
    source: str
    timeframe: str
    total: int
    valid: int
    invalid: int
    duplicates: int
    gaps: int
    largest_gap_seconds: float | None
    earliest: datetime | None
    latest: datetime | None
    stale: bool
    repaired: int = 0
    notes: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        """True when at least one clean candle survived."""
        return self.valid > 0

    @property
    def ok(self) -> bool:
        """True when the dataset is clean with no unresolved anomalies."""
        return (
            self.usable
            and self.invalid == 0
            and self.duplicates == 0
            and self.gaps == 0
            and not self.stale
        )


# Provider rounding can nudge a close a few pips outside the reported high/low.
# Repairs beyond this fraction of price are treated as corrupt, not rounding.
_REPAIR_TOLERANCE = 0.005


def is_usable_candle(candle: Candle) -> bool:
    """Stricter than ``Candle.is_valid``: prices must be strictly positive."""
    return (
        candle.is_valid()
        and candle.open > 0
        and candle.high > 0
        and candle.low > 0
        and candle.close > 0
    )


def repair_candle(candle: Candle) -> Candle | None:
    """Return a candle with a consistent OHLC envelope, or None if corrupt.

    Tiny envelope violations (common in FX feeds) are expanded; gross
    violations are rejected so they never reach an intelligence engine.
    """
    prices = (candle.open, candle.high, candle.low, candle.close)
    if candle.volume < 0 or any(price <= 0 for price in prices):
        return None

    high = max(prices)
    low = min(prices)
    if candle.high >= high and candle.low <= low:
        return candle

    violation = max(high - candle.high, candle.low - low)
    if violation > abs(candle.close) * _REPAIR_TOLERANCE:
        return None
    return replace(candle, high=high, low=low)


def clean_candles(candles: list[Candle]) -> tuple[list[Candle], int, int, int]:
    """Sort, de-duplicate (latest wins), repair tiny quirks, drop corrupt rows.

    Returns ``(ordered, duplicates, invalid, repaired)``.
    """
    by_timestamp: dict[datetime, Candle] = {}
    duplicates = 0
    invalid = 0
    repaired = 0
    for candle in candles:
        fixed = repair_candle(candle)
        if fixed is None:
            invalid += 1
            continue
        if fixed != candle:
            repaired += 1
        if fixed.timestamp in by_timestamp:
            duplicates += 1
        by_timestamp[fixed.timestamp] = fixed
    ordered = [by_timestamp[stamp] for stamp in sorted(by_timestamp)]
    return ordered, duplicates, invalid, repaired


def _session_date(timestamp: datetime) -> date:
    """Map a bar timestamp to the trading session date it represents.

    Yahoo stamps some daily FX bars at 23:00 UTC, which belongs to the *next*
    calendar day's session. Shifting a few hours keeps weekday maths aligned
    with the session rather than the timestamp.
    """
    return (timestamp + timedelta(hours=6)).date()


def _missing_weekdays(previous: datetime, current: datetime) -> int:
    start = _session_date(previous)
    end = _session_date(current)
    days = (end - start).days
    if days <= 1:
        return 0
    return sum(
        1 for offset in range(1, days) if (start + timedelta(days=offset)).weekday() < 5
    )


def find_gaps(candles: list[Candle], timeframe: str) -> list[Gap]:
    """Find missing intervals.

    Daily/weekly series may skip weekends and up to one weekday (a normal
    market holiday). Consecutive missing weekdays, or any missing intraday
    bar, are reported as genuine gaps.
    """
    expected = duration_seconds(timeframe)
    threshold = expected * 1.5
    daily = timeframe in ("1d", "1w")
    gaps: list[Gap] = []
    for previous, current in itertools.pairwise(candles):
        delta = (current.timestamp - previous.timestamp).total_seconds()
        if delta <= threshold:
            continue
        if daily and _missing_weekdays(previous.timestamp, current.timestamp) <= 1:
            continue
        gaps.append(Gap(previous.timestamp, current.timestamp, delta))
    return gaps


def assess(
    candles: list[Candle],
    timeframe: str,
    *,
    now: datetime | None = None,
) -> tuple[list[Candle], QualityReport]:
    """Return clean candles and a quality report derived from the raw batch."""
    cleaned, duplicates, invalid, repaired = clean_candles(candles)
    gaps = find_gaps(cleaned, timeframe)

    notes: list[str] = []
    if invalid:
        notes.append(f"{invalid} corrupt row(s) dropped")
    if repaired:
        notes.append(f"{repaired} tiny OHLC envelope violation(s) repaired")
    if duplicates:
        notes.append(f"{duplicates} duplicate timestamp(s) dropped")
    if gaps:
        notes.append(f"{len(gaps)} gap(s) detected")

    latest = cleaned[-1].timestamp if cleaned else None
    earliest = cleaned[0].timestamp if cleaned else None

    stale = False
    if latest is not None:
        expected = duration_seconds(timeframe)
        stale_factor = 4 if timeframe in ("1d", "1w") else 3
        reference = now or utc_now()
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=UTC)
        age = (reference - latest).total_seconds()
        stale = age > expected * stale_factor
        if stale:
            notes.append(f"latest candle is {age / expected:.1f} intervals old")

    largest = max((gap.seconds for gap in gaps), default=None)
    source = cleaned[-1].source if cleaned else "unknown"
    symbol = cleaned[-1].symbol if cleaned else "unknown"

    report = QualityReport(
        symbol=symbol,
        source=source,
        timeframe=timeframe,
        total=len(candles),
        valid=len(cleaned),
        invalid=invalid,
        duplicates=duplicates,
        gaps=len(gaps),
        largest_gap_seconds=largest,
        earliest=earliest,
        latest=latest,
        stale=stale,
        repaired=repaired,
        notes=tuple(notes),
    )
    return cleaned, report
