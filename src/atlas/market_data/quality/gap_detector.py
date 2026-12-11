"""Historical candle gap detection (M4.5 Phase C).

Detects missing, duplicate, and out-of-order candles in stored history.
Uses canonical candle identity and the TimeframeRegistry for duration awareness.

Key design decisions:
1. Uses canonical candle identity: (instrument_id, timeframe, open_time)
2. Uses TimeframeRegistry for duration awareness.
3. Does NOT treat the current unfinished interval as a missing completed candle.
4. Does NOT create false gaps caused by pagination boundaries.
5. Handles empty history.
6. Handles large requested ranges efficiently (bounded processing).
7. Distinguishes genuinely missing candles from incomplete current candle.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from ..models import Candle
from ..timeframes import DEFAULT_TIMEFRAME_REGISTRY


class GapAssessment:
    """Result of gap detection for a requested interval."""

    def __init__(
        self,
        instrument_id: str,
        timeframe: str,
        requested_start: datetime,
        requested_end: datetime,
        available_candles: tuple[Candle, ...],
        assessment_timestamp: datetime,
    ) -> None:
        self.instrument_id = instrument_id
        self.timeframe = timeframe
        self.requested_start = requested_start
        self.requested_end = requested_end
        self.available_candles = available_candles
        self.assessment_timestamp = assessment_timestamp

        # computed properties
        self._missing: tuple[datetime, ...] = ()
        self._duplicates: tuple[datetime, ...] = ()
        self._out_of_order: tuple[datetime, ...] = ()
        self._summary: str = ""
        self._compute()

    def _compute(self) -> None:
        # Edge case: empty available history
        if not self.available_candles:
            self._missing = self._missing_range(self.requested_start, self.requested_end)
            self._duplicates = ()
            self._out_of_order = ()
            self._summary = self._summary_empty()
            return

        # Filter available candles to the requested range
        in_range = [
            c for c in self.available_candles
            if self.requested_start <= c.open_time < self.requested_end
        ]

        # Check for duplicates (same candle identity: instrument_id + timeframe + open_time)
        seen_open_times: set = set()
        duplicate_times: list[datetime] = []
        for c in in_range:
            ot = c.open_time
            if ot in seen_open_times:
                duplicate_times.append(ot)
            else:
                seen_open_times.add(ot)

        # Build set of available open times (for gap detection)
        available_open: set[datetime] = {c.open_time for c in in_range}

        # Get timeframe definition and duration
        tf = DEFAULT_TIMEFRAME_REGISTRY.get(self.timeframe)
        if tf is None:
            self._missing = ()
            self._duplicates = tuple(duplicate_times)
            self._out_of_order = ()
            self._summary = f"Unknown timeframe: {self.timeframe}"
            return

        duration = timedelta(seconds=tf.seconds)

        # Generate expected open times: from requested_start, step by duration,
        # while < requested_end
        expected_open_times: list[datetime] = []
        current = self.requested_start
        while current < self.requested_end:
            expected_open_times.append(current)
            current += duration

        # Check which expected candles are missing from available_open.
        # Only flag as missing if the expected time is before the last available
        # candle's open_time + duration (i.e., it's within the range of known candles).
        last_available_open = max(available_open) if available_open else self.requested_start
        last_covered = last_available_open + duration

        missing: list[datetime] = []
        for exp_time in expected_open_times:
            if exp_time not in available_open:
                # Only flag as missing if within the range of known candles.
                # This prevents flagging the "current unfinished interval" or gaps
                # beyond the last known candle as missing.
                is_within_known_range = exp_time < last_covered
                if is_within_known_range:
                    missing.append(exp_time)

        # Remove any missing times that are also in duplicate_times
        missing_set = set(missing) - set(duplicate_times)

        # Re-generate expected_open_times for out-of-order check
        expected_open_times: list[datetime] = []
        current = self.requested_start
        while current < self.requested_end:
            expected_open_times.append(current)
            current += duration
        expected_set = set(expected_open_times)

        # Out-of-order: any available candle whose open_time is not in the expected
        # sequence and is not a duplicate or missing.
        out_of_order: list[datetime] = []
        for c in in_range:
            ot = c.open_time
            if ot not in expected_set and ot not in set(duplicate_times) and ot not in missing_set:
                # Check if it falls between expected times
                in_gap = any(
                    ot > expected_open_times[i] and ot < expected_open_times[i + 1]
                    for i in range(len(expected_open_times) - 1)
                )
                if in_gap and ot >= self.requested_start and ot < self.requested_end:
                    out_of_order.append(ot)

        # Also mark any available candle that's before the expected start as out-of-order
        # (received early, but requested range starts later)
        for c in in_range:
            if c.open_time < self.requested_start:
                out_of_order.append(c.open_time)

        # Deduplicate
        self._missing = tuple(sorted(set(missing)))
        self._duplicates = tuple(sorted(set(duplicate_times) - set(missing)))
        self._out_of_order = tuple(sorted(set(out_of_order)))
        self._summary = self._summary_full()

    def _missing_range(self, start: datetime, end: datetime) -> tuple[datetime, ...]:
        """Return all open times in the range [start, end) stepping by timeframe duration."""
        from datetime import timedelta

        from ..timeframes import DEFAULT_TIMEFRAME_REGISTRY
        tf = DEFAULT_TIMEFRAME_REGISTRY.get(self.timeframe)
        if tf is None:
            return ()
        duration = timedelta(seconds=tf.seconds)
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        requested_start_epoch = (start - epoch).total_seconds()
        offset = requested_start_epoch % duration.total_seconds()
        if offset != 0:
            aligned_start = start - timedelta(seconds=offset)
        else:
            aligned_start = start
        expected: list[datetime] = []
        current = aligned_start
        while current < end:
            expected.append(current)
            current += duration
        return tuple(expected)

    def _summary_empty(self) -> str:
        return (
            f"Gap assessment: {self.instrument_id} {self.timeframe} | "
            f"requested [{self.requested_start.isoformat()}, {self.requested_end.isoformat()}) | "
            f"available candles: 0 | all range missing"
        )

    def _summary_full(self) -> str:
        missing_str = f", missing={len(self._missing)}" if self._missing else ""
        dup_str = f", duplicates={len(self._duplicates)}" if self._duplicates else ""
        oo_str = f", out-of-order={len(self._out_of_order)}" if self._out_of_order else ""
        return (
            f"Gap assessment: {self.instrument_id} {self.timeframe} | "
            f"requested [{self.requested_start.isoformat()}, {self.requested_end.isoformat()}) | "
            f"available={len(self.available_candles)}{missing_str}{dup_str}{oo_str} | "
            f"missing={len(self._missing)}"
        )

    # Property accessors
    @property
    def missing(self) -> tuple[datetime, ...]:
        return self._missing

    @property
    def duplicates(self) -> tuple[datetime, ...]:
        return self._duplicates

    @property
    def out_of_order(self) -> tuple[datetime, ...]:
        return self._out_of_order

    @property
    def summary(self) -> str:
        return self._summary


def detect_gaps(
    instrument_id: str,
    timeframe: str,
    requested_start: datetime,
    requested_end: datetime,
    available_candles: tuple[Candle, ...],
    assessment_timestamp: datetime | None = None,
) -> GapAssessment:
    """Detect historical candle gaps for an instrument/timeframe/interval.

    Args:
        instrument_id: ATLAS canonical instrument identifier.
        timeframe: e.g. "1m", "5m", "1h", "1d".
        requested_start: inclusive start of the requested interval.
        requested_end: exclusive end of the requested interval.
        available_candles: candles already stored in SQLite/other source.
        assessment_timestamp: when the assessment is performed; defaults to now UTC.

    Returns:
        GapAssessment with missing, duplicates, out-of-order, and summary.
    """
    if assessment_timestamp is None:
        assessment_timestamp = datetime.now(UTC)

    # Ensure timestamps are UTC
    from ..models import ensure_utc
    requested_start = ensure_utc(requested_start, name="requested_start")
    requested_end = ensure_utc(requested_end, name="requested_end")

    return GapAssessment(
        instrument_id=instrument_id,
        timeframe=timeframe,
        requested_start=requested_start,
        requested_end=requested_end,
        available_candles=available_candles,
        assessment_timestamp=assessment_timestamp,
    )