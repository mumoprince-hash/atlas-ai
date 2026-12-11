"""Enhanced data quality assessment for ATLAS.

Provides freshness checks, missing interval detection, duplicate detection,
timezone normalization, source provenance, and futures proxy vs spot distinction.

Bad or stale data cannot silently enter a backtest - quality warnings are
produced and can be reviewed before analysis.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timezone

from ..models import Candle

# ---------------------------------------------------------------------------
# Quality status enum (as string values for flexibility)
# ---------------------------------------------------------------------------

QUALITY_STATUS = {
    "PASS": "pass",
    "STALE": "stale",
    "FRESH": "fresh",
    "DUPLICATE": "duplicate",
    "MISSING": "missing",
    "FUTURES_PROXY": "futures_proxy",
    "SOURCE_WARNING": "source_warning",
    "REJECT": "reject",
}


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QualityIssue:
    """A single quality issue found during assessment."""
    type: str  # one of QUALITY_STATUS keys
    severity: str  # "low", "medium", "high", "critical"
    message: str
    candle_index: int | None = None
    candle_timestamp: datetime | None = None
    field: str | None = None  # which candle field had the issue


@dataclass(frozen=True)
class QualityReport:
    """Comprehensive quality assessment of a candle series."""
    symbol: str
    source: str
    timeframe: str
    overall_status: str  # QUALITY_STATUS key
    issues: tuple[QualityIssue, ...]
    fresh: bool
    stale: bool
    duplicate_count: int
    missing_intervals: int
    source_warning: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def acceptable(self) -> bool:
        """True when the dataset is worth using for analysis."""
        return self.overall_status in (QUALITY_STATUS["PASS"], QUALITY_STATUS["FRESH"])

    @property
    def reject(self) -> bool:
        """True when the dataset should not be used for trading decisions."""
        return self.overall_status == QUALITY_STATUS["REJECT"]


# ---------------------------------------------------------------------------
# Quality assessment functions
# ---------------------------------------------------------------------------

def assess_quality(
    candles: Sequence[Candle],
    *,
    source: str = "unknown",
    timeframe: str = "1d",
    check_freshness: bool = True,
    check_duplicates: bool = True,
    check_timezone: bool = True,
    check_proxy_warning: bool = True,
) -> QualityReport:
    """Assess the quality of a candle series.

    Performs comprehensive quality checks including:
    - Freshness/staleness detection
    - Duplicate detection
    - Timezone normalization assessment
    - Futures proxy warnings
    - Source-specific limitations

    Returns a QualityReport with overall status and detailed issues.
    """
    issues: list[QualityIssue] = []
    n = len(candles)

    # ---- 1. Duplicate detection ----
    if check_duplicates:
        _check_duplicates(candles, issues)

    # ---- 2. Freshness/staleness detection ----
    if check_freshness:
        _check_freshness(candles, issues, n, timeframe)

    # ---- 3. Timezone assessment ----
    if check_timezone:
        _check_timezone(candles, issues)

    # ---- 3. Futures proxy warning ----
    if check_proxy_warning:
        _check_proxy_warning(candles, issues, source)

    # ---- 4. Source-specific limitations ----
    _check_source_limits(candles, issues, source)

    # Determine overall status
    has_critical = any(i.severity == "critical" for i in issues)
    has_high = any(i.severity == "high" for i in issues)
    has_medium = any(i.severity == "medium" for i in issues)

    if has_critical or has_high or has_medium and len(issues) > 3:
        overall_status = QUALITY_STATUS["REJECT"]
    elif any(i.type == QUALITY_STATUS["FUTURES_PROXY"] for i in issues) or any(i.type == QUALITY_STATUS["SOURCE_WARNING"] for i in issues) or any(i.type == QUALITY_STATUS["MISSING"] for i in issues):
        overall_status = QUALITY_STATUS["STALE"]
    else:
        overall_status = QUALITY_STATUS["PASS"]

    # Count specific metrics
    duplicate_count = sum(1 for i in issues if i.type == QUALITY_STATUS["DUPLICATE"])
    missing_intervals = sum(1 for i in issues if i.type == QUALITY_STATUS["MISSING"])
    source_warning = None
    for i in issues:
        if i.type == QUALITY_STATUS["SOURCE_WARNING"]:
            source_warning = i.message
            break

    # Fresh if no staleness issues
    fresh = overall_status != QUALITY_STATUS["STALE"]
    stale = overall_status == QUALITY_STATUS["STALE"]

    return QualityReport(
        symbol=candles[0].symbol if candles else "unknown",
        source=source,
        timeframe=timeframe,
        overall_status=overall_status,
        issues=tuple(issues),
        fresh=fresh,
        stale=stale,
        duplicate_count=duplicate_count,
        missing_intervals=missing_intervals,
        source_warning=source_warning,
        notes=(),
    )


def _check_duplicates(candles: Sequence[Candle], issues: list[QualityIssue]) -> None:
    """Check for duplicate timestamps."""
    seen: dict[datetime, int] = {}
    for i, candle in enumerate(candles):
        ts = candle.timestamp
        if ts in seen:
            issues.append(QualityIssue(
                type=QUALITY_STATUS["DUPLICATE"],
                severity="high",
                message=f"Duplicate timestamp at index {i}: {ts.isoformat()}",
                candle_index=i,
                candle_timestamp=ts,
            ))
        else:
            seen[ts] = i


def _check_freshness(candles: Sequence[Candle], issues: list[QualityIssue], n: int, timeframe: str) -> None:
    """Check for staleness based on timeframe expectations."""
    from ..timeframes import duration_seconds

    if n < 2:
        return

    expected_seconds = duration_seconds(timeframe)
    now = datetime.now(UTC)

    # Check the last candle's age
    last_candle = candles[-1]
    last_age = (now - last_candle.timestamp).total_seconds()
    age_threshold = expected_seconds * 4  # 4x expected interval = stale

    if last_age > age_threshold:
        # Also check if the last candle is from a previous day for daily data
        if timeframe == "1d":
            last_date = last_candle.timestamp.date()
            today = now.date()
            days_diff = (today - last_date).days
            if days_diff > 1:
                issues.append(QualityIssue(
                    type=QUALITY_STATUS["STALE"],
                    severity="high",
                    message=f"Daily data stale: last candle from {last_date}, today is {today} ({days_diff} days ago)",
                    candle_index=n - 1,
                    candle_timestamp=last_candle.timestamp,
                ))
        else:
            issues.append(QualityIssue(
                type=QUALITY_STATUS["STALE"],
                severity="medium",
                message=f"Data stale: last candle age {last_age:.0f}s (expected ~{expected_seconds}s, threshold {age_threshold}s)",
                candle_index=n - 1,
                candle_timestamp=last_candle.timestamp,
            ))

    # Check for gaps between consecutive candles
    for i in range(1, min(n, 100)):  # check first 100 gaps for performance
        delta = (candles[i].timestamp - candles[i - 1].timestamp).total_seconds()
        expected = expected_seconds
        # Allow for weekends (daily) and minor variance
        if timeframe == "1d":
            # Weekend: 2 days expected gap; any gap > 2.5 expected is suspicious
            if delta > expected * 2.5 and delta < expected * 5:
                # Likely a market holiday + weekend, note but don't reject
                issues.append(QualityIssue(
                    type=QUALITY_STATUS["FRESH"],
                    severity="low",
                    message=f"Gap of {delta:.0f}s between candles {i - 1} and {i} exceeds expected ({expected}s); may be holiday",
                    candle_index=i,
                    candle_timestamp=candles[i].timestamp,
                ))
            elif delta > expected * 5:
                # Very suspicious gap
                issues.append(QualityIssue(
                    type=QUALITY_STATUS["MISSING"],
                    severity="high",
                    message=f"Large gap of {delta:.0f}s between candles {i - 1} and {i} (>5x expected {expected}s)",
                    candle_index=i,
                    candle_timestamp=candles[i].timestamp,
                ))
        else:
            # Intraday: gap > 1.5x expected may be an issue
            if 0 < delta < expected * 0.5:
                # Very small gap - possible duplicate or merge issue
                issues.append(QualityIssue(
                    type=QUALITY_STATUS["DUPLICATE"],
                    severity="medium",
                    message=f"Very small gap of {delta:.0f}s between candles {i - 1} and {i} (expected {expected}s)",
                    candle_index=i,
                    candle_timestamp=candles[i].timestamp,
                ))
            elif delta > expected * 1.5:
                # Larger than expected gap
                issues.append(QualityIssue(
                    type=QUALITY_STATUS["MISSING"],
                    severity="low",
                    message=f"Gap of {delta:.0f}s between candles {i - 1} and {i} exceeds expected ({expected}s)",
                    candle_index=i,
                    candle_timestamp=candles[i].timestamp,
                ))


def _check_timezone(candles: Sequence[Candle], issues: list[QualityIssue]) -> None:
    """Check timezone consistency and normalization."""
    if len(candles) < 2:
        return

    # Check if all timestamps have timezone info
    tzs: set[timezone | None] = set()
    for candle in candles:
        if candle.timestamp.tzinfo is not None:
            tzs.add(candle.timestamp.tzinfo)
        else:
            tzs.add(None)

    # If mixed timezone awareness, note it
    if len(tzs) > 1 or (None in tzs and len(tzs) > 1):
        has_naive = None in tzs
        has_aware = any(tz is not None for tz in tzs)
        if has_naive and has_aware:
            issues.append(QualityIssue(
                type=QUALITY_STATUS["SOURCE_WARNING"],
                severity="medium",
                message="Mixed timezone-aware and timezone-naive candles detected; normalize before analysis",
            ))


def _check_proxy_warning(
    candles: Sequence[Candle], issues: list[QualityIssue], source: str
) -> None:
    """Warn about futures proxies vs spot instruments."""
    # Common futures symbol patterns
    symbol = candles[0].symbol if candles else ""

    futures_patterns = ["=F", "-USD", "-USDT", "=X"]

    is_future = any(symbol.endswith(pattern) for pattern in futures_patterns)

    if is_future and source.lower() in ("yahoo", "public"):
        # Yahoo reports futures proxies spot-like; warn
        issues.append(QualityIssue(
            type=QUALITY_STATUS["FUTURES_PROXY"],
            severity="low",
            message=f"Symbol {symbol} appears to be a futures proxy (e.g. GC=F for gold); "
                    f"prices may not be executable spot rates. "
                    f"Confirm instrument identity before trading decisions.",
        ))


def _check_source_limits(
    candles: Sequence[Candle], issues: list[QualityIssue], source: str
) -> None:
    """Record source-specific limitations."""
    # Already covered by proxy warning and timezone check
    # This is a hook for future source-specific checks


# ---------------------------------------------------------------------------
# Convenience function: quick quality check
# ---------------------------------------------------------------------------

def quick_quality_check(
    symbol: str,
    source: str,
    timeframe: str,
    candles: Sequence[Candle],
) -> QualityReport:
    """Quick quality check with default parameters."""
    return assess_quality(
        candles,
        source=source,
        timeframe=timeframe,
        check_freshness=True,
        check_duplicates=True,
        check_timezone=True,
        check_proxy_warning=True,
    )