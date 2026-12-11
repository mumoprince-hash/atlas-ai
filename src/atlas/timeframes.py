"""Canonical timeframe handling shared by every market adapter.

ATLAS speaks one timeframe vocabulary internally. Each provider adapter is
responsible for translating these canonical codes into whatever its own API
expects.
"""

from .errors import AtlasError

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
    "6h": 6 * 60 * 60,
    "1d": 24 * 60 * 60,
    "1w": 7 * 24 * 60 * 60,
}


def duration_seconds(timeframe: str) -> int:
    """Return the length of a canonical timeframe in seconds."""
    try:
        return TIMEFRAME_SECONDS[timeframe]
    except KeyError as exc:
        supported = ", ".join(TIMEFRAME_SECONDS)
        raise AtlasError(
            f"Unknown timeframe {timeframe!r}. Supported: {supported}"
        ) from exc


def is_supported(timeframe: str) -> bool:
    return timeframe in TIMEFRAME_SECONDS


# Rough bars per calendar year. Daily uses 252 trading days and weekly 52;
# intraday uses 24/7 calendar time because crypto trades continuously.
PERIODS_PER_YEAR: dict[str, int] = {
    "1m": 365 * 24 * 60,
    "5m": 365 * 24 * 12,
    "15m": 365 * 24 * 4,
    "30m": 365 * 24 * 2,
    "1h": 365 * 24,
    "4h": 365 * 6,
    "6h": 365 * 4,
    "1d": 252,
    "1w": 52,
}


def periods_per_year(timeframe: str) -> int:
    """Approximate annualisation factor for volatility/Sharpe calculations."""
    try:
        return PERIODS_PER_YEAR[timeframe]
    except KeyError as exc:
        supported = ", ".join(PERIODS_PER_YEAR)
        raise AtlasError(
            f"Unknown timeframe {timeframe!r}. Supported: {supported}"
        ) from exc
