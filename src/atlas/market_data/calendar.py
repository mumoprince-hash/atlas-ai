"""Market calendar and session abstraction (M4.7).

Defines market sessions with explicit calendar/time-zone rules so ATLAS never
infers an open market solely from the local computer clock. Session state is
derived from UTC time + calendar evidence (DST-aware time zones, holidays).

Forex is OTC and trades around the clock during the trading week, but regional
sessions (Sydney, Tokyo, London, New York) have distinct liquidity/volatility
characteristics and the London–New York overlap is the most liquid window.

No provider-specific schemas leak here. Holiday coverage is intentionally
limited (major closures); a full economic-calendar feed is a paid data source
and is not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from enum import Enum
from zoneinfo import ZoneInfo

try:
    from zoneinfo import ZoneInfo as _ZI  # noqa: F401
except Exception as exc:  # pragma: no cover - Python < 3.9 fallback not expected
    raise RuntimeError("zoneinfo is required for market calendar time-zone handling") from exc


class MarketSession(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    PRE_MARKET = "PRE_MARKET"
    POST_MARKET = "POST_MARKET"
    HALTED = "HALTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class SessionWindow:
    """A recurring regional session window.

    ``local_open``/``local_close`` are local times; the window is converted to
    UTC using ``timezone`` so DST transitions are handled automatically.
    ``days`` is a set of ISO weekdays (1=Monday … 7=Sunday) the session runs.
    """

    name: str
    timezone: str
    local_open: time
    local_close: time
    days: frozenset[int] = frozenset({1, 2, 3, 4, 5})  # Mon–Fri by default


@dataclass(frozen=True)
class SessionState:
    window: SessionWindow
    state: MarketSession
    open_utc: datetime | None
    close_utc: datetime | None


# --------------------------------------------------------------------------- #
# Holiday closures (major forex/bank holidays). Limited on purpose: a complete
# economic-calendar feed is a paid source and must not be assumed.
# --------------------------------------------------------------------------- #
HOLIDAYS: frozenset[date] = frozenset(
    {
        # New Year's Day
        date(2026, 1, 1),
        date(2027, 1, 1),
        # Good Friday
        date(2026, 4, 3),
        date(2027, 3, 26),
        # Christmas
        date(2026, 12, 25),
        date(2027, 12, 25),
    }
)


def is_holiday(when_utc: datetime) -> bool:
    return when_utc.astimezone(UTC).date() in HOLIDAYS


def _local_window_bounds(window: SessionWindow, on: date) -> tuple[datetime, datetime] | None:
    """Return (open_utc, close_utc) for ``window`` on local date ``on``."""
    if on.isoweekday() not in window.days:
        return None
    try:
        tz = ZoneInfo(window.timezone)
    except Exception:
        return None
    open_local = datetime.combine(on, window.local_open, tzinfo=tz)
    close_local = datetime.combine(on, window.local_close, tzinfo=tz)
    if close_local <= open_local:
        # Overnight window (e.g. Sydney 22:00–07:00 next local day)
        close_local = close_local + timedelta(days=1)
    return open_local.astimezone(UTC), close_local.astimezone(UTC)


class MarketCalendar:
    """Calendar of recurring market sessions with DST-aware UTC conversion."""

    def __init__(self) -> None:
        self._windows: list[SessionWindow] = []

    def add_session(self, window: SessionWindow) -> None:
        self._windows.append(window)

    def session_state(self, window: SessionWindow, when_utc: datetime) -> SessionState:
        """State of a single session at ``when_utc`` (UTC)."""
        when_utc = when_utc.astimezone(UTC)
        if is_holiday(when_utc):
            return SessionState(window, MarketSession.CLOSED, None, None)

        # Check today's and yesterday's window (overnight windows span midnight).
        bounds: list[tuple[datetime, datetime]] = []
        for offset in (0, -1):
            day = (when_utc + timedelta(days=offset)).date()
            b = _local_window_bounds(window, day)
            if b is not None:
                bounds.append(b)

        open_utc = None
        close_utc = None
        for b_open, b_close in bounds:
            if open_utc is None or b_open < open_utc:
                open_utc = b_open
            if close_utc is None or b_close > close_utc:
                close_utc = b_close

        if open_utc is None or close_utc is None:
            return SessionState(window, MarketSession.CLOSED, None, None)

        if when_utc < open_utc:
            return SessionState(window, MarketSession.PRE_MARKET, open_utc, close_utc)
        if when_utc > close_utc:
            return SessionState(window, MarketSession.POST_MARKET, open_utc, close_utc)
        return SessionState(window, MarketSession.OPEN, open_utc, close_utc)

    def all_sessions_state(self, when_utc: datetime | None = None) -> list[SessionState]:
        when_utc = (when_utc or datetime.now(UTC)).astimezone(UTC)
        return [self.session_state(w, when_utc) for w in self._windows]

    def is_market_open(self, when_utc: datetime | None = None) -> bool:
        when_utc = (when_utc or datetime.now(UTC)).astimezone(UTC)
        if is_holiday(when_utc):
            return False
        return any(
            s.state == MarketSession.OPEN for s in self.all_sessions_state(when_utc)
        )

    def next_open(self, when_utc: datetime | None = None) -> datetime | None:
        """Next UTC time any known session opens (searches the next 14 days)."""
        when_utc = (when_utc or datetime.now(UTC)).astimezone(UTC)
        best: datetime | None = None
        for offset in range(0, 14):
            day = (when_utc + timedelta(days=offset)).date()
            for window in self._windows:
                b = _local_window_bounds(window, day)
                if b is None:
                    continue
                b_open, _ = b
                if b_open > when_utc and (best is None or b_open < best):
                    best = b_open
        return best

    def next_close(self, when_utc: datetime | None = None) -> datetime | None:
        """Next UTC time any known session closes (searches the next 14 days)."""
        when_utc = (when_utc or datetime.now(UTC)).astimezone(UTC)
        best: datetime | None = None
        for offset in range(0, 14):
            day = (when_utc + timedelta(days=offset)).date()
            for window in self._windows:
                b = _local_window_bounds(window, day)
                if b is None:
                    continue
                _, b_close = b
                if b_close > when_utc and (best is None or b_close < best):
                    best = b_close
        return best


# --------------------------------------------------------------------------- #
# Default Forex calendar (regional sessions). Times are local market hours;
# UTC conversion is DST-aware via zoneinfo.
# --------------------------------------------------------------------------- #
def forex_calendar() -> MarketCalendar:
    cal = MarketCalendar()
    cal.add_session(SessionWindow("Sydney", "Australia/Sydney", time(9, 0), time(16, 0)))
    cal.add_session(SessionWindow("Tokyo", "Asia/Tokyo", time(9, 0), time(18, 0)))
    cal.add_session(SessionWindow("London", "Europe/London", time(8, 0), time(17, 0)))
    cal.add_session(SessionWindow("New York", "America/New_York", time(8, 0), time(17, 0)))
    return cal


# Convenience: a default calendar instance for the API.
DEFAULT_CALENDAR = forex_calendar()
