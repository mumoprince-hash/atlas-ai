"""Economic calendar / news events for Forex sessions (M4.7+).

Tracks scheduled economic events (e.g. NFP, CPI, rate decisions) that can move
Forex pairs. Events are stored per currency and session.

NOTE: A reliable, free economic-calendar feed is not assumed. Real event data
requires a paid market-data/news feed. This store provides the data model and
CRUD API so operators can populate events from whatever licensed source they
use; until a source is wired, the calendar reports "no data" honestly rather
than fabricating events.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class EconomicEvent:
    event_id: str
    currency: str  # e.g. "USD", "EUR", "JPY"
    name: str  # e.g. "Non-Farm Payrolls", "CPI m/m", "Interest Rate Decision"
    event_time: datetime  # UTC
    importance: str  # "low" | "medium" | "high"
    forecast: str | None = None
    previous: str | None = None
    actual: str | None = None
    source: str | None = None  # data provider that supplied the event
    created_at: str = ""  # ISO8601 UTC when first inserted

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "currency": self.currency,
            "name": self.name,
            "event_time": self.event_time.isoformat() if isinstance(self.event_time, datetime) else self.event_time,
            "importance": self.importance,
            "forecast": self.forecast,
            "previous": self.previous,
            "actual": self.actual,
            "source": self.source,
            "created_at": self.created_at,
        }


class EconomicCalendarStoreError(RuntimeError):
    """Base economic calendar store error."""


class EconomicCalendarStore:
    """Durable economic-event store (SQLite)."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path = "data/market_data/economic_calendar.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS economic_events (
                    event_id    TEXT PRIMARY KEY,
                    currency    TEXT NOT NULL,
                    name        TEXT NOT NULL,
                    event_time  TEXT NOT NULL,
                    importance  TEXT NOT NULL DEFAULT 'medium',
                    forecast    TEXT,
                    previous    TEXT,
                    actual      TEXT,
                    source      TEXT,
                    created_at  TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_economic_events_currency_time "
                "ON economic_events(currency, event_time)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_economic_events_time "
                "ON economic_events(event_time)"
            )

    def _dt_now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _parse_time(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        return datetime.fromisoformat(str(value))

    def upsert_event(
        self,
        currency: str,
        name: str,
        event_time: Any,
        importance: str = "medium",
        forecast: str | None = None,
        previous: str | None = None,
        actual: str | None = None,
        source: str | None = None,
        event_id: str | None = None,
    ) -> EconomicEvent:
        """Insert or update an economic event."""
        import uuid

        now = self._dt_now()
        et = self._parse_time(event_time)
        if event_id is None:
            event_id = f"evt_{uuid.uuid4().hex[:12]}"
        existing = self.get_event(event_id)
        if existing is None:
            created_at = now
        else:
            created_at = existing.created_at
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO economic_events
                (event_id, currency, name, event_time, importance, forecast, previous, actual, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    currency=excluded.currency,
                    name=excluded.name,
                    event_time=excluded.event_time,
                    importance=excluded.importance,
                    forecast=excluded.forecast,
                    previous=excluded.previous,
                    actual=excluded.actual,
                    source=excluded.source
                """,
                (
                    event_id,
                    currency.upper(),
                    name,
                    et.isoformat(),
                    importance,
                    forecast,
                    previous,
                    actual,
                    source,
                    created_at,
                ),
            )
        return self.get_event(event_id)

    def get_event(self, event_id: str) -> EconomicEvent | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM economic_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return self._row_to_event(row) if row else None

    def list_events(
        self,
        currency: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        importance: str | None = None,
        limit: int = 100,
    ) -> list[EconomicEvent]:
        """List events, optionally filtered by currency/time/importance."""
        query = "SELECT * FROM economic_events WHERE 1=1"
        params: list[Any] = []
        if currency:
            query += " AND currency = ?"
            params.append(currency.upper())
        if start is not None:
            query += " AND event_time >= ?"
            params.append(start.isoformat() if isinstance(start, datetime) else start)
        if end is not None:
            query += " AND event_time <= ?"
            params.append(end.isoformat() if isinstance(end, datetime) else end)
        if importance:
            query += " AND importance = ?"
            params.append(importance)
        query += " ORDER BY event_time ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_event(r) for r in rows]

    def delete_event(self, event_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM economic_events WHERE event_id = ?", (event_id,))
            return cur.rowcount > 0

    def _row_to_event(self, row: sqlite3.Row) -> EconomicEvent:
        return EconomicEvent(
            event_id=row["event_id"],
            currency=row["currency"],
            name=row["name"],
            event_time=self._parse_time(row["event_time"]),
            importance=row["importance"],
            forecast=row["forecast"],
            previous=row["previous"],
            actual=row["actual"],
            source=row["source"],
            created_at=row["created_at"] or "",
        )
