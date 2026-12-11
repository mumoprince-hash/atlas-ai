"""Market-data storage architecture (M4.1 foundation).

Separate from paper-account accounting and execution ledgers.
No second source of truth: one canonical market-data store per deployment.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from .models import Candle, QuoteTick


@dataclass(frozen=True)
class CandleQuery:
    instrument_id: str
    timeframe: str
    start: datetime | None = None
    end: datetime | None = None
    limit: int | None = None
    ascending: bool = True


@dataclass(frozen=True)
class UpsertResult:
    inserted: int
    updated: int
    skipped: int
    total: int


@runtime_checkable
class CandleStore(Protocol):
    """Canonical OHLCV store. Duplicate identity = instrument_id+timeframe+open_time."""

    def upsert_candles(self, candles: Iterable[Candle]) -> UpsertResult:
        """Idempotent upsert by candle identity. Newer validated record may replace same identity."""
        ...

    def get_candles(self, query: CandleQuery) -> list[Candle]:
        ...

    def latest_candle(self, instrument_id: str, timeframe: str) -> Candle | None:
        ...


@runtime_checkable
class QuoteStore(Protocol):
    def append_quote(self, quote: QuoteTick) -> None:
        ...

    def latest_quote(self, instrument_id: str) -> QuoteTick | None:
        ...


class InMemoryCandleStore:
    """Reference in-memory store for tests/architecture validation.

    Production storage should use a durable DB (SQLite/Postgres/TSDB) with the
    same identity/upsert semantics. Partitioning strategy (recommended):
    - table market_candles partitioned by timeframe (or instrument+timeframe)
    - primary key (instrument_id, timeframe, open_time)
    - indexes on (instrument_id, timeframe, open_time desc) and provenance.source
    - separate table market_quotes (append-only / latest materialized view)
    """

    def __init__(self) -> None:
        self._candles: dict[tuple[str, str, datetime], Candle] = {}

    def upsert_candles(self, candles: Iterable[Candle]) -> UpsertResult:
        inserted = updated = skipped = 0
        total = 0
        for candle in candles:
            total += 1
            key = candle.identity
            existing = self._candles.get(key)
            if existing is None:
                self._candles[key] = candle
                inserted += 1
            elif existing == candle:
                skipped += 1
            else:
                # Explicit upsert: incoming record replaces existing same identity.
                # Caller is responsible for provenance/validation policy.
                self._candles[key] = candle
                updated += 1
        return UpsertResult(inserted=inserted, updated=updated, skipped=skipped, total=total)

    def get_candles(self, query: CandleQuery) -> list[Candle]:
        rows = [c for c in self._candles.values() if c.instrument_id == query.instrument_id and c.timeframe == query.timeframe]
        if query.start is not None:
            rows = [c for c in rows if c.open_time >= query.start]
        if query.end is not None:
            rows = [c for c in rows if c.open_time <= query.end]
        rows.sort(key=lambda c: c.open_time, reverse=not query.ascending)
        if query.limit is not None:
            rows = rows[: max(0, query.limit)]
        return rows

    def latest_candle(self, instrument_id: str, timeframe: str) -> Candle | None:
        rows = self.get_candles(CandleQuery(instrument_id=instrument_id, timeframe=timeframe, ascending=False, limit=1))
        return rows[0] if rows else None


class InMemoryQuoteStore:
    def __init__(self) -> None:
        self._latest: dict[str, QuoteTick] = {}
        self._history: list[QuoteTick] = []

    def append_quote(self, quote: QuoteTick) -> None:
        self._history.append(quote)
        self._latest[quote.instrument_id] = quote

    def latest_quote(self, instrument_id: str) -> QuoteTick | None:
        return self._latest.get(instrument_id)

    @property
    def history(self) -> list[QuoteTick]:
        return list(self._history)
