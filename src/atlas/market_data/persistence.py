"""Explicit persistence workflow for normalized market data (M4.3).

Accepts already-normalized M4.1 models (e.g. from M4.2 adapters) and persists
through storage interfaces. No trading actions, no provider failover.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .models import Candle, InstrumentId, QuoteTick
from .storage import UpsertResult


@dataclass(frozen=True)
class PersistenceReport:
    instruments_registered: int
    candles: UpsertResult | None
    quotes_inserted: int


class MarketDataPersistenceService:
    def __init__(self, store: object) -> None:
        self.store = store

    def persist_instruments(self, instruments: Iterable[InstrumentId]) -> int:
        count = 0
        for inst in instruments:
            self.store.register_instrument(inst)  # type: ignore[attr-defined]
            count += 1
        return count

    def persist_candles(self, candles: Iterable[Candle], *, instrument: InstrumentId | None = None) -> UpsertResult:
        candles = list(candles)
        if instrument is not None:
            self.store.register_instrument(instrument)  # type: ignore[attr-defined]
        else:
            # ensure referenced instruments exist? caller must register; we fail closed in store.
            pass
        return self.store.upsert_candles(candles)  # type: ignore[attr-defined]

    def persist_quote(self, quote: QuoteTick, *, instrument: InstrumentId | None = None) -> int:
        if instrument is not None:
            self.store.register_instrument(instrument)  # type: ignore[attr-defined]
        return int(self.store.append_quote(quote))  # type: ignore[attr-defined]
