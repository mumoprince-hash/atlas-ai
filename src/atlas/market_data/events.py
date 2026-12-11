"""Real-time market-data event architecture (M4.1 foundation).

Handles normalized event contracts, ordering/dedup rules, staleness detection,
and subscriber isolation. No live provider connections in M4.1.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum

from .models import Candle, QuoteTick, ensure_utc


class MarketEventType(str, Enum):
    QUOTE = "quote"
    CANDLE = "candle"
    HEARTBEAT = "heartbeat"
    PROVIDER_STATUS = "provider_status"


@dataclass(frozen=True)
class MarketEvent:
    event_type: MarketEventType
    instrument_id: str | None
    provider: str
    received_at: datetime
    payload: object
    sequence: int | None = None
    exchange_timestamp: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "received_at", ensure_utc(self.received_at, name="received_at"))
        if self.exchange_timestamp is not None:
            object.__setattr__(self, "exchange_timestamp", ensure_utc(self.exchange_timestamp, name="exchange_timestamp"))


@dataclass(frozen=True)
class StaleFeedStatus:
    instrument_id: str
    stale: bool
    last_exchange_timestamp: datetime | None
    last_received_at: datetime | None
    threshold_seconds: int
    reason: str = ""


@dataclass(frozen=True)
class DedupResult:
    duplicate: bool
    reason: str = "ok"
    sequence_gap: bool = False
    expected_sequence: int | None = None


class EventDeduplicator:
    """Dedup by explicit sequence (per provider/instrument/channel context) or candle identity.

    Backward compatible: is_duplicate() preserves M4.1 behavior.
    check() adds sequence-gap/regression diagnostics for M4.4.
    """

    def __init__(self, max_keys: int = 10000) -> None:
        self._seen_sequences: dict[tuple[str, str], int] = {}
        self._seen_candles: deque[tuple[str, str, datetime]] = deque()
        self._seen_candle_set: set[tuple[str, str, datetime]] = set()
        self._max_keys = max_keys

    def check(self, event: MarketEvent) -> DedupResult:
        if event.sequence is not None and event.instrument_id is not None:
            key = (event.provider, event.instrument_id)
            last = self._seen_sequences.get(key)
            if last is not None and event.sequence <= last:
                return DedupResult(True, "duplicate_or_regression", expected_sequence=last + 1)
            gap = last is not None and event.sequence > last + 1
            self._seen_sequences[key] = event.sequence
            if gap:
                return DedupResult(False, "sequence_gap", sequence_gap=True, expected_sequence=last + 1)
            return DedupResult(False, "ok")

        if isinstance(event.payload, Candle):
            ident = event.payload.identity
            if ident in self._seen_candle_set:
                return DedupResult(True, "duplicate_candle")
            self._seen_candle_set.add(ident)
            self._seen_candles.append(ident)
            while len(self._seen_candles) > self._max_keys:
                old = self._seen_candles.popleft()
                self._seen_candle_set.discard(old)
        return DedupResult(False, "ok")

    def is_duplicate(self, event: MarketEvent) -> bool:
        return self.check(event).duplicate


class StaleFeedDetector:
    def __init__(self, threshold_seconds: int = 120) -> None:
        if threshold_seconds <= 0:
            raise ValueError("threshold_seconds must be > 0")
        self.threshold_seconds = threshold_seconds
        self._last_exchange: dict[str, datetime] = {}
        self._last_received: dict[str, datetime] = {}

    def observe(self, event: MarketEvent) -> None:
        if event.instrument_id is None:
            return
        self._last_received[event.instrument_id] = event.received_at
        ts = event.exchange_timestamp
        if isinstance(event.payload, QuoteTick) and event.payload.exchange_timestamp is not None:
            ts = event.payload.exchange_timestamp
        if isinstance(event.payload, Candle):
            ts = event.payload.close_time
        if ts is not None:
            self._last_exchange[event.instrument_id] = ts

    def status(self, instrument_id: str, *, now: datetime | None = None) -> StaleFeedStatus:
        now_utc = ensure_utc(now or datetime.now(UTC), name="now")
        last_ex = self._last_exchange.get(instrument_id)
        last_rx = self._last_received.get(instrument_id)
        reference = last_ex or last_rx
        if reference is None:
            return StaleFeedStatus(instrument_id, True, None, None, self.threshold_seconds, "no data received")
        age = (now_utc - reference).total_seconds()
        stale = age > self.threshold_seconds
        reason = f"age={age:.1f}s threshold={self.threshold_seconds}s" if stale else "fresh"
        return StaleFeedStatus(instrument_id, stale, last_ex, last_rx, self.threshold_seconds, reason)


class SubscriberBus:
    """Simple subscriber isolation: one handler error does not affect others."""

    def __init__(self) -> None:
        self._subs: dict[MarketEventType, list[Callable[[MarketEvent], None]]] = defaultdict(list)

    def subscribe(self, event_type: MarketEventType, handler: Callable[[MarketEvent], None]) -> None:
        self._subs[event_type].append(handler)

    def publish(self, event: MarketEvent) -> list[Exception]:
        errors: list[Exception] = []
        for handler in list(self._subs.get(event.event_type, [])):
            try:
                handler(event)
            except Exception as e:  # noqa: BLE001 - isolation boundary
                errors.append(e)
        return errors


@dataclass
class ProcessorStats:
    accepted: int = 0
    duplicates: int = 0
    rejected: int = 0
    sequence_gaps: int = 0
    handler_errors: int = 0


class MarketEventProcessor:
    """Normalizes/validates/dedups/orders events before dispatch.

    Ordering rule: events are accepted as-received but deduped; consumers should
    use exchange_timestamp/sequence for ordering. Processor never fabricates data.
    """

    def __init__(self, *, deduplicator: EventDeduplicator | None = None, stale_detector: StaleFeedDetector | None = None, bus: SubscriberBus | None = None) -> None:
        self.deduplicator = deduplicator or EventDeduplicator()
        self.stale_detector = stale_detector or StaleFeedDetector()
        self.bus = bus or SubscriberBus()
        self.stats = ProcessorStats()

    def process(self, event: MarketEvent) -> dict[str, object]:
        dedup = self.deduplicator.check(event)
        if dedup.duplicate:
            self.stats.duplicates += 1
            return {"accepted": False, "reason": "duplicate", "detail": dedup.reason}
        # Basic validation: payload type must match event type.
        if event.event_type == MarketEventType.QUOTE and not isinstance(event.payload, QuoteTick):
            self.stats.rejected += 1
            return {"accepted": False, "reason": "invalid quote payload"}
        if event.event_type == MarketEventType.CANDLE and not isinstance(event.payload, Candle):
            self.stats.rejected += 1
            return {"accepted": False, "reason": "invalid candle payload"}
        if dedup.sequence_gap:
            self.stats.sequence_gaps += 1
        self.stale_detector.observe(event)
        handler_errors = self.bus.publish(event)
        self.stats.accepted += 1
        self.stats.handler_errors += len(handler_errors)
        return {
            "accepted": True,
            "reason": "ok",
            "handler_errors": len(handler_errors),
            "sequence_gap": dedup.sequence_gap,
            "expected_sequence": dedup.expected_sequence,
        }
