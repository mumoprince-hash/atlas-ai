"""Provider-independent streaming contracts for M4.4.

No live trading. No provider-specific payloads leak outside adapters.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

from .events import MarketEvent, MarketEventProcessor, MarketEventType
from .models import QuoteTick, ensure_utc
from .persistence import MarketDataPersistenceService


class StreamConnectionState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    SUBSCRIBING = "subscribing"
    SUBSCRIBED = "subscribed"
    DEGRADED = "degraded"
    RECONNECTING = "reconnecting"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class SubscriptionState(str, Enum):
    REQUESTED = "requested"
    ACKNOWLEDGED = "acknowledged"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class StreamSubscriptionRequest:
    channel: str
    product_ids: tuple[str, ...]


@dataclass(frozen=True)
class StreamSubscriptionStatus:
    channel: str
    product_ids: tuple[str, ...]
    state: SubscriptionState
    updated_at: datetime
    message: str = ""


@dataclass(frozen=True)
class StreamHealthSnapshot:
    provider: str
    connection_state: StreamConnectionState
    healthy: bool
    stale: bool
    last_message_at: datetime | None = None
    last_market_event_at: datetime | None = None
    last_heartbeat_at: datetime | None = None
    reconnect_count: int = 0
    consecutive_failures: int = 0
    duplicate_event_count: int = 0
    sequence_gap_count: int = 0
    rejected_message_count: int = 0
    queue_depth: int = 0
    dropped_event_count: int = 0
    last_error: str | None = None
    subscriptions: tuple[StreamSubscriptionStatus, ...] = ()


@dataclass
class StreamHealthTracker:
    provider: str
    stale_after_seconds: int = 30
    connection_state: StreamConnectionState = StreamConnectionState.DISCONNECTED
    last_message_at: datetime | None = None
    last_market_event_at: datetime | None = None
    last_heartbeat_at: datetime | None = None
    reconnect_count: int = 0
    consecutive_failures: int = 0
    duplicate_event_count: int = 0
    sequence_gap_count: int = 0
    rejected_message_count: int = 0
    queue_depth: int = 0
    dropped_event_count: int = 0
    last_error: str | None = None
    subscriptions: dict[tuple[str, tuple[str, ...]], StreamSubscriptionStatus] = field(default_factory=dict)

    def mark_state(self, state: StreamConnectionState, *, error: str | None = None) -> None:
        self.connection_state = state
        if error is not None:
            self.last_error = error
        if state in {StreamConnectionState.CONNECTED, StreamConnectionState.SUBSCRIBED}:
            self.consecutive_failures = 0
            if error is None:
                self.last_error = None
        if state == StreamConnectionState.FAILED:
            self.consecutive_failures += 1

    def mark_message(self, ts: datetime | None = None) -> None:
        self.last_message_at = ensure_utc(ts or datetime.now(UTC), name="ts")

    def mark_market_event(self, ts: datetime | None = None) -> None:
        t = ensure_utc(ts or datetime.now(UTC), name="ts")
        self.last_market_event_at = t
        self.last_message_at = t

    def mark_heartbeat(self, ts: datetime | None = None) -> None:
        t = ensure_utc(ts or datetime.now(UTC), name="ts")
        self.last_heartbeat_at = t
        self.last_message_at = t

    def set_subscription(self, status: StreamSubscriptionStatus) -> None:
        key = (status.channel, tuple(status.product_ids))
        self.subscriptions[key] = status

    def snapshot(self, *, now: datetime | None = None) -> StreamHealthSnapshot:
        now_utc = ensure_utc(now or datetime.now(UTC), name="now")
        ref = self.last_market_event_at or self.last_heartbeat_at or self.last_message_at
        stale = True
        if ref is not None:
            stale = (now_utc - ref).total_seconds() > self.stale_after_seconds
        healthy = (
            self.connection_state in {StreamConnectionState.CONNECTED, StreamConnectionState.SUBSCRIBED, StreamConnectionState.DEGRADED}
            and not stale
            and self.connection_state != StreamConnectionState.DEGRADED
        )
        # DEGRADED means connected but not healthy.
        if self.connection_state == StreamConnectionState.DEGRADED:
            healthy = False
        return StreamHealthSnapshot(
            provider=self.provider,
            connection_state=self.connection_state,
            healthy=healthy,
            stale=stale,
            last_message_at=self.last_message_at,
            last_market_event_at=self.last_market_event_at,
            last_heartbeat_at=self.last_heartbeat_at,
            reconnect_count=self.reconnect_count,
            consecutive_failures=self.consecutive_failures,
            duplicate_event_count=self.duplicate_event_count,
            sequence_gap_count=self.sequence_gap_count,
            rejected_message_count=self.rejected_message_count,
            queue_depth=self.queue_depth,
            dropped_event_count=self.dropped_event_count,
            last_error=self.last_error,
            subscriptions=tuple(self.subscriptions.values()),
        )

class BackpressurePolicy(str, Enum):
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    REJECT = "reject"  # alias to drop newest but counted as rejected


class BoundedEventQueue:
    """Simple bounded queue with explicit drop accounting (sync, deterministic for tests)."""

    def __init__(self, maxsize: int = 1000, policy: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be > 0")
        self.maxsize = maxsize
        self.policy = policy
        self._items: deque[MarketEvent] = deque()
        self.dropped = 0
        self.rejected = 0

    def __len__(self) -> int:
        return len(self._items)

    def put(self, event: MarketEvent) -> bool:
        if len(self._items) < self.maxsize:
            self._items.append(event)
            return True
        if self.policy == BackpressurePolicy.DROP_OLDEST:
            self._items.popleft()
            self._items.append(event)
            self.dropped += 1
            return True
        # DROP_NEWEST / REJECT
        self.dropped += 1
        self.rejected += 1
        return False

    def pop(self) -> MarketEvent | None:
        if not self._items:
            return None
        return self._items.popleft()


class StreamingPipeline:
    """Provider-independent pipeline: dedup/sequence/health/dispatch/optional persistence.

    Accepts canonical MarketEvent objects (adapter is responsible for validation+normalization).
    """

    def __init__(
        self,
        *,
        provider: str,
        processor: MarketEventProcessor | None = None,
        health: StreamHealthTracker | None = None,
        queue_maxsize: int = 1000,
        backpressure: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST,
        persistence: MarketDataPersistenceService | None = None,
        persist_quotes: bool = True,
    ) -> None:
        self.provider = provider
        self.processor = processor or MarketEventProcessor()
        self.health = health or StreamHealthTracker(provider=provider)
        self.queue = BoundedEventQueue(maxsize=queue_maxsize, policy=backpressure)
        self.persistence = persistence
        self.persist_quotes = persist_quotes
        self.stats = {
            "received_messages": 0,
            "accepted_events": 0,
            "duplicate_events": 0,
            "sequence_gaps": 0,
            "rejected_messages": 0,
            "dropped_events": 0,
            "persisted_quotes": 0,
            "persist_failures": 0,
        }

    def _sync_health(self) -> None:
        self.health.duplicate_event_count = self.processor.stats.duplicates
        self.health.sequence_gap_count = self.processor.stats.sequence_gaps
        self.health.rejected_message_count = self.stats["rejected_messages"]
        self.health.dropped_event_count = self.queue.dropped
        self.health.queue_depth = len(self.queue)

    def handle_event(self, event: MarketEvent) -> dict[str, object]:
        self.stats["received_messages"] += 1
        self.health.mark_message(event.received_at)
        if not self.queue.put(event):
            self.stats["dropped_events"] += 1
            self.stats["rejected_messages"] += 1
            self._sync_health()
            return {"accepted": False, "reason": "backpressure_drop"}

        queued = self.queue.pop()
        assert queued is not None
        result = self.processor.process(queued)
        self._sync_health()
        if not result.get("accepted"):
            reason = str(result.get("reason", ""))
            if reason == "duplicate":
                self.stats["duplicate_events"] += 1
            else:
                self.stats["rejected_messages"] += 1
            if result.get("detail") == "duplicate_or_regression":
                self.health.mark_state(StreamConnectionState.DEGRADED, error="sequence_regression_or_duplicate")
            return result

        if result.get("sequence_gap"):
            self.health.mark_state(StreamConnectionState.DEGRADED, error="sequence_gap_detected")

        if queued.event_type == MarketEventType.HEARTBEAT:
            self.health.mark_heartbeat(queued.received_at)
        else:
            self.health.mark_market_event(queued.received_at)

        self.stats["accepted_events"] += 1
        if queued.event_type == MarketEventType.QUOTE and self.persist_quotes and self.persistence is not None:
            try:
                payload = queued.payload
                if not isinstance(payload, QuoteTick):
                    raise TypeError("quote payload must be QuoteTick")
                self.persistence.persist_quote(payload)
                self.stats["persisted_quotes"] += 1
            except Exception as e:  # noqa: BLE001
                self.stats["persist_failures"] += 1
                self.health.mark_state(StreamConnectionState.DEGRADED, error=f"persistence_failure:{type(e).__name__}")
                result = dict(result)
                result["persistence_error"] = str(e)
                result["persistence_ok"] = False
                self._sync_health()
                return result
        self._sync_health()
        result = dict(result)
        result["persistence_ok"] = True
        return result

    def flush(self) -> dict[str, object]:
        """M4.4 uses synchronous per-event persistence; flush is explicit no-op boundary."""
        self._sync_health()
        return {"flushed": True, "pending": 0, "queue_depth": len(self.queue)}
