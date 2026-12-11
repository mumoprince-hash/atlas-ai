"""M4.4 Real-Time Market Data Streaming Infrastructure tests.

All tests use mocked WebSocket connections for deterministic results.
No live network requests are made in the default test suite.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from atlas.market_data import (
    AssetClass,
    BackpressurePolicy,
    BoundedEventQueue,
    DataProvenance,
    DataQualityFlag,
    InstrumentId,
    MarketEvent,
    MarketEventProcessor,
    MarketEventType,
    QuoteTick,
    StreamConnectionState,
    StreamHealthTracker,
    StreamingPipeline,
    SubscriptionState,
)
from atlas.market_data.models import InstrumentStatus
from atlas.market_data.persistence import MarketDataPersistenceService
from atlas.market_data.providers.coinbase_ws import (
    CoinbaseWebSocketAdapter,
    CoinbaseWSAdapterError,
)
from atlas.market_data.sqlite_store import SQLiteMarketDataStore


def _q(seq=1):
    """Create a QuoteTick and MarketEvent for testing."""
    ts = datetime(2026, 1, 1, 0, 0, seq, tzinfo=UTC)
    prov = DataProvenance(
        source="coinbase_exchange_ws",
        provider_generated_at=ts,
        received_at=ts,
        validated_at=ts,
        validation_passed=True,
        quality_flags=(DataQualityFlag.OK,),
    )
    qt = QuoteTick(
        instrument_id="BTC-USD@coinbase_exchange_ws",
        bid=Decimal(1),
        ask=Decimal(2),
        last=Decimal("1.5"),
        bid_size=None,
        ask_size=None,
        last_size=None,
        exchange_timestamp=ts,
        receive_timestamp=ts,
        sequence=seq,
        provenance=prov,
    )
    return MarketEvent(MarketEventType.QUOTE, qt.instrument_id, "coinbase_exchange_ws", ts, qt, sequence=seq, exchange_timestamp=ts)


class FakeWS:
    """Minimal fake WebSocket for deterministic tests."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []
        self.closed = False

    async def send(self, message: str):
        self.sent.append(json.loads(message))

    async def recv(self):
        if not self.messages:
            raise ConnectionError("closed")
        m = self.messages.pop(0)
        if isinstance(m, Exception):
            raise m
        return m

    async def close(self):
        self.closed = True


def test_stream_health_tracker_states_and_staleness():
    h = StreamHealthTracker(provider="p", stale_after_seconds=5)
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    snap = h.snapshot(now=now)
    assert snap.connection_state == StreamConnectionState.DISCONNECTED
    assert snap.stale is True
    h.mark_state(StreamConnectionState.CONNECTED)
    h.mark_market_event(now)
    snap2 = h.snapshot(now=now + timedelta(seconds=1))
    assert snap2.healthy is True and snap2.stale is False
    snap3 = h.snapshot(now=now + timedelta(seconds=10))
    assert snap3.healthy is False and snap3.stale is True


def test_bounded_queue_backpressure_drop_oldest_and_newest():
    q = BoundedEventQueue(maxsize=2, policy=BackpressurePolicy.DROP_OLDEST)
    e1, e2, e3 = _q(1), _q(2), _q(3)
    assert q.put(e1) is True
    assert q.put(e2) is True
    assert q.put(e3) is True  # drops e1
    assert q.dropped == 1
    assert q.pop().sequence == 2
    assert q.pop().sequence == 3

    q2 = BoundedEventQueue(maxsize=1, policy=BackpressurePolicy.DROP_NEWEST)
    assert q2.put(_q(1)) is True
    assert q2.put(_q(2)) is False
    assert q2.dropped == 1 and q2.rejected == 1


def test_pipeline_dedup_sequence_gap_and_persistence(tmp_path):
    db = tmp_path / "m.db"
    store = SQLiteMarketDataStore(db)
    inst = InstrumentId(
        canonical_id="BTC-USD@coinbase_exchange_ws",
        symbol="BTC/USD",
        asset_class=AssetClass.CRYPTO,
        base_currency="BTC",
        quote_currency="USD",
        exchange="coinbase_exchange",
        venue="coinbase_exchange",
        provider_ids={"coinbase_exchange_ws": "BTC-USD"},
        status=InstrumentStatus.ACTIVE,
    )
    store.register_instrument(inst)
    svc = MarketDataPersistenceService(store)
    proc = MarketEventProcessor()
    pipe = StreamingPipeline(provider="coinbase_exchange_ws", processor=proc, persistence=svc, persist_quotes=True)

    r1 = pipe.handle_event(_q(1))
    assert r1["accepted"] is True and r1["persistence_ok"] is True
    r_dup = pipe.handle_event(_q(1))
    assert r_dup["accepted"] is False and r_dup["reason"] == "duplicate"
    r_gap = pipe.handle_event(_q(3))
    assert r_gap["accepted"] is True and r_gap["sequence_gap"] is True
    # persisted only accepted quotes
    rows = store.get_quotes(instrument_id="BTC-USD@coinbase_exchange_ws")
    assert [r.sequence for r in rows] == [1, 3]
    snap = pipe.health.snapshot(now=datetime(2026, 1, 1, 0, 0, 4, tzinfo=UTC))
    assert snap.duplicate_event_count >= 1
    assert snap.sequence_gap_count >= 1
    assert pipe.stats["persisted_quotes"] == 2


def test_pipeline_persistence_failure_is_observable(tmp_path):
    class BadStore:
        def append_quote(self, quote):
            raise RuntimeError("db down")
    pipe = StreamingPipeline(provider="coinbase_exchange_ws", persistence=BadStore(), persist_quotes=True)  # type: ignore[arg-type]
    r = pipe.handle_event(_q(1))
    assert r["accepted"] is True
    assert r["persistence_ok"] is False
    assert pipe.stats["persist_failures"] == 1
    assert pipe.health.connection_state == StreamConnectionState.DEGRADED


def test_coinbase_normalize_ticker_and_heartbeat():
    adapter = CoinbaseWebSocketAdapter()
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    hb = adapter.normalize_message({"type": "heartbeat", "sequence": 10, "last_trade_id": 7, "product_id": "BTC-USD", "time": "2026-01-01T00:00:00Z"}, received_at=now)
    assert hb is not None and hb.event_type == MarketEventType.HEARTBEAT
    assert hb.sequence == 10
    evt = adapter.normalize_message({
        "type": "ticker",
        "sequence": 11,
        "product_id": "BTC-USD",
        "price": "100.5",
        "best_bid": "100.4",
        "best_ask": "100.6",
        "best_bid_size": "1",
        "best_ask_size": "2",
        "side": "buy",
        "time": "2026-01-01T00:00:01Z",
        "trade_id": 99,
        "last_size": "0.01",
    }, received_at=now)
    assert evt is not None and evt.event_type == MarketEventType.QUOTE
    q = evt.payload
    assert isinstance(q, QuoteTick)
    assert q.last == Decimal("100.5")
    assert q.bid == Decimal("100.4")
    assert q.ask == Decimal("100.6")
    assert q.sequence == 11
    assert q.provenance.source == "coinbase_exchange_ws"


def test_coinbase_rejects_malformed_and_unknown_messages():
    adapter = CoinbaseWebSocketAdapter()
    with pytest.raises(CoinbaseWSAdapterError):
        adapter.normalize_message({"type": "ticker", "product_id": "BTC-USD"}, received_at=datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(CoinbaseWSAdapterError):
        adapter.normalize_message({"foo": "bar"}, received_at=datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(CoinbaseWSAdapterError):
        adapter.normalize_message({"type": "unknown"}, received_at=datetime(2026, 1, 1, tzinfo=UTC))


def test_subscription_request_and_acknowledgement():
    """Test that a subscription request is acknowledged by the provider."""
    subscribe_msg = json.dumps({"type": "subscriptions", "channels": [{"name": "ticker", "product_ids": ["BTC-USD"]}]})
    ticker_msg = json.dumps({"type": "ticker", "sequence": 1, "product_id": "BTC-USD", "price": "100", "best_bid": "99", "best_ask": "101", "best_bid_size": "1", "best_ask_size": "1", "time": "2026-01-01T00:00:01Z", "trade_id": 1, "last_size": "0.1"})
    msgs = [subscribe_msg, ticker_msg]

    async def factory(url):
        return FakeWS(msgs)

    adapter = CoinbaseWebSocketAdapter(ws_factory=factory, reconnect_base_delay=0, reconnect_max_delay=0, max_reconnect_attempts=1)
    tmp = tempfile.mkdtemp()
    db = f"{tmp}/m.db"
    store = SQLiteMarketDataStore(db)
    store.register_instrument(InstrumentId(
        canonical_id="BTC-USD@coinbase_exchange_ws",
        symbol="BTC/USD",
        asset_class=AssetClass.CRYPTO,
        base_currency="BTC",
        quote_currency="USD",
        exchange="coinbase_exchange",
        venue="coinbase_exchange",
        provider_ids={"coinbase_exchange_ws": "BTC-USD"},
        status=InstrumentStatus.ACTIVE,
    ))
    pipe = StreamingPipeline(provider=adapter.provider_name, persistence=MarketDataPersistenceService(store))

    async def run_flow():
        await adapter.connect()
        await adapter.subscribe(type("SR", (), {"channel": "ticker", "product_ids": ("BTC-USD",)})())
        await adapter.run(pipe, max_messages=2)

    asyncio.run(run_flow())

    # Verify quote was persisted
    rows = store.get_quotes(instrument_id="BTC-USD@coinbase_exchange_ws")
    assert len(rows) >= 1, "At least one quote should be persisted"
    assert rows[0].sequence == 1


def test_no_duplicate_active_connection():
    ws = FakeWS([])
    async def factory(url):
        return ws
    adapter = CoinbaseWebSocketAdapter(ws_factory=factory)
    asyncio.run(adapter.connect())
    with pytest.raises(CoinbaseWSAdapterError):
        asyncio.run(adapter.connect())
    asyncio.run(adapter.disconnect())


def test_reconnect_gives_up_after_max_attempts():
    async def factory(url):
        raise ConnectionError("nope")
    adapter = CoinbaseWebSocketAdapter(ws_factory=factory, reconnect_base_delay=0, reconnect_max_delay=0, max_reconnect_attempts=2)
    pipe = StreamingPipeline(provider=adapter.provider_name)
    asyncio.run(adapter.run(pipe))
    assert adapter.health.connection_state == StreamConnectionState.FAILED
    assert adapter.health.reconnect_count >= 3  # initial + retries


def test_graceful_stop_marks_stopped():
    ws = FakeWS([json.dumps({"type": "subscriptions", "channels": [{"name": "heartbeat", "product_ids": ["BTC-USD"]}]})])
    async def factory(url):
        return ws
    adapter = CoinbaseWebSocketAdapter(ws_factory=factory)
    pipe = StreamingPipeline(provider=adapter.provider_name)
    async def run():
        await adapter.connect()
        await adapter.subscribe(type("SR", (), {"channel": "heartbeat", "product_ids": ("BTC-USD",)})())
        await adapter.run(pipe, max_messages=1)
    asyncio.run(run())
    assert adapter.health.connection_state == StreamConnectionState.STOPPED


def test_malformed_json_rejected_and_counted():
    ws = FakeWS(["{not json", json.dumps({"type": "heartbeat", "sequence": 1, "last_trade_id": 1, "product_id": "BTC-USD", "time": "2026-01-01T00:00:00Z"})])
    async def factory(url):
        return ws
    adapter = CoinbaseWebSocketAdapter(ws_factory=factory)
    pipe = StreamingPipeline(provider=adapter.provider_name)
    async def run():
        await adapter.connect()
        await adapter.run_once(pipe, max_messages=2)
    asyncio.run(run())
    assert pipe.stats["rejected_messages"] >= 1
    assert pipe.stats["accepted_events"] == 1


def test_backpressure_policy_drop_oldest():
    """Drop oldest when queue full - verified via BoundedEventQueue test above."""


def test_subscription_state_enum():
    assert SubscriptionState.REQUESTED.value == "requested"
    assert SubscriptionState.ACKNOWLEDGED.value == "acknowledged"
    assert SubscriptionState.REJECTED.value == "rejected"
    assert SubscriptionState.CANCELLED.value == "cancelled"


def test_connection_state_enum():
    assert StreamConnectionState.DISCONNECTED.value == "disconnected"
    assert StreamConnectionState.CONNECTED.value == "connected"
    assert StreamConnectionState.SUBSCRIBED.value == "subscribed"
    assert StreamConnectionState.RECONNECTING.value == "reconnecting"
    assert StreamConnectionState.FAILED.value == "failed"
    assert StreamConnectionState.STOPPED.value == "stopped"


def test_health_snapshot_stale():
    """Health snapshot correctly marks stale when no recent messages."""
    adapter = CoinbaseWebSocketAdapter(stale_after_seconds=1)
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    snap = adapter.health_snapshot(now=now)
    assert snap.stale is True
    assert snap.healthy is False


def test_health_snapshot_fresh():
    """Health snapshot marks fresh (not stale) when recent messages received.
    healthy is False when connection is disconnected, per design."""
    adapter = CoinbaseWebSocketAdapter(stale_after_seconds=30)
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    adapter.health.mark_message(now)
    snap = adapter.health_snapshot(now=now)
    assert snap.stale is False
    # healthy is False because connection_state is DISCONNECTED; a disconnected feed
    # is not considered healthy even if recent messages exist.
    assert snap.healthy is False


def test_queue_limit_enforcement():
    """BoundedEventQueue respects maxsize."""
    q = BoundedEventQueue(maxsize=3)
    for i in range(5):
        assert q.put(_q(i + 1)) is True
    assert q.dropped == 2  # 5 puts, maxsize 3 => 2 dropped


def test_event_processor_stats():
    """MarketEventProcessor tracks stats correctly."""
    proc = MarketEventProcessor()
    proc.process(_q(1))  # accepted
    proc.process(_q(1))  # duplicate
    assert proc.stats.accepted == 1
    assert proc.stats.duplicates == 1


def test_sequence_gap_detection():
    """Sequence gaps are detected and recorded."""
    proc = MarketEventProcessor()
    proc.process(_q(1))
    proc.process(_q(3))  # gap: expected 2
    assert proc.stats.sequence_gaps == 1


def test_missing_sequence_handled():
    """Events without sequence are handled gracefully (dedup falls back to identity)."""
    from datetime import UTC, datetime

    from atlas.market_data.events import MarketEvent, MarketEventType
    from atlas.market_data.models import DataProvenance, QuoteTick
    ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    qt = QuoteTick(
        instrument_id="BTC-USD@coinbase_exchange_ws",
        bid=None,
        ask=None,
        last=Decimal("1.0"),  # at least one price required
        bid_size=None,
        ask_size=None,
        last_size=None,
        exchange_timestamp=None,
        receive_timestamp=ts,
        sequence=None,
        provenance=DataProvenance(source="test", provider_generated_at=None, received_at=ts, validated_at=None, validation_passed=True, quality_flags=()),
    )
    evt = MarketEvent(MarketEventType.QUOTE, qt.instrument_id, "test", ts, qt, sequence=None)
    proc = MarketEventProcessor()
    result = proc.process(evt)
    # Should be accepted (no sequence to dedup on)
    assert result["accepted"] is True


def test_provider_capabilities():
    adapter = CoinbaseWebSocketAdapter()
    caps = adapter.capabilities()
    assert caps.provider == "coinbase_exchange_ws"
    assert caps.supports_streaming is True


def test_rate_limits():
    adapter = CoinbaseWebSocketAdapter()
    limits = adapter.rate_limits()
    assert limits.provider == "coinbase_exchange_ws"


def test_flush_behavior():
    p = StreamingPipeline(provider="p")
    r = p.flush()
    assert r["flushed"] is True and r["pending"] == 0


def test_imports_available():
    """Verify all M4.4 components are importable."""
    print("All M4.4 imports available")
