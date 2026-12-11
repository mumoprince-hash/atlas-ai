from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from atlas.market_data import (
    AssetClass,
    Candle,
    DataProvenance,
    DataQualityFlag,
    EventDeduplicator,
    HistoricalCandleProvider,
    InMemoryCandleStore,
    InstrumentDiscoveryProvider,
    InstrumentId,
    InstrumentStatus,
    LatestQuoteProvider,
    MarketEvent,
    MarketEventProcessor,
    MarketEventType,
    ProviderCapabilities,
    ProviderHealth,
    ProviderHealthProvider,
    QuoteTick,
    RateLimitInfo,
    StaleFeedDetector,
    StreamingMarketDataProvider,
    SubscriberBus,
    TimeframeRegistry,
    candle_identity,
    ensure_utc,
)


def _prov(source: str = "testprov") -> DataProvenance:
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    return DataProvenance(
        source=source,
        provider_generated_at=now,
        received_at=now + timedelta(seconds=1),
        validated_at=now + timedelta(seconds=2),
        validation_passed=True,
        quality_flags=(DataQualityFlag.OK,),
    )


def _candle(**overrides):
    base = {
        "instrument_id": "BTC/USD",
        "timeframe": "1m",
        "open_time": datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        "close_time": datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
        "open": Decimal("100.00"),
        "high": Decimal("101.00"),
        "low": Decimal("99.00"),
        "close": Decimal("100.50"),
        "volume": Decimal("12.3456"),
        "provenance": _prov(),
    }
    base.update(overrides)
    return Candle(**base)


def test_canonical_candle_schema_and_decimal_precision() -> None:
    c = _candle(open="100.10", high="101.90", low="99.01", close="100.10", volume="0.00000001")
    assert c.open == Decimal("100.10")
    assert c.volume == Decimal("0.00000001")
    assert c.identity == ("BTC/USD", "1m", datetime(2026, 1, 1, 0, 0, tzinfo=UTC))


@pytest.mark.parametrize(
    "overrides,msg",
    [
        ({"high": Decimal("98.00")}, "high cannot be below low"),
        ({"open": Decimal("102.00")}, "open must be within high/low range"),
        ({"close": Decimal("98.00")}, "close must be within high/low range"),
        ({"volume": Decimal(-1)}, "cannot be negative"),
        ({"close_time": datetime(2025, 12, 31, 23, 59, tzinfo=UTC)}, "close_time must be >= open_time"),
    ],
)
def test_invalid_ohlcv_rejected(overrides, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        _candle(**overrides)


def test_decimal_rejects_float_for_precision_safety() -> None:
    with pytest.raises(TypeError, match="precision safety"):
        _candle(open=100.1)  # float rejected


def test_timestamp_normalization_requires_utc_aware() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        _candle(open_time=datetime(2026, 1, 1, 0, 0))  # naive
    # aware non-UTC is normalized to UTC
    tokyo = datetime(2026, 1, 1, 9, 0, tzinfo=UTC).astimezone()
    c = _candle(open_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC), close_time=datetime(2026, 1, 1, 0, 1, tzinfo=UTC))
    assert c.open_time.tzinfo is not None
    assert c.open_time.utcoffset() == timedelta(0)
    assert ensure_utc(tokyo).utcoffset() == timedelta(0)


def test_instrument_identity_collision_guard() -> None:
    a = InstrumentId("CRYPTO:BTC-USD:COINBASE", "BTC/USD", AssetClass.CRYPTO, base_currency="BTC", quote_currency="USD", exchange="coinbase", provider_ids={"coinbase": "BTC-USD"}, status=InstrumentStatus.ACTIVE)
    b = InstrumentId("CRYPTO:BTC-USD:KRAKEN", "BTC/USD", AssetClass.CRYPTO, base_currency="BTC", quote_currency="USD", exchange="kraken", provider_ids={"kraken": "XBTUSD"}, status=InstrumentStatus.ACTIVE)
    assert a.canonical_id != b.canonical_id
    assert a.identity_key() != b.identity_key()  # same symbol, different venue
    # same symbol different asset class
    c = InstrumentId("EQ:BTC:NYSE", "BTC", AssetClass.EQUITY, exchange="NYSE")
    assert a.identity_key() != c.identity_key()


def test_duplicate_candle_identity_detected_by_store() -> None:
    store = InMemoryCandleStore()
    c1 = _candle()
    c2 = _candle(close=Decimal("100.90"))  # same identity, different payload
    r1 = store.upsert_candles([c1])
    assert (r1.inserted, r1.updated, r1.skipped) == (1, 0, 0)
    r2 = store.upsert_candles([c1])
    assert (r2.inserted, r2.updated, r2.skipped) == (0, 0, 1)
    r3 = store.upsert_candles([c2])
    assert (r3.inserted, r3.updated, r3.skipped) == (0, 1, 0)
    got = store.latest_candle("BTC/USD", "1m")
    assert got is not None and got.close == Decimal("100.90")


def test_candle_identity_function() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    assert candle_identity("X", "1h", ts) == ("X", "1h", ts)


def test_quote_missing_optional_fields_allowed() -> None:
    q = QuoteTick(
        instrument_id="BTC/USD",
        bid=Decimal(100),
        ask=None,
        last=Decimal("100.5"),
        bid_size=None,
        ask_size=None,
        last_size=None,
        exchange_timestamp=None,
        receive_timestamp=datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
        sequence=None,
        provenance=DataProvenance(source="testprov", validation_passed=True),
    )
    assert q.ask is None
    assert q.bid_size is None
    assert q.sequence is None
    assert q.last == Decimal("100.5")


def test_quote_requires_some_price_and_valid_spread() -> None:
    with pytest.raises(ValueError, match="at least one"):
        QuoteTick(instrument_id="BTC/USD", provenance=DataProvenance(source="p"))
    with pytest.raises(ValueError, match="bid cannot be greater than ask"):
        QuoteTick(instrument_id="BTC/USD", bid=Decimal(101), ask=Decimal(100), provenance=DataProvenance(source="p"))


def test_provenance_preserved() -> None:
    p = _prov("providerA")
    c = _candle(provenance=p)
    assert c.provenance.source == "providerA"
    assert c.provenance.validation_passed is True
    assert c.provenance.quality_flags == (DataQualityFlag.OK,)
    assert c.provenance.provider_generated_at is not None
    assert c.provenance.received_at is not None


def test_stale_data_identification() -> None:
    det = StaleFeedDetector(threshold_seconds=30)
    now = datetime(2026, 1, 1, 0, 10, 0, tzinfo=UTC)
    event = MarketEvent(
        event_type=MarketEventType.QUOTE,
        instrument_id="BTC/USD",
        provider="test",
        received_at=now - timedelta(seconds=10),
        exchange_timestamp=now - timedelta(seconds=10),
        payload=QuoteTick(instrument_id="BTC/USD", last=Decimal(1), provenance=DataProvenance(source="test"), exchange_timestamp=now - timedelta(seconds=10), receive_timestamp=now - timedelta(seconds=10)),
    )
    det.observe(event)
    fresh = det.status("BTC/USD", now=now)
    assert fresh.stale is False
    stale = det.status("BTC/USD", now=now + timedelta(seconds=60))
    assert stale.stale is True
    assert "threshold" in stale.reason


def test_event_dedup_by_sequence_and_candle_identity() -> None:
    dedup = EventDeduplicator()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    e1 = MarketEvent(MarketEventType.QUOTE, "BTC/USD", "p", now, QuoteTick(instrument_id="BTC/USD", last=Decimal(1), provenance=DataProvenance(source="p")), sequence=1)
    e2 = MarketEvent(MarketEventType.QUOTE, "BTC/USD", "p", now, QuoteTick(instrument_id="BTC/USD", last=Decimal(2), provenance=DataProvenance(source="p")), sequence=1)
    e3 = MarketEvent(MarketEventType.QUOTE, "BTC/USD", "p", now, QuoteTick(instrument_id="BTC/USD", last=Decimal(2), provenance=DataProvenance(source="p")), sequence=2)
    assert dedup.is_duplicate(e1) is False
    assert dedup.is_duplicate(e2) is True
    assert dedup.is_duplicate(e3) is False

    dedup2 = EventDeduplicator()
    c = _candle()
    ce1 = MarketEvent(MarketEventType.CANDLE, c.instrument_id, "p", now, c)
    ce2 = MarketEvent(MarketEventType.CANDLE, c.instrument_id, "p", now, c)
    assert dedup2.is_duplicate(ce1) is False
    assert dedup2.is_duplicate(ce2) is True


def test_provider_interface_contracts_runtime_checkable() -> None:
    class P:
        provider_name = "dummy"
        def list_instruments(self): return []
        def get_instrument(self, instrument_id): return None
        def get_historical_candles(self, request): return []
        def get_latest_quote(self, request): return None
        def health(self): return ProviderHealth(provider="dummy", healthy=True)
        def capabilities(self): return ProviderCapabilities(provider="dummy")
        def rate_limits(self): return RateLimitInfo(provider="dummy")

    p = P()
    assert isinstance(p, InstrumentDiscoveryProvider)
    assert isinstance(p, HistoricalCandleProvider)
    assert isinstance(p, LatestQuoteProvider)
    assert isinstance(p, ProviderHealthProvider)
    # Streaming is async; shape check via annotations/attributes is enough for protocol.
    assert hasattr(StreamingMarketDataProvider, "subscribe")


def test_timeframe_registry_extensible() -> None:
    from atlas.errors import AtlasError
    from atlas.market_data.timeframes import Timeframe

    reg = TimeframeRegistry()
    assert reg.supports("1m")
    assert reg.supports("1w")
    reg.register(Timeframe("2h", 7200, "2 hours"))
    assert reg.seconds("2h") == 7200
    with pytest.raises(AtlasError):
        reg.get("3h")


def test_market_event_processor_validates_and_isolates_subscribers() -> None:
    bus = SubscriberBus()
    seen = []
    def ok(ev): seen.append(ev.event_type)
    def bad(ev): raise RuntimeError("boom")
    bus.subscribe(MarketEventType.QUOTE, ok)
    bus.subscribe(MarketEventType.QUOTE, bad)
    proc = MarketEventProcessor(bus=bus, stale_detector=StaleFeedDetector(9999))
    now = datetime(2026, 1, 1, tzinfo=UTC)
    ev = MarketEvent(MarketEventType.QUOTE, "BTC/USD", "p", now, QuoteTick(instrument_id="BTC/USD", last=Decimal(1), provenance=DataProvenance(source="p")), sequence=10, exchange_timestamp=now)
    res = proc.process(ev)
    assert res["accepted"] is True
    assert res["handler_errors"] == 1
    assert seen == [MarketEventType.QUOTE]
    # invalid payload
    bad_ev = MarketEvent(MarketEventType.QUOTE, "BTC/USD", "p", now, {"bad": True})
    res2 = proc.process(bad_ev)
    assert res2["accepted"] is False
