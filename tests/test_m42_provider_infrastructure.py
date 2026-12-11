from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from atlas.market_data import (
    HistoricalCandleProvider,
    HistoricalCandleRequest,
    InstrumentDiscoveryProvider,
    LatestQuoteProvider,
    ProviderHealthProvider,
    QuoteRequest,
)
from atlas.market_data.providers import (
    CircuitBreaker,
    CoinbaseExchangeAdapter,
    ProviderError,
    ProviderErrorKind,
    ProviderRegistry,
    RateLimiter,
    RetryPolicy,
    call_with_reliability,
)


def test_registry_register_get_lifecycle_and_health() -> None:
    reg = ProviderRegistry()
    adapter = CoinbaseExchangeAdapter(_fetch_json=lambda url, **kw: {"id": "BTC-USD"})
    rec = reg.register(adapter)
    assert rec.name == "coinbase_exchange"
    assert rec.healthy is None  # registered does not mean healthy
    assert reg.get("coinbase_exchange") is adapter
    h = reg.check_health("coinbase_exchange")
    assert h.healthy is True
    assert reg.record("coinbase_exchange").healthy is True
    reg.shutdown()
    assert reg.closed is True
    with pytest.raises(RuntimeError):
        reg.register(adapter, name="x")


def test_registry_capabilities_and_explicit_selection() -> None:
    reg = ProviderRegistry()
    reg.register(CoinbaseExchangeAdapter(_fetch_json=lambda url, **kw: {"iso": "x"}), enabled=True)
    caps = reg.capabilities("coinbase_exchange")
    assert caps.supports_historical_candles is True
    assert caps.supports_streaming is False
    # explicit selection
    p = reg.select("coinbase_exchange", require_healthy=False)
    assert isinstance(p, CoinbaseExchangeAdapter)
    # unhealthy selection blocked when required
    reg.record("coinbase_exchange").healthy = False
    with pytest.raises(RuntimeError, match="unhealthy"):
        reg.select("coinbase_exchange", require_healthy=True)


def test_coinbase_instrument_normalization() -> None:
    product = {
        "id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD",
        "status": "online", "trading_disabled": False, "display_name": "BTC/USD",
    }
    adapter = CoinbaseExchangeAdapter(_fetch_json=lambda url, **kw: [product] if url.endswith("/products") else product)
    insts = list(adapter.list_instruments())
    assert len(insts) == 1
    i = insts[0]
    assert i.canonical_id == "CRYPTO:BTC/USD:COINBASE"
    assert i.symbol == "BTC/USD"
    assert i.base_currency == "BTC" and i.quote_currency == "USD"
    assert i.exchange == "coinbase_exchange"
    assert i.provider_ids["coinbase_exchange"] == "BTC-USD"
    assert i.status.value == "active"


def test_coinbase_rejects_ambiguous_mapping() -> None:
    bad = {"id": "BTCUSD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False}
    adapter = CoinbaseExchangeAdapter(_fetch_json=lambda url, **kw: [bad])
    assert list(adapter.list_instruments()) == []


def test_historical_candle_normalization_decimal_utc_provenance() -> None:
    # Coinbase row: [time, low, high, open, close, volume]
    rows = [[1704067200, "99.01", "101.90", "100.10", "100.50", "12.34567890"]]
    def fetch(url, **kw):
        if "/products/BTC-USD" in url and "candles" not in url:
            return {"id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False}
        if "candles" in url:
            return rows
        raise AssertionError(url)
    adapter = CoinbaseExchangeAdapter(_fetch_json=fetch)
    candles = list(adapter.get_historical_candles(HistoricalCandleRequest(instrument_id="BTC-USD", timeframe="1h", start=datetime(2024,1,1,tzinfo=UTC), end=datetime(2024,1,1,2,0,tzinfo=UTC), limit=10)))
    assert len(candles) == 1
    c = candles[0]
    assert c.instrument_id == "CRYPTO:BTC/USD:COINBASE"
    assert c.open == Decimal("100.10")
    assert c.high == Decimal("101.90")
    assert c.low == Decimal("99.01")
    assert c.close == Decimal("100.50")
    assert c.volume == Decimal("12.34567890")
    assert c.open_time == datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    assert c.close_time == datetime(2024, 1, 1, 1, 0, tzinfo=UTC)
    assert c.open_time.tzinfo == UTC
    assert c.provenance.source == "coinbase_exchange"
    assert c.provenance.validation_passed is True


def test_historical_candle_pagination_and_dedup() -> None:
    # two windows will be requested when range > 300 candles worth
    calls = []
    def fetch(url, **kw):
        calls.append(url)
        if url.endswith("/products/BTC-USD"):
            return {"id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False}
        # return overlapping/duplicate row to verify dedup
        return [[1704067200, "1", "2", "1.5", "1.8", "10"], [1704067200, "1", "2", "1.5", "1.8", "10"]]
    adapter = CoinbaseExchangeAdapter(_fetch_json=fetch)
    start = datetime(2024,1,1,tzinfo=UTC)
    end = start + timedelta(hours=400)  # > 300 hourly candles => 2 windows
    candles = list(adapter.get_historical_candles(HistoricalCandleRequest(instrument_id="BTC-USD", timeframe="1h", start=start, end=end, limit=1000)))
    assert len([u for u in calls if "candles" in u]) == 2
    assert len(candles) == 1  # deduped


def test_latest_quote_normalization_and_missing_optional_fields() -> None:
    def fetch(url, **kw):
        if url.endswith("/products/BTC-USD"):
            return {"id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False}
        return {"ask": "101.0", "bid": "100.0", "price": "100.5", "size": "0.01", "time": "2026-01-01T00:00:00Z", "trade_id": 123}
    adapter = CoinbaseExchangeAdapter(_fetch_json=fetch)
    q = adapter.get_latest_quote(QuoteRequest(instrument_id="BTC-USD"))
    assert q is not None
    assert q.bid == Decimal("100.0")
    assert q.ask == Decimal("101.0")
    assert q.last == Decimal("100.5")
    assert q.last_size == Decimal("0.01")
    assert q.bid_size is None and q.ask_size is None  # not supplied
    assert q.sequence == 123
    assert q.exchange_timestamp == datetime(2026,1,1,tzinfo=UTC)
    assert q.provenance.source == "coinbase_exchange"

    # missing bid/ask allowed if last present
    def fetch2(url, **kw):
        if url.endswith("/products/BTC-USD"):
            return {"id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False}
        return {"price": "100.5", "time": "2026-01-01T00:00:00Z"}
    adapter2 = CoinbaseExchangeAdapter(_fetch_json=fetch2)
    q2 = adapter2.get_latest_quote(QuoteRequest(instrument_id="BTC-USD"))
    assert q2 is not None and q2.bid is None and q2.ask is None and q2.last == Decimal("100.5")


def test_invalid_provider_response_raises_explicit_error() -> None:
    def fetch(url, **kw):
        if url.endswith("/products/BTC-USD"):
            return {"id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False}
        return {"oops": True}
    adapter = CoinbaseExchangeAdapter(_fetch_json=fetch)
    with pytest.raises(ProviderError) as ei:
        adapter.get_latest_quote(QuoteRequest(instrument_id="BTC-USD"))
    assert ei.value.kind in {ProviderErrorKind.INVALID_RESPONSE, ProviderErrorKind.UNKNOWN}


def test_retry_backoff_and_timeout_classification() -> None:
    sleeps = []
    attempts = {"n": 0}
    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ProviderError("timeout", kind=ProviderErrorKind.TIMEOUT, provider="p", retryable=True)
        return "ok"
    res = call_with_reliability(flaky, provider="p", policy=RetryPolicy(max_attempts=3, backoff_base_seconds=0.1, jitter_seconds=0.0), circuit=CircuitBreaker(failure_threshold=5), sleep=sleeps.append)
    assert res == "ok"
    assert attempts["n"] == 3
    assert sleeps == [0.1, 0.2]  # exponential backoff

    # non-retryable does not retry
    attempts2 = {"n": 0}
    def bad():
        attempts2["n"] += 1
        raise ProviderError("bad", kind=ProviderErrorKind.HTTP_4XX, provider="p", retryable=False)
    with pytest.raises(ProviderError):
        call_with_reliability(bad, provider="p", policy=RetryPolicy(max_attempts=5), circuit=CircuitBreaker(failure_threshold=10), sleep=lambda s: None)
    assert attempts2["n"] == 1


def test_circuit_breaker_opens() -> None:
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60)
    pol = RetryPolicy(max_attempts=1)
    def fail():
        raise ProviderError("x", kind=ProviderErrorKind.NETWORK, provider="p", retryable=True)
    for _ in range(2):
        with pytest.raises(ProviderError):
            call_with_reliability(fail, provider="p", policy=pol, circuit=cb, sleep=lambda s: None)
    assert cb.state.value == "open"
    with pytest.raises(ProviderError) as ei:
        call_with_reliability(lambda: "ok", provider="p", policy=pol, circuit=cb, sleep=lambda s: None)
    assert ei.value.kind == ProviderErrorKind.CIRCUIT_OPEN


def test_rate_limiter() -> None:
    rl = RateLimiter(rate_per_second=10, burst=1)
    assert rl.acquire() == 0.0
    wait = rl.acquire()
    assert wait > 0.0


def test_protocol_contracts() -> None:
    adapter = CoinbaseExchangeAdapter(_fetch_json=lambda url, **kw: {})
    assert isinstance(adapter, InstrumentDiscoveryProvider)
    assert isinstance(adapter, HistoricalCandleProvider)
    assert isinstance(adapter, LatestQuoteProvider)
    assert isinstance(adapter, ProviderHealthProvider)


def test_unsupported_timeframe_explicit_error() -> None:
    def fetch(url, **kw):
        if url.endswith("/products/BTC-USD"):
            return {"id":"BTC-USD","base_currency":"BTC","quote_currency":"USD","status":"online","trading_disabled":False}
        return []
    adapter = CoinbaseExchangeAdapter(_fetch_json=fetch)
    with pytest.raises(ProviderError) as ei:
        list(adapter.get_historical_candles(HistoricalCandleRequest(instrument_id="BTC-USD", timeframe="30m")))
    assert "not support timeframe" in str(ei.value)
