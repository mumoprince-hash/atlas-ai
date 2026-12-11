from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from atlas.market_data import (
    AssetClass,
    Candle,
    CandleQuery,
    DataProvenance,
    DataQualityFlag,
    HistoricalCandleRequest,
    InstrumentId,
    InstrumentStatus,
    QuoteRequest,
    QuoteTick,
)
from atlas.market_data.persistence import MarketDataPersistenceService
from atlas.market_data.providers import CoinbaseExchangeAdapter
from atlas.market_data.sqlite_store import (
    MarketDataCorruptionError,
    MarketDataIntegrityError,
    MarketDataSchemaError,
    SQLiteMarketDataStore,
)


def _inst(symbol="BTC/USD", provider_id="BTC-USD") -> InstrumentId:
    base, quote = symbol.split("/")
    return InstrumentId(
        canonical_id=f"CRYPTO:{symbol}:COINBASE",
        symbol=symbol,
        asset_class=AssetClass.CRYPTO,
        base_currency=base,
        quote_currency=quote,
        exchange="coinbase_exchange",
        venue="coinbase_exchange",
        provider_ids={"coinbase_exchange": provider_id},
        status=InstrumentStatus.ACTIVE,
    )


def _prov(source="coinbase_exchange") -> DataProvenance:
    now = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    return DataProvenance(source=source, provider_generated_at=now, received_at=now, validated_at=now, validation_passed=True, quality_flags=(DataQualityFlag.OK,))


def _candle(ts_hour=0, **kw):
    base = {
        "instrument_id": "CRYPTO:BTC/USD:COINBASE",
        "timeframe": "1h",
        "open_time": datetime(2026, 1, 1, ts_hour, 0, tzinfo=UTC),
        "close_time": datetime(2026, 1, 1, ts_hour + 1, 0, tzinfo=UTC),
        "open": Decimal("100.10"),
        "high": Decimal("101.90"),
        "low": Decimal("99.01"),
        "close": Decimal("100.50"),
        "volume": Decimal("12.34567890"),
        "provenance": _prov(),
    }
    base.update(kw)
    return Candle(**base)


def _quote(**kw):
    base = {
        "instrument_id": "CRYPTO:BTC/USD:COINBASE",
        "bid": Decimal("100.00"),
        "ask": Decimal("100.10"),
        "last": Decimal("100.05"),
        "bid_size": None,
        "ask_size": None,
        "last_size": Decimal("0.01"),
        "exchange_timestamp": datetime(2026, 1, 1, 0, 0, 10, tzinfo=UTC),
        "receive_timestamp": datetime(2026, 1, 1, 0, 0, 11, tzinfo=UTC),
        "sequence": 123,
        "provenance": _prov(),
    }
    base.update(kw)
    return QuoteTick(**base)


def test_db_init_migration_and_reopen(tmp_path):
    db = tmp_path / "md" / "market_data.db"
    store = SQLiteMarketDataStore(db)
    assert db.exists()
    assert store.last_migration_report.after_version == 1
    assert store.last_migration_report.applied_versions == (1,)
    # reopen / repeated init
    store2 = SQLiteMarketDataStore(db)
    assert store2.last_migration_report.applied_versions == ()
    assert store2.last_migration_report.before_version == 1
    assert store2.last_migration_report.after_version == 1


def test_migration_unknown_newer_version_fails_safely(tmp_path):
    db = tmp_path / "market_data.db"
    SQLiteMarketDataStore(db)
    # manually bump schema
    import sqlite3
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO schema_version(version, applied_at) VALUES (99, 'x')")
    conn.commit()
    conn.close()
    with pytest.raises(MarketDataSchemaError):
        SQLiteMarketDataStore(db)


def test_instrument_registration_lookup_and_provider_mapping_uniqueness(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    inst = _inst()
    store.register_instrument(inst)
    got = store.get_instrument(inst.canonical_id)
    assert got is not None
    assert got.canonical_id == inst.canonical_id
    assert got.provider_ids["coinbase_exchange"] == "BTC-USD"
    by_provider = store.get_instrument_by_provider("coinbase_exchange", "BTC-USD")
    assert by_provider is not None and by_provider.canonical_id == inst.canonical_id

    # conflicting mapping for same provider product id
    other = InstrumentId(
        canonical_id="CRYPTO:BTC/USDT:COINBASE", symbol="BTC/USDT", asset_class=AssetClass.CRYPTO,
        base_currency="BTC", quote_currency="USDT", exchange="coinbase_exchange", venue="coinbase_exchange",
        provider_ids={"coinbase_exchange": "BTC-USD"}, status=InstrumentStatus.ACTIVE,
    )
    with pytest.raises(MarketDataIntegrityError):
        store.register_instrument(other)


def test_candle_upsert_dedup_ordering_and_range(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    store.register_instrument(_inst())
    c1 = _candle(0)
    c2 = _candle(1)
    c2b = _candle(1, close=Decimal("100.99"))
    r1 = store.upsert_candles([c1, c2])
    assert (r1.inserted, r1.updated, r1.skipped, r1.total) == (2, 0, 0, 2)
    r2 = store.upsert_candles([c1])  # duplicate
    assert (r2.inserted, r2.updated, r2.skipped) == (0, 0, 1)
    r3 = store.upsert_candles([c2b])  # same identity, changed
    assert (r3.inserted, r3.updated, r3.skipped) == (0, 1, 0)

    rows = store.get_candles(CandleQuery("CRYPTO:BTC/USD:COINBASE", "1h", ascending=True))
    assert [r.open_time.hour for r in rows] == [0, 1]
    assert rows[1].close == Decimal("100.99")
    latest = store.latest_candle("CRYPTO:BTC/USD:COINBASE", "1h")
    assert latest is not None and latest.open_time.hour == 1

    # range
    rows2 = store.get_candles(CandleQuery("CRYPTO:BTC/USD:COINBASE", "1h", start=datetime(2026,1,1,1,0,tzinfo=UTC), end=datetime(2026,1,1,1,0,tzinfo=UTC)))
    assert len(rows2) == 1 and rows2[0].open_time.hour == 1


def test_decimal_and_utc_round_trip_preserved(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    store.register_instrument(_inst())
    c = _candle(0, open=Decimal("0.00000001"), high=Decimal("123456789.123456789"), low=Decimal("0.00000001"), close=Decimal("100.00000000"), volume=Decimal("9999999999.99999999"))
    store.upsert_candles([c])
    got = store.latest_candle("CRYPTO:BTC/USD:COINBASE", "1h")
    assert got is not None
    assert got.open == Decimal("0.00000001")
    assert got.high == Decimal("123456789.123456789")
    assert got.volume == Decimal("9999999999.99999999")
    assert got.open_time.tzinfo == UTC
    assert got.provenance.provider_generated_at.tzinfo == UTC


def test_quote_append_latest_range_and_optional_fields(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    store.register_instrument(_inst())
    q1 = _quote(sequence=1, exchange_timestamp=datetime(2026,1,1,0,0,1,tzinfo=UTC), receive_timestamp=datetime(2026,1,1,0,0,2,tzinfo=UTC))
    q2 = _quote(sequence=2, bid=None, ask=None, last=Decimal("101.00"), bid_size=None, ask_size=None, last_size=None, exchange_timestamp=datetime(2026,1,1,0,0,3,tzinfo=UTC), receive_timestamp=datetime(2026,1,1,0,0,4,tzinfo=UTC))
    store.append_quote(q1)
    store.append_quote(q2)
    latest = store.latest_quote("CRYPTO:BTC/USD:COINBASE")
    assert latest is not None
    assert latest.sequence == 2
    assert latest.bid is None and latest.ask is None
    assert latest.last == Decimal("101.00")
    rows = store.get_quotes(instrument_id="CRYPTO:BTC/USD:COINBASE", start=datetime(2026,1,1,0,0,3,tzinfo=UTC), end=datetime(2026,1,1,0,0,3,tzinfo=UTC))
    assert len(rows) == 1 and rows[0].sequence == 2


def test_fk_enforced_and_missing_instrument_fails_closed(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    with pytest.raises(MarketDataIntegrityError):
        store.upsert_candles([_candle(0)])


def test_transaction_rollback_on_failure(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    store.register_instrument(_inst())
    good = _candle(0)
    # force failure: pre-insert good, then attempt batch where second references unregistered instrument.
    store.upsert_candles([good])
    other = _candle(2, instrument_id="CRYPTO:ETH/USD:COINBASE")
    with pytest.raises(MarketDataIntegrityError):
        store.upsert_candles([_candle(1), other])  # should rollback whole batch
    rows = store.get_candles(CandleQuery("CRYPTO:BTC/USD:COINBASE", "1h"))
    assert len(rows) == 1  # hour 1 not inserted


def test_corrupt_record_raises_clear_error(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    store.register_instrument(_inst())
    store.upsert_candles([_candle(0)])
    import sqlite3
    conn = sqlite3.connect(tmp_path / "m.db")
    conn.execute("UPDATE candles SET open='not-a-decimal' WHERE instrument_id='CRYPTO:BTC/USD:COINBASE'")
    conn.commit()
    conn.close()
    with pytest.raises(MarketDataCorruptionError):
        store.get_candles(CandleQuery("CRYPTO:BTC/USD:COINBASE", "1h"))


def test_provider_to_storage_integration_with_mocked_coinbase(tmp_path):
    # mocked provider responses (no network)
    def fetch(url, **kw):
        if url.endswith("/products/BTC-USD") and "candles" not in url and "ticker" not in url:
            return {"id": "BTC-USD", "base_currency": "BTC", "quote_currency": "USD", "status": "online", "trading_disabled": False, "display_name": "BTC/USD"}
        if "candles" in url:
            return [[1704067200, "99.0", "101.0", "100.0", "100.5", "10.0"]]
        if url.endswith("/ticker"):
            return {"ask": "101.0", "bid": "100.0", "price": "100.5", "size": "0.01", "time": "2024-01-01T01:00:00Z", "trade_id": 7}
        raise AssertionError(url)

    adapter = CoinbaseExchangeAdapter(_fetch_json=fetch)
    store = SQLiteMarketDataStore(tmp_path / "market_data.db")
    svc = MarketDataPersistenceService(store)

    inst = adapter.get_instrument("BTC-USD")
    assert inst is not None
    svc.persist_instruments([inst])

    candles = list(adapter.get_historical_candles(HistoricalCandleRequest(instrument_id="BTC-USD", timeframe="1h", start=datetime(2024,1,1,tzinfo=UTC), end=datetime(2024,1,1,2,tzinfo=UTC), limit=10)))
    report = svc.persist_candles(candles, instrument=inst)
    assert report.inserted == 1

    quote = adapter.get_latest_quote(QuoteRequest(instrument_id="BTC-USD"))
    assert quote is not None
    svc.persist_quote(quote, instrument=inst)

    got_c = store.latest_candle(inst.canonical_id, "1h")
    got_q = store.latest_quote(inst.canonical_id)
    assert got_c is not None and got_c.open == Decimal("100.0")
    assert got_q is not None and got_q.last == Decimal("100.5")
    assert got_q.provenance.source == "coinbase_exchange"

def test_persistence_across_reopen_with_data(tmp_path):
    db = tmp_path / "m.db"
    store = SQLiteMarketDataStore(db)
    store.register_instrument(_inst())
    store.upsert_candles([_candle(0), _candle(1)])
    store.append_quote(_quote(sequence=9))
    # reopen
    store2 = SQLiteMarketDataStore(db)
    rows = store2.get_candles(CandleQuery("CRYPTO:BTC/USD:COINBASE", "1h", ascending=True))
    assert len(rows) == 2
    q = store2.latest_quote("CRYPTO:BTC/USD:COINBASE")
    assert q is not None and q.sequence == 9


def test_bounded_limits(tmp_path):
    store = SQLiteMarketDataStore(tmp_path / "m.db")
    store.register_instrument(_inst())
    store.upsert_candles([_candle(0), _candle(1), _candle(2)])
    rows = store.get_candles(CandleQuery("CRYPTO:BTC/USD:COINBASE", "1h", ascending=False, limit=2))
    assert [r.open_time.hour for r in rows] == [2, 1]
