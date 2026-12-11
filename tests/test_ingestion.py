from datetime import UTC, datetime

from atlas.data.ingestion import MarketDataService
from atlas.data.storage import CandleStore
from atlas.errors import MarketDataError
from atlas.markets.base import MarketAdapter
from atlas.models import Candle


class FakeAdapter(MarketAdapter):
    name = "coinbase"

    def __init__(self, fail: bool = False):
        self.fail = fail

    def supports(self, timeframe: str) -> bool:
        return timeframe in ("1h", "1d")

    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        if self.fail:
            raise MarketDataError("provider unavailable")
        return [
            Candle(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=datetime(2024, 1, day, tzinfo=UTC),
                open=100 + day,
                high=101 + day,
                low=99 + day,
                close=100.5 + day,
                volume=10,
                source="fake",
            )
            for day in (1, 2, 3)
        ]


def test_fetch_stamps_canonical_identity_and_persists(tmp_path):
    store = CandleStore(tmp_path)
    service = MarketDataService({"coinbase": FakeAdapter()}, store)

    result = service.fetch("BTC/USD", timeframe="1d", bars=10)

    assert result.ok
    assert result.instrument.id == "BTC/USD"
    assert all(c.symbol == "BTC/USD" for c in result.candles)
    assert all(c.asset_class == "crypto" for c in result.candles)
    assert all(c.source == "fake" for c in result.candles)
    assert result.stored_path is not None
    assert result.stored_path.exists()

    loaded = store.read("BTC/USD", "1d", "crypto")
    assert len(loaded) == 3


def test_no_persist_leaves_storage_empty(tmp_path):
    store = CandleStore(tmp_path)
    service = MarketDataService({"coinbase": FakeAdapter()}, store)
    result = service.fetch("BTC/USD", timeframe="1d", bars=10, persist=False)
    assert result.stored_path is None
    assert store.read("BTC/USD", "1d", "crypto") == []


def test_monitor_captures_provider_failures_without_raising(tmp_path):
    service = MarketDataService(
        {"coinbase": FakeAdapter(fail=True)}, CandleStore(tmp_path)
    )
    results = service.monitor(
        ["BTC/USD", "EUR/USD"], timeframe="1d", bars=5, persist=False
    )
    assert len(results) == 2
    assert results[0].ok is False
    assert "provider unavailable" in (results[0].error or "")
    # EUR/USD needs a yahoo adapter, which is not registered here.
    assert results[1].ok is False
