from datetime import UTC, datetime

import pytest

from atlas.data.storage import CandleStore
from atlas.models import Candle


def candle(day, close):
    return Candle(
        symbol="EUR/USD",
        timeframe="1d",
        timestamp=datetime(2024, 1, day, tzinfo=UTC),
        open=close - 0.1,
        high=close + 0.1,
        low=close - 0.2,
        close=close,
        volume=100.0,
        source="fixture",
        asset_class="forex",
    )


def test_append_then_read_roundtrip(tmp_path):
    store = CandleStore(tmp_path)
    path, added, total = store.append([candle(1, 1.1), candle(2, 1.2)], "forex")
    assert added == 2
    assert total == 2
    assert path == tmp_path / "processed" / "forex" / "EUR_USD_1d.csv"

    loaded = store.read("EUR/USD", "1d", "forex")
    assert [c.close for c in loaded] == [1.1, 1.2]
    assert loaded[0].symbol == "EUR/USD"
    assert loaded[0].asset_class == "forex"


def test_second_append_dedupes_and_updates_timestamp(tmp_path):
    store = CandleStore(tmp_path)
    store.append([candle(1, 1.1), candle(2, 1.2)], "forex")
    _, added, total = store.append([candle(2, 9.9), candle(3, 1.3)], "forex")
    assert added == 1
    assert total == 3
    loaded = store.read("EUR/USD", "1d", "forex")
    assert [c.close for c in loaded] == [1.1, 9.9, 1.3]


def test_read_missing_returns_empty(tmp_path):
    assert CandleStore(tmp_path).read("NOPE", "1d", "forex") == []


def test_append_empty_batch_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        CandleStore(tmp_path).append([], "forex")
