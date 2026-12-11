import json
from pathlib import Path

import pytest

from atlas.errors import MarketDataError
from atlas.markets.coinbase import parse_coinbase_candles
from atlas.markets.kraken import parse_kraken_ohlc
from atlas.markets.yahoo import parse_yahoo_chart

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_yahoo_parses_sorts_and_drops_null_rows():
    candles = parse_yahoo_chart(
        load("yahoo_eurusd.json"), symbol="EURUSD=X", timeframe="1d", bars=10
    )
    assert [c.timestamp.day for c in candles] == [1, 2, 3]
    assert candles[0].close == 1.09
    assert candles[-1].close == 1.11
    assert all(c.source == "yahoo" for c in candles)
    assert all(c.timeframe == "1d" for c in candles)


def test_yahoo_respects_bar_limit_after_sorting():
    candles = parse_yahoo_chart(
        load("yahoo_eurusd.json"), symbol="EURUSD=X", timeframe="1d", bars=1
    )
    assert len(candles) == 1
    assert candles[0].close == 1.11


def test_coinbase_maps_low_high_open_close_fields():
    rows = load("coinbase_btc.json")
    candles = parse_coinbase_candles(rows, symbol="BTC-USD", timeframe="1d", bars=10)
    assert len(candles) == 3
    assert candles[0].timestamp.timestamp() == 1704067200
    first = candles[0]
    assert (first.low, first.high, first.open, first.close) == (1.0, 1.6, 1.1, 1.5)
    assert candles == sorted(candles, key=lambda c: c.timestamp)


def test_kraken_parses_rows_and_ignores_last_marker():
    candles = parse_kraken_ohlc(
        load("kraken_btc.json"), symbol="XBTUSD", timeframe="1d", bars=10
    )
    assert len(candles) == 2
    assert candles[0].open == 100.0
    assert candles[0].volume == 12.5
    assert candles[-1].close == 110.0


def test_empty_payloads_raise_meaningful_errors():
    with pytest.raises(MarketDataError):
        parse_yahoo_chart(
            {"chart": {"result": [], "error": None}}, symbol="X", timeframe="1d", bars=1
        )
    with pytest.raises(MarketDataError):
        parse_coinbase_candles([], symbol="X", timeframe="1d", bars=1)
    with pytest.raises(MarketDataError):
        parse_kraken_ohlc(
            {"error": ["EQuery:Unknown asset"], "result": {}},
            symbol="X",
            timeframe="1d",
            bars=1,
        )
