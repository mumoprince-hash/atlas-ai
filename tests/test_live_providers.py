"""Live provider smoke tests.

Skipped by default so the suite stays offline and deterministic. Enable with:

    $env:ATLAS_LIVE="1"; pytest -m live
"""

import os

import pytest

from atlas.markets.coinbase import CoinbaseAdapter
from atlas.markets.yahoo import YahooAdapter

live = pytest.mark.skipif(
    os.getenv("ATLAS_LIVE") != "1",
    reason="set ATLAS_LIVE=1 to run live provider tests",
)


@live
def test_coinbase_returns_recent_btc_candles():
    candles = CoinbaseAdapter(timeout=30, retries=1).fetch("BTC-USD", "1h", 5)
    assert len(candles) == 5
    assert all(c.close > 0 for c in candles)
    assert candles == sorted(candles, key=lambda c: c.timestamp)


@live
def test_yahoo_returns_recent_eurusd_candles():
    candles = YahooAdapter(timeout=30, retries=1).fetch("EURUSD=X", "1d", 5)
    assert len(candles) == 5
    assert all(c.close > 0 for c in candles)
