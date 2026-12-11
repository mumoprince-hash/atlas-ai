"""Optional live public-endpoint smoke test for Coinbase adapter.

Skipped by default. Run explicitly with:
  ATLAS_RUN_LIVE_MARKET_SMOKE=1 python -m pytest -q tests/test_m42_coinbase_live_smoke.py
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from atlas.market_data import HistoricalCandleRequest, QuoteRequest
from atlas.market_data.providers import CoinbaseExchangeAdapter

pytestmark = pytest.mark.skipif(
    os.environ.get("ATLAS_RUN_LIVE_MARKET_SMOKE") != "1",
    reason="live market smoke test disabled (set ATLAS_RUN_LIVE_MARKET_SMOKE=1)",
)


def test_live_coinbase_smoke() -> None:
    adapter = CoinbaseExchangeAdapter()
    health = adapter.health()
    assert health.healthy is True

    instruments = list(adapter.list_instruments())
    assert any(i.provider_ids.get("coinbase_exchange") == "BTC-USD" for i in instruments)

    quote = adapter.get_latest_quote(QuoteRequest(instrument_id="BTC-USD"))
    assert quote is not None
    assert quote.last is not None or quote.bid is not None

    end = datetime.now(UTC)
    candles = list(adapter.get_historical_candles(HistoricalCandleRequest(
        instrument_id="BTC-USD", timeframe="1h", start=end - timedelta(hours=5), end=end, limit=5,
    )))
    assert len(candles) > 0
    assert candles[0].provenance.source == "coinbase_exchange"
