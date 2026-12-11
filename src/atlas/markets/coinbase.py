"""Coinbase public exchange adapter (crypto spot OHLCV)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from ..errors import MarketDataError
from ..models import Candle
from ..net import get_json
from ..timeframes import duration_seconds
from .base import MarketAdapter

_GRANULARITY_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3_600,
    "6h": 21_600,
    "1d": 86_400,
}


def parse_coinbase_candles(
    rows: Any,
    *,
    symbol: str,
    timeframe: str,
    bars: int,
) -> list[Candle]:
    """Convert Coinbase's ``[time, low, high, open, close, volume]`` rows."""
    if not isinstance(rows, list):
        raise MarketDataError("Coinbase payload was not a list of candles")

    candles: list[Candle] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        try:
            timestamp, low, high, open_, close, volume = (
                int(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
        except (TypeError, ValueError):
            continue
        candles.append(
            Candle(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=datetime.fromtimestamp(timestamp, tz=UTC),
                open=open_,
                high=high,
                low=low,
                close=close,
                volume=volume,
                source="coinbase",
            )
        )

    candles.sort(key=lambda candle: candle.timestamp)
    if not candles:
        raise MarketDataError(f"Coinbase returned no usable candles for {symbol}")
    return candles[-max(1, bars) :]


class CoinbaseAdapter(MarketAdapter):
    name = "coinbase"

    def __init__(self, *, timeout: float = 20.0, retries: int = 2) -> None:
        self._timeout = timeout
        self._retries = retries

    def supports(self, timeframe: str) -> bool:
        return timeframe in _GRANULARITY_SECONDS

    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        self.require_timeframe(timeframe)
        granularity = _GRANULARITY_SECONDS[timeframe]
        product = quote(symbol.upper(), safe="-")
        url = (
            "https://api.exchange.coinbase.com/products/"
            f"{product}/candles?granularity={granularity}"
        )
        rows = get_json(url, timeout=self._timeout, retries=self._retries)
        return parse_coinbase_candles(
            rows, symbol=symbol, timeframe=timeframe, bars=bars
        )


def seconds_for(timeframe: str) -> int:
    """Expose the provider granularity for callers that need it."""
    return duration_seconds(timeframe)
