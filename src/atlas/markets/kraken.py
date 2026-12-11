"""Kraken public exchange adapter (crypto spot OHLCV)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from ..errors import MarketDataError
from ..models import Candle
from ..net import get_json
from .base import MarketAdapter

# canonical timeframe -> Kraken interval in minutes
_INTERVAL_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1_440,
    "1w": 10_080,
}


def parse_kraken_ohlc(
    payload: Any,
    *,
    symbol: str,
    timeframe: str,
    bars: int,
) -> list[Candle]:
    """Convert a Kraken OHLC payload into canonical candles.

    Kraken rows are ``[time, open, high, low, close, vwap, volume, count]``.
    """
    if not isinstance(payload, dict):
        raise MarketDataError("Kraken payload was not an object")
    errors = payload.get("error") or []
    if errors:
        raise MarketDataError(f"Kraken error: {errors}")

    result = payload.get("result") or {}
    rows: Any = None
    for key, value in result.items():
        if key == "last":
            continue
        if isinstance(value, list):
            rows = value
            break
    if rows is None:
        raise MarketDataError(f"Kraken returned no OHLC rows for {symbol}")

    candles: list[Candle] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            continue
        try:
            timestamp = int(row[0])
            open_, high, low, close = (
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
            )
            volume = float(row[6])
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
                source="kraken",
            )
        )

    candles.sort(key=lambda candle: candle.timestamp)
    if not candles:
        raise MarketDataError(f"Kraken returned no usable candles for {symbol}")
    return candles[-max(1, bars) :]


class KrakenAdapter(MarketAdapter):
    name = "kraken"

    def __init__(self, *, timeout: float = 20.0, retries: int = 2) -> None:
        self._timeout = timeout
        self._retries = retries

    def supports(self, timeframe: str) -> bool:
        return timeframe in _INTERVAL_MINUTES

    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        self.require_timeframe(timeframe)
        interval = _INTERVAL_MINUTES[timeframe]
        pair = quote(symbol, safe="")
        url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={interval}"
        payload = get_json(url, timeout=self._timeout, retries=self._retries)
        return parse_kraken_ohlc(payload, symbol=symbol, timeframe=timeframe, bars=bars)
