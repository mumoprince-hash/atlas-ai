"""Yahoo Finance chart adapter.

Covers forex, metals, commodities, indices, ETFs and US equities through a
single public endpoint. No API key or account is required.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from ..errors import MarketDataError
from ..models import Candle
from ..net import get_json
from ..timeframes import duration_seconds
from .base import MarketAdapter

# canonical timeframe -> Yahoo interval
_INTERVALS = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "60m",
    "1d": "1d",
    "1w": "1wk",
}

# range name -> approximate seconds, smallest first
_RANGES = (
    ("1d", 86_400),
    ("5d", 432_000),
    ("7d", 604_800),
    ("1mo", 2_678_400),
    ("3mo", 8_035_200),
    ("6mo", 15_811_200),
    ("1y", 31_622_400),
    ("2y", 63_244_800),
    ("5y", 158_112_000),
    ("10y", 316_224_000),
    ("max", 10**12),
)


def _pick_range(timeframe: str, bars: int) -> str:
    needed = duration_seconds(timeframe) * max(1, bars)
    for name, seconds in _RANGES:
        if seconds >= needed:
            return name
    return "max"


def parse_yahoo_chart(
    payload: Any,
    *,
    symbol: str,
    timeframe: str,
    bars: int,
) -> list[Candle]:
    """Convert a Yahoo chart JSON payload into canonical candles."""
    chart = payload.get("chart") if isinstance(payload, dict) else None
    if not isinstance(chart, dict):
        raise MarketDataError("Yahoo payload missing 'chart' object")
    if chart.get("error"):
        raise MarketDataError(f"Yahoo error: {chart['error']}")

    results = chart.get("result") or []
    if not results:
        raise MarketDataError(f"Yahoo returned no result for {symbol}")

    result = results[0]
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators") or {}).get("quote") or [{}]
    quote_block = quotes[0] if quotes else {}

    opens = quote_block.get("open") or []
    highs = quote_block.get("high") or []
    lows = quote_block.get("low") or []
    closes = quote_block.get("close") or []
    volumes = quote_block.get("volume") or []

    candles: list[Candle] = []
    for index, timestamp in enumerate(timestamps):
        try:
            open_, high, low, close = (
                opens[index],
                highs[index],
                lows[index],
                closes[index],
            )
        except IndexError:
            break
        if None in (open_, high, low, close):
            continue
        volume = (
            volumes[index]
            if index < len(volumes) and volumes[index] is not None
            else 0.0
        )
        candles.append(
            Candle(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=datetime.fromtimestamp(int(timestamp), tz=UTC),
                open=float(open_),
                high=float(high),
                low=float(low),
                close=float(close),
                volume=float(volume),
                source="yahoo",
            )
        )

    candles.sort(key=lambda candle: candle.timestamp)
    if not candles:
        raise MarketDataError(f"Yahoo returned no usable candles for {symbol}")
    return candles[-max(1, bars) :]


class YahooAdapter(MarketAdapter):
    name = "yahoo"

    def __init__(self, *, timeout: float = 20.0, retries: int = 2) -> None:
        self._timeout = timeout
        self._retries = retries

    def supports(self, timeframe: str) -> bool:
        return timeframe in _INTERVALS

    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        self.require_timeframe(timeframe)
        interval = _INTERVALS[timeframe]
        yahoo_range = _pick_range(timeframe, bars)
        url = (
            "https://query1.finance.yahoo.com/v8/finance/chart/"
            f"{quote(symbol, safe='')}?interval={interval}&range={yahoo_range}"
        )
        payload = get_json(url, timeout=self._timeout, retries=self._retries)
        return parse_yahoo_chart(payload, symbol=symbol, timeframe=timeframe, bars=bars)
