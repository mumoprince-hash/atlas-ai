"""Provider-routed market catalog for the Observatory API.

``/market/instruments``, ``/market/overview`` and ``/market/candles`` used to be
Coinbase-only, while the Trade Ideas page already scanned seven asset classes.
This module closes that gap: every instrument in :mod:`atlas.markets.registry`
is served through the public provider that actually carries it, and the
endpoints report the provider they used instead of pretending everything is
crypto.

Design rules
------------
- **Route, don't invent.** An instrument is served by exactly one provider. If
  that provider cannot answer, the endpoint returns an error; no synthetic
  price is ever produced.
- **Second-resolution fields are honest.** Only Coinbase exposes a live book,
  so ``bid``/``ask`` stay ``None`` outside crypto. Daily providers report
  ``delayed`` freshness instead of pretending to be live.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from typing import Any

from atlas.errors import AtlasError
from atlas.markets.registry import INSTRUMENTS, Instrument, resolve
from atlas.models import Candle

# Timeframes each provider can actually serve. Keeping this explicit lets the
# API reject an impossible request with 400 instead of a provider 500.
PROVIDER_TIMEFRAMES: dict[str, tuple[str, ...]] = {
    "coinbase": ("1m", "5m", "15m", "1h", "6h", "1d"),
    "frankfurter": ("1d",),
    "yahoo": ("1m", "5m", "15m", "30m", "1h", "1d", "1w"),
}

# The timeframe used when the caller asks for an "overview" of the instrument.
NATIVE_TIMEFRAME: dict[str, str] = {
    "coinbase": "1h",
    "frankfurter": "1d",
    "yahoo": "1d",
}

# Bars fetched to build one overview: enough for a 24h window on hourly bars,
# and a couple of sessions on daily bars.
_OVERVIEW_BARS = {"coinbase": 30, "frankfurter": 40, "yahoo": 40}

_YAHOO_LOCK = threading.Lock()
_YAHOO: Any = None


def _yahoo() -> Any:
    """Shared Yahoo adapter (public chart endpoint, no credentials)."""
    global _YAHOO
    with _YAHOO_LOCK:
        if _YAHOO is None:
            from atlas.markets.yahoo import YahooAdapter

            _YAHOO = YahooAdapter()
        return _YAHOO


def _state() -> Any:
    # Imported lazily: api.py imports this module through the route handlers.
    from atlas.application.api import app_state

    return app_state


def resolve_instrument(identifier: str) -> Instrument | None:
    """Resolve any registry alias, or ``None`` when it is not in the catalog."""
    try:
        return resolve(identifier)
    except AtlasError:
        return None


def supports_timeframe(provider: str, timeframe: str) -> bool:
    return timeframe in PROVIDER_TIMEFRAMES.get(provider, ())


def describe(instrument: Instrument) -> dict[str, Any]:
    """Catalog row for ``/market/instruments``."""
    base, _, quote = instrument.id.partition("/")
    return {
        "canonical_id": instrument.id,
        "symbol": instrument.id,
        "asset_class": instrument.asset_class,
        "base_currency": base or None,
        "quote_currency": quote or None,
        "exchange": instrument.source,
        "venue": instrument.source,
        "status": "active",
        "description": instrument.description or instrument.id,
        "provider_ids": {instrument.source: instrument.source_symbol},
    }


def catalog() -> list[dict[str, Any]]:
    """Every instrument ATLAS can observe, across all asset classes."""
    return [describe(instrument) for instrument in INSTRUMENTS]


def _canonical(raw: Any, instrument: Instrument, timeframe: str) -> Candle:
    """Normalize provider candles into :class:`atlas.models.Candle`."""
    if isinstance(raw, Candle):
        return raw
    timestamp = getattr(raw, "open_time", None) or getattr(raw, "timestamp", None)
    if timestamp is None:
        raise ValueError(f"provider candle without timestamp: {type(raw)!r}")
    return Candle(
        symbol=instrument.id,
        timeframe=str(getattr(raw, "timeframe", timeframe)),
        timestamp=timestamp,
        open=float(raw.open),
        high=float(raw.high),
        low=float(raw.low),
        close=float(raw.close),
        volume=float(getattr(raw, "volume", 0.0) or 0.0),
        source=instrument.source,
        asset_class=instrument.asset_class,
    )


def fetch_candles(instrument: Instrument, timeframe: str, bars: int) -> list[Candle]:
    """Fetch candles from the instrument's provider, in ascending time order."""
    if not supports_timeframe(instrument.source, timeframe):
        raise ValueError(
            f"{instrument.source} does not serve timeframe {timeframe!r}; "
            f"supported={list(PROVIDER_TIMEFRAMES.get(instrument.source, ()))}"
        )

    state = _state()
    if instrument.source == "coinbase":
        raw = state.coinbase_adapter.fetch(instrument.source_symbol, timeframe, bars)
    elif instrument.source == "frankfurter":
        raw = state.forex_adapter.fetch(instrument.id, timeframe, bars)
    elif instrument.source == "yahoo":
        raw = _yahoo().fetch(instrument.source_symbol, timeframe, bars)
    else:
        raise ValueError(f"no market-data provider wired for {instrument.source!r}")

    candles = [_canonical(item, instrument, timeframe) for item in raw]
    candles.sort(key=lambda candle: candle.timestamp)
    if not candles:
        raise ValueError(f"{instrument.source} returned no candles for {instrument.id}")
    return candles


def _freshness(age_seconds: float) -> str:
    if age_seconds <= 60:
        return "live"
    if age_seconds <= 300:
        return "stale"
    # Daily providers (and a quiet hourly market) land here on purpose: the
    # price is real, it just is not a streaming tick.
    return "delayed"


def snapshot(instrument: Instrument) -> dict[str, Any]:
    """Overview built from the provider's own candles.

    Used for every non-crypto asset class, and as the honest fallback when the
    Coinbase ticker is unavailable. Change/high/low/volume describe the most
    recent window the provider actually publishes: 24 hourly bars for crypto,
    the last session for daily providers.
    """
    provider = instrument.source
    timeframe = NATIVE_TIMEFRAME.get(provider, "1d")
    candles = fetch_candles(instrument, timeframe, _OVERVIEW_BARS.get(provider, 30))
    last = candles[-1]

    if timeframe.endswith("h") or timeframe.endswith("m"):
        window_start = last.timestamp - timedelta(hours=24)
        window = [c for c in candles if c.timestamp >= window_start]
        reference = window[0].open if window else last.open
    else:
        window = [last]
        reference = candles[-2].close if len(candles) > 1 else last.open

    last_price = last.close
    change = last_price - reference
    change_pct = (change / reference * 100.0) if reference else None
    high = max(c.high for c in window)
    low = min(c.low for c in window)
    volume = sum(c.volume for c in window)

    now = datetime.now(UTC)
    age = (now - last.timestamp).total_seconds()

    return {
        "instrument_id": instrument.id,
        "symbol": instrument.id,
        "last_price": f"{last_price:.10g}",
        "bid": None,
        "ask": None,
        "change_24h": f"{change:.10g}",
        "change_24h_pct": None if change_pct is None else f"{change_pct:.6g}",
        "high_24h": f"{high:.10g}",
        "low_24h": f"{low:.10g}",
        "volume_24h": f"{volume:.10g}",
        "source": provider,
        "last_update": last.timestamp.isoformat(),
        "data_freshness": _freshness(age),
        "quality_flags": [],
    }
