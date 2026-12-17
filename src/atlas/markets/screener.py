"""Cross-market technical screener for the ATLAS Elite parity layer.

Scans the instrument registry with composable filters (asset class, price range,
percent change, RSI band, SMA crossover, N-day high/low) and returns a ranked
list of matches. The candle source is injectable so the module is fully testable
offline; the default source reads from the running app's market-data service.
"""
from __future__ import annotations

from collections.abc import Callable

from atlas.models import Candle
from atlas.markets.registry import INSTRUMENTS
from atlas.intelligence import indicators as _ind

CandleGetter = Callable[[str], list[Candle]]


def get_candles(symbol: str) -> list[Candle]:
    """Default candle source: the live market-data service. Returns [] on failure.

    Imported lazily to avoid a circular import at module load time (api imports
    this router which imports this module).
    """
    try:
        from atlas.application.api import app_state  # noqa: WPS433

        ingestion = app_state.market_data.fetch(symbol, timeframe="1h", bars=200, persist=False)
        return list(getattr(ingestion, "candles", None) or [])
    except Exception:  # noqa: BLE001 - fail closed to empty, never crash the API
        return []


def _safe_pct(first: float, last: float) -> float | None:
    if first == 0:
        return None
    return (last - first) / first * 100.0


def _latest(series: list[float | None]) -> float | None:
    for v in reversed(series):
        if v is not None:
            return v
    return None


def screen(
    filters: dict | None = None,
    candle_getter: CandleGetter | None = None,
) -> list[dict]:
    """Run the screener. ``filters`` keys are all optional.

    Returns a list of match dicts (sorted by change_pct desc, then symbol).
    """
    f = filters or {}
    getter = candle_getter or get_candles

    asset_class = f.get("asset_class")
    min_price = f.get("min_price")
    max_price = f.get("max_price")
    min_change = f.get("min_change_pct")
    max_change = f.get("max_change_pct")
    rsi_above = f.get("rsi_above")
    rsi_below = f.get("rsi_below")
    sma_cross_period = f.get("sma_cross_period")
    above_n_high = f.get("above_n_high")
    below_n_low = f.get("below_n_low")
    limit = f.get("limit")

    results: list[dict] = []
    for inst in INSTRUMENTS:
        if asset_class and inst.asset_class != asset_class:
            continue
        candles = getter(inst.id)
        if len(candles) < 2:
            continue
        closes = [float(c.close) for c in candles]
        last_price = closes[-1]
        if min_price is not None and last_price < float(min_price):
            continue
        if max_price is not None and last_price > float(max_price):
            continue
        change_pct = _safe_pct(closes[0], last_price)
        if min_change is not None and (change_pct is None or change_pct < float(min_change)):
            continue
        if max_change is not None and (change_pct is None or change_pct > float(max_change)):
            continue

        # --- technical conditions ---
        conditions: list[str] = []
        if rsi_above is not None or rsi_below is not None:
            rsi_val = _latest(_ind.rsi(closes, 14))
            if rsi_val is not None:
                if rsi_above is not None and rsi_val < float(rsi_above):
                    continue
                if rsi_below is not None and rsi_val > float(rsi_below):
                    continue
                conditions.append("rsi")
        if sma_cross_period is not None:
            period = int(sma_cross_period)
            if len(closes) >= period:
                sma_val = _latest(_ind.sma(closes, period))
                if sma_val is None or last_price <= sma_val:
                    continue
                conditions.append(f"sma{period}_cross")
        if above_n_high is not None:
            n = int(above_n_high)
            if len(closes) >= n:
                window = [float(c.high) for c in candles[-n:]]
                if last_price < max(window):
                    continue
                conditions.append(f"{n}_day_high")
        if below_n_low is not None:
            n = int(below_n_low)
            if len(closes) >= n:
                window = [float(c.low) for c in candles[-n:]]
                if last_price > min(window):
                    continue
                conditions.append(f"{n}_day_low")

        rsi_val = _latest(_ind.rsi(closes, 14))
        results.append(
            {
                "symbol": inst.id,
                "asset_class": inst.asset_class,
                "last_price": last_price,
                "change_pct": change_pct,
                "rsi": rsi_val,
                "conditions": conditions,
            }
        )

    results.sort(
        key=lambda r: (-(r["change_pct"] if r["change_pct"] is not None else -1e9), r["symbol"])
    )
    if limit is not None:
        results = results[: int(limit)]
    return results
