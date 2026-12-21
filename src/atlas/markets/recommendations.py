"""Pre-trade recommendation engine across every market with a live data source.

The engine answers exactly one question before any order is allowed: *what, if
anything, should be traded right now, and why?* It runs one deterministic
13-indicator scoring model over every instrument that has a working market-data
provider, converts the score into entry/stop/target levels plus RiskGate
sizing, and returns an explicitly ranked list.

Design rules
------------
- **Real data only.** Instruments without a configured provider are reported in
  ``skipped`` together with the reason. Nothing is synthesized or interpolated.
- **Causal scoring.** :func:`score_at` only reads indicator values at or before
  the evaluation index, so the identical code path can be replayed over history
  (:func:`walk_forward`) to self-vet accuracy in percentages.
- **Read-only.** This module never submits orders. Execution stays behind the
  paper engine and the authoritative RiskGate.

Data sources wired today
------------------------
- ``coinbase`` (hourly public candles) for digital assets
- ``frankfurter`` (ECB daily reference rates) for FX majors
- ``yahoo`` (public daily chart API) for equities, ETFs, indices, metals and
  commodities

Registry instruments that still have no provider (e.g. Kraken-only ``BTC/USDT``)
are reported in ``skipped`` with the reason, never synthesized.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from atlas.intelligence.elite_indicators import compute_indicator
from atlas.markets.registry import INSTRUMENTS
from atlas.models import Candle

CandleGetter = Callable[[str, str, int], list[Candle]]

BARS = 220
MIN_CANDLES = 60
ACTION_THRESHOLD = 0.30
SCAN_TTL_SECONDS = 120.0
MAX_WORKERS = 8
STOP_ATR_MULT = 1.5
TARGET_R_MULTIPLE = 2.0
# Size a hair inside the risk budget: the RiskGate compares the realised loss with
# the per-trade limit, and sizing to the exact boundary gets rejected by float error.
RISK_HEADROOM = 0.995
# Anything smaller than this fraction of equity is dust, not a position: report it
# as blocked instead of proposing an untradeable quantity.
MIN_NOTIONAL_FRACTION = 0.001


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Market:
    """One tradable instrument plus the provider that feeds it."""

    symbol: str
    asset_class: str
    timeframe: str
    provider: str
    horizon_bars: int


CRYPTO_SYMBOLS: tuple[str, ...] = (
    "BTC/USD",
    "ETH/USD",
    "SOL/USD",
    "XRP/USD",
    "ADA/USD",
    "DOGE/USD",
    "LINK/USD",
    "AVAX/USD",
    "LTC/USD",
    "DOT/USD",
    "BCH/USD",
    "XLM/USD",
    "UNI/USD",
    "ATOM/USD",
)

FOREX_SYMBOLS: tuple[str, ...] = (
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "USD/CHF",
    "AUD/USD",
    "USD/CAD",
    "NZD/USD",
)

STOCK_SYMBOLS: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META")
ETF_SYMBOLS: tuple[str, ...] = ("SPY", "QQQ")
INDEX_SYMBOLS: tuple[str, ...] = ("SPX", "NDX")
METAL_SYMBOLS: tuple[str, ...] = ("XAU/USD", "XAG/USD")
COMMODITY_SYMBOLS: tuple[str, ...] = ("WTI", "NATGAS")

UNIVERSE: tuple[Market, ...] = tuple(
    [Market(s, "crypto", "1h", "coinbase", 6) for s in CRYPTO_SYMBOLS]
    + [Market(s, "forex", "1d", "frankfurter", 1) for s in FOREX_SYMBOLS]
    + [Market(s, "stocks", "1d", "yahoo", 1) for s in STOCK_SYMBOLS]
    + [Market(s, "etf", "1d", "yahoo", 1) for s in ETF_SYMBOLS]
    + [Market(s, "indices", "1d", "yahoo", 1) for s in INDEX_SYMBOLS]
    + [Market(s, "metals", "1d", "yahoo", 1) for s in METAL_SYMBOLS]
    + [Market(s, "commodities", "1d", "yahoo", 1) for s in COMMODITY_SYMBOLS]
)

UNIVERSE_BY_SYMBOL: dict[str, Market] = {m.symbol: m for m in UNIVERSE}


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
def _normalize(candle: Any, symbol: str, timeframe: str, source: str, asset_class: str) -> Candle:
    """Normalize provider candles into :class:`atlas.models.Candle`."""
    if hasattr(candle, "open_time") and not hasattr(candle, "timestamp"):
        return Candle(
            symbol=symbol,
            timeframe=str(getattr(candle, "timeframe", timeframe)),
            timestamp=candle.open_time,
            open=float(candle.open),
            high=float(candle.high),
            low=float(candle.low),
            close=float(candle.close),
            volume=float(candle.volume),
            source=source,
            asset_class=asset_class,
        )
    if isinstance(candle, Candle):
        return candle
    raise ValueError(f"unsupported candle type: {type(candle)!r}")


_YAHOO_LOCK = threading.Lock()
_YAHOO_ADAPTER: Any = None


def _yahoo_adapter() -> Any:
    """Shared Yahoo adapter (public chart endpoint, no credentials)."""
    global _YAHOO_ADAPTER
    with _YAHOO_LOCK:
        if _YAHOO_ADAPTER is None:
            from atlas.markets.yahoo import YahooAdapter

            _YAHOO_ADAPTER = YahooAdapter()
        return _YAHOO_ADAPTER


def _yahoo_symbol(symbol: str) -> str:
    """Map an app canonical id (``SPX``) to the provider ticker (``^GSPC``)."""
    from atlas.markets.registry import resolve

    return resolve(symbol).source_symbol


def default_candle_getter(symbol: str, timeframe: str = "1h", bars: int = BARS) -> list[Candle]:
    """Live candle source routed to whichever provider actually serves ``symbol``.

    Raises on failure so the caller can report an honest per-instrument reason
    instead of silently returning an empty series.
    """
    market = UNIVERSE_BY_SYMBOL.get(symbol)
    provider = market.provider if market else None
    # Imported lazily: api.py includes the elite router which imports this module.
    from atlas.application.api import app_state  # noqa: WPS433

    if provider == "yahoo":
        out = _yahoo_adapter().fetch(_yahoo_symbol(symbol), timeframe, bars)
        if not out:
            raise ValueError(f"yahoo returned no candles for {symbol!r}")
        return out
    if provider == "frankfurter":
        raw = app_state.forex_adapter.fetch(symbol, timeframe, bars)
        out = [_normalize(c, symbol, timeframe, "frankfurter", "forex") for c in raw]
    elif provider == "coinbase":
        # The provider speaks Coinbase product ids (BTC-USD); the app uses BTC/USD.
        raw = app_state.coinbase_adapter.fetch(symbol.replace("/", "-"), timeframe, bars)
        out = [_normalize(c, symbol, timeframe, "coinbase", "crypto") for c in raw]
    else:
        raise ValueError(f"no market-data provider configured for {symbol!r}")

    if not out:
        raise ValueError(f"{provider} returned no candles")
    return out


_CACHE_LOCK = threading.Lock()
_FETCH_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"ts": 0.0, "candles": {}, "failures": []}


def _cache_is_fresh() -> bool:
    return bool(_CACHE["candles"]) and (time.monotonic() - float(_CACHE["ts"])) < SCAN_TTL_SECONDS


def _fetch_all(getter: CandleGetter) -> tuple[dict[str, list[Candle]], list[dict]]:
    """Fetch every universe instrument concurrently (no caching)."""
    by_symbol: dict[str, list[Candle]] = {}
    failures: list[dict] = []

    def work(market: Market) -> tuple[str, list[Candle]]:
        return market.symbol, list(getter(market.symbol, market.timeframe, BARS))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(work, m): m for m in UNIVERSE}
        for future in as_completed(futures):
            market = futures[future]
            try:
                symbol, candles = future.result()
            except Exception as exc:  # noqa: BLE001 - per-instrument failure is data
                failures.append(
                    {
                        "symbol": market.symbol,
                        "asset_class": market.asset_class,
                        "provider": market.provider,
                        "reason": f"{type(exc).__name__}: {exc}"[:240],
                    }
                )
                continue
            if not candles:
                failures.append(
                    {
                        "symbol": market.symbol,
                        "asset_class": market.asset_class,
                        "provider": market.provider,
                        "reason": "provider returned no candles",
                    }
                )
                continue
            by_symbol[symbol] = candles
    return by_symbol, failures


def _load_candles(
    *,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
) -> tuple[dict[str, list[Candle]], list[dict]]:
    """Fetch the full universe concurrently. Returns ``(by_symbol, failures)``.

    Live fetches are single-flight: a second caller waits for the first and then
    reuses its result instead of hammering the provider again.
    """
    if candle_getter is not None:
        return _fetch_all(candle_getter)

    if not refresh:
        with _CACHE_LOCK:
            if _cache_is_fresh():
                return dict(_CACHE["candles"]), list(_CACHE["failures"])

    with _FETCH_LOCK:
        if not refresh:
            with _CACHE_LOCK:
                if _cache_is_fresh():
                    return dict(_CACHE["candles"]), list(_CACHE["failures"])
        by_symbol, failures = _fetch_all(default_candle_getter)
        with _CACHE_LOCK:
            _CACHE["ts"] = time.monotonic()
            _CACHE["candles"] = dict(by_symbol)
            _CACHE["failures"] = list(failures)
        return by_symbol, failures


def reset_cache() -> None:
    """Drop the cached scan (used by tests and by the refresh button)."""
    with _CACHE_LOCK:
        _CACHE["ts"] = 0.0
        _CACHE["candles"] = {}
        _CACHE["failures"] = []


def candles_by_symbol(
    symbols: Sequence[str],
    *,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
) -> tuple[dict[str, list[Candle]], list[dict]]:
    """Candles for a set of symbols, reusing the concurrent scan cache when live.

    The prediction ledger needs the same candles the scanner already fetched; going
    back to the network symbol-by-symbol made grading wait tens of seconds.
    """
    wanted = list(dict.fromkeys(symbols))
    if candle_getter is not None:
        out: dict[str, list[Candle]] = {}
        failures: list[dict] = []
        for symbol in wanted:
            market = UNIVERSE_BY_SYMBOL.get(symbol)
            timeframe = market.timeframe if market else "1h"
            try:
                candles = list(candle_getter(symbol, timeframe, BARS))
            except Exception as exc:  # noqa: BLE001 - per-symbol failure is data
                failures.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"[:240]})
                continue
            if candles:
                out[symbol] = candles
            else:
                failures.append({"symbol": symbol, "reason": "provider returned no candles"})
        return out, failures

    by_symbol, failures = _load_candles(refresh=refresh, candle_getter=None)
    out = {s: by_symbol[s] for s in wanted if s in by_symbol}
    failures = [f for f in failures if f["symbol"] in wanted]
    for symbol in wanted:
        if symbol in out:
            continue
        # Symbol outside the scoring universe (legacy rows): fetch it directly.
        market = UNIVERSE_BY_SYMBOL.get(symbol)
        timeframe = market.timeframe if market else "1h"
        try:
            candles = default_candle_getter(symbol, timeframe, BARS)
        except Exception as exc:  # noqa: BLE001
            failures.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"[:240]})
            continue
        if candles:
            out[symbol] = candles
        else:
            failures.append({"symbol": symbol, "reason": "provider returned no candles"})
    return out, failures


def _uncovered_reasons() -> list[dict]:
    """Registry instruments with no configured provider (reported honestly)."""
    out: list[dict] = []
    for inst in INSTRUMENTS:
        if inst.id in UNIVERSE_BY_SYMBOL:
            continue
        out.append(
            {
                "symbol": inst.id,
                "asset_class": inst.asset_class,
                "provider": inst.source,
                "reason": f"no market-data provider configured for '{inst.source}'",
            }
        )
    return out


# ---------------------------------------------------------------------------
# Scoring model
# ---------------------------------------------------------------------------
def _last_value(series: Sequence[float | None], index: int) -> float | None:
    if index < 0 or index >= len(series):
        return None
    return series[index]


def _bundle(candles: Sequence[Candle]) -> dict[str, Any]:
    """Compute every indicator once over the whole series (all causal/aligned)."""
    params = {
        "sma": {"period": 50},
        "ema": {"period": 20},
        "ema_slow": {"period": 50},
        "bollinger": {"period": 20, "deviations": 2.0},
        "rsi": {"period": 14},
        "macd": {"fast": 12, "slow": 26, "signal": 9},
        "atr": {"period": 14},
        "donchian": {"period": 20},
        "stochastic": {"period": 14, "smooth": 3},
        "adx": {"period": 14},
        "ichimoku": {"tenkan": 9, "kijun": 26, "senkou_b": 52},
    }
    bb = compute_indicator("bollinger", candles, params["bollinger"])
    dc = compute_indicator("donchian", candles, params["donchian"])
    st = compute_indicator("stochastic", candles, params["stochastic"])
    dx = compute_indicator("adx", candles, params["adx"])
    ic = compute_indicator("ichimoku", candles, params["ichimoku"])
    volumes = [float(c.volume) for c in candles]
    return {
        "closes": [float(c.close) for c in candles],
        "avg_volume": (sum(volumes) / len(volumes)) if volumes else 0.0,
        "sma50": compute_indicator("sma", candles, params["sma"])["sma"],
        "ema20": compute_indicator("ema", candles, params["ema"])["ema"],
        "ema50": compute_indicator("ema", candles, params["ema_slow"])["ema"],
        "bb_mid": bb["middle"],
        "bb_upper": bb["upper"],
        "bb_lower": bb["lower"],
        "rsi": compute_indicator("rsi", candles, params["rsi"])["rsi"],
        "macd_hist": compute_indicator("macd", candles, params["macd"])["histogram"],
        "atr": compute_indicator("atr", candles, params["atr"])["atr"],
        "dc_upper": dc["upper"],
        "dc_lower": dc["lower"],
        "stoch_k": st["k"],
        "stoch_d": st["d"],
        "adx": dx["adx"],
        "plus_di": dx["plus_di"],
        "minus_di": dx["minus_di"],
        "tenkan": ic["tenkan"],
        "kijun": ic["kijun"],
        "senkou_a": ic["senkou_a"],
        "senkou_b": ic["senkou_b"],
        "obv": compute_indicator("obv", candles, {})["obv"],
        "vwap": compute_indicator("vwap", candles, {})["vwap"],
        "williams_r": compute_indicator("williams_r", candles, {})["williams_r"],
    }


def _clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class Score:
    score: float
    confidence: float
    side: str
    reasons: list[str]
    components: dict[str, float]
    close: float
    atr: float | None


def _components(bundle: dict[str, Any], i: int) -> list[tuple[str, float, float, str | None]]:
    """Directional votes as ``(name, weight, value, reason)`` with ``value`` in [-1, 1].

    Price-distance votes are normalized by ATR so a market that is going nowhere
    produces near-zero votes and the model abstains instead of flipping a coin.
    """
    closes: list[float] = bundle["closes"]
    if i < 0 or i >= len(closes):
        return []
    close = closes[i]
    atr = _last_value(bundle["atr"], i)
    out: list[tuple[str, float, float, str | None]] = []

    def norm(distance: float | None) -> float:
        if distance is None or atr is None or atr <= 0:
            return 0.0
        return _clamp(distance / atr)

    # 1. EMA trend (20 vs 50), magnitude scaled by ATR
    ema20 = _last_value(bundle["ema20"], i)
    ema50 = _last_value(bundle["ema50"], i)
    if ema20 is not None and ema50 is not None:
        value = norm(ema20 - ema50)
        out.append(
            (
                "ema_trend",
                0.18,
                value,
                f"EMA20 {ema20:.6g} {'above' if value > 0 else 'below'} EMA50 {ema50:.6g}",
            )
        )

    # 2. MACD histogram, magnitude scaled by ATR
    hist = _last_value(bundle["macd_hist"], i)
    if hist is not None:
        value = norm(hist)
        out.append(
            (
                "macd",
                0.15,
                value,
                f"MACD histogram {'positive' if value > 0 else 'negative' if value < 0 else 'flat'}",
            )
        )

    # 3. ADX / DI conviction (strength-weighted, neutral below 20)
    adx = _last_value(bundle["adx"], i)
    plus_di = _last_value(bundle["plus_di"], i)
    minus_di = _last_value(bundle["minus_di"], i)
    if adx is not None and plus_di is not None and minus_di is not None:
        if adx < 20.0:
            value = 0.0
            reason = f"ADX {adx:.1f} = no trend, staying neutral"
        else:
            direction = 1.0 if plus_di > minus_di else -1.0
            value = direction * min(1.0, (adx - 15.0) / 15.0)
            reason = f"ADX {adx:.1f} with {'+DI' if direction > 0 else '-DI'} dominant"
        out.append(("adx", 0.15, value, reason))

    # 4. RSI momentum
    rsi = _last_value(bundle["rsi"], i)
    if rsi is not None:
        value = _clamp((rsi - 50.0) / 20.0)
        out.append(("rsi", 0.12, value, f"RSI14 {rsi:.1f}"))

    # 5. Donchian breakout / channel position
    upper = _last_value(bundle["dc_upper"], i - 1)
    lower = _last_value(bundle["dc_lower"], i - 1)
    if upper is not None and lower is not None and upper > lower:
        if close > upper:
            value, reason = 1.0, f"close broke the {upper:.6g} 20-bar high"
        elif close < lower:
            value, reason = -1.0, f"close broke the {lower:.6g} 20-bar low"
        else:
            position = (close - lower) / (upper - lower)
            value = _clamp((position - 0.5) * 0.8)
            reason = f"inside 20-bar channel ({position * 100:.0f}% of range)"
        out.append(("donchian", 0.15, value, reason))

    # 6. VWAP distance, magnitude scaled by ATR
    vwap = _last_value(bundle["vwap"], i)
    if vwap is not None and vwap > 0:
        value = norm(close - vwap)
        out.append(("vwap", 0.10, value, f"price {'above' if value > 0 else 'below'} VWAP {vwap:.6g}"))

    # 7. Ichimoku cloud (distance from cloud mid when outside)
    senkou_a = _last_value(bundle["senkou_a"], i)
    senkou_b = _last_value(bundle["senkou_b"], i)
    if senkou_a is not None and senkou_b is not None:
        top, bottom = max(senkou_a, senkou_b), min(senkou_a, senkou_b)
        mid_cloud = (top + bottom) / 2.0
        if bottom <= close <= top:
            out.append(("ichimoku", 0.10, 0.0, "price inside the Ichimoku cloud"))
        else:
            value = norm(close - mid_cloud)
            if abs(close - mid_cloud) < (atr or 0.0):
                value = 0.5 if value > 0 else -0.5
            out.append(
                (
                    "ichimoku",
                    0.10,
                    value,
                    f"price {'above' if value > 0 else 'below'} the Ichimoku cloud",
                )
            )

    # 8. OBV slope over 10 bars (ignores noise below one average bar of volume)
    obv_now = _last_value(bundle["obv"], i)
    obv_prev = _last_value(bundle["obv"], i - 10)
    if obv_now is not None and obv_prev is not None:
        diff = obv_now - obv_prev
        threshold = float(bundle["avg_volume"])
        if abs(diff) > threshold:
            value = 1.0 if diff > 0 else -1.0
            reason = f"OBV {'accumulating' if value > 0 else 'distributing'} over 10 bars"
        else:
            value, reason = 0.0, "OBV flat over 10 bars"
        out.append(("obv", 0.10, value, reason))

    # 9. 5-bar momentum
    prev = _last_value(closes, i - 5)
    if prev is not None and prev > 0:
        change = (close - prev) / prev
        value = _clamp(change * 50.0)
        out.append(("momentum", 0.08, value, f"5-bar change {change * 100:+.2f}%"))

    # 10. Stochastic %K/%D cross (deadband to avoid noise flips)
    k = _last_value(bundle["stoch_k"], i)
    d = _last_value(bundle["stoch_d"], i)
    if k is not None and d is not None:
        if abs(k - d) <= 2.0:
            value, reason = 0.0, f"Stochastic %K {k:.1f} flat against %D {d:.1f}"
        else:
            value = 1.0 if k > d else -1.0
            reason = f"Stochastic %K {k:.1f} {'above' if value > 0 else 'below'} %D {d:.1f}"
        out.append(("stochastic", 0.08, value, reason))

    # 11. Bollinger stretch (mean-reversion against extension)
    mid = _last_value(bundle["bb_mid"], i)
    b_up = _last_value(bundle["bb_upper"], i)
    b_lo = _last_value(bundle["bb_lower"], i)
    if mid is not None and b_up is not None and b_lo is not None and b_up > b_lo:
        pct_b = (close - b_lo) / (b_up - b_lo)
        if pct_b > 1.0:
            value, reason = -0.6, "price stretched above the upper Bollinger band"
        elif pct_b < 0.0:
            value, reason = 0.6, "price stretched below the lower Bollinger band"
        else:
            value = _clamp((0.5 - pct_b) * 1.2)
            reason = f"Bollinger %B {pct_b:.2f}"
        out.append(("bollinger", 0.08, value, reason))

    # 12. Williams %R exhaustion
    wr = _last_value(bundle["williams_r"], i)
    if wr is not None:
        value = _clamp(-(wr + 50.0) / 50.0)
        out.append(("williams_r", 0.05, value, f"Williams %R {wr:.1f}"))

    # 13. SMA50 regime filter, magnitude scaled by ATR
    sma50 = _last_value(bundle["sma50"], i)
    if sma50 is not None and sma50 > 0:
        value = norm(close - sma50)
        out.append(("regime", 0.10, value, f"price {'above' if value > 0 else 'below'} SMA50"))
    return out


def score_at(bundle: dict[str, Any], index: int) -> Score:
    """Score a single bar. Only reads values at or before ``index`` (causal)."""
    components = _components(bundle, index)
    total_weight = sum(w for _, w, _, _ in components)
    raw = sum(w * v for _, w, v, _ in components) / total_weight if total_weight else 0.0
    score = _clamp(raw)
    close = bundle["closes"][index]
    atr = _last_value(bundle["atr"], index)
    if score >= ACTION_THRESHOLD:
        side = "long"
    elif score <= -ACTION_THRESHOLD:
        side = "short"
    else:
        side = "no_trade"
    reasons = [r for _, _, v, r in components if r and abs(v) >= 0.5]
    return Score(
        score=round(score, 4),
        confidence=round(abs(score), 4),
        side=side,
        reasons=reasons,
        components={name: round(value, 4) for name, _, value, _ in components},
        close=float(close),
        atr=float(atr) if atr is not None else None,
    )


def score_series(candles: Sequence[Candle]) -> Score:
    """Score the most recent bar of ``candles``."""
    if not candles:
        raise ValueError("no candles to score")
    return score_at(_bundle(candles), len(candles) - 1)


# ---------------------------------------------------------------------------
# Levels + sizing
# ---------------------------------------------------------------------------
def build_levels(close: float, atr: float | None, side: str) -> dict[str, float] | None:
    """Entry/stop/target from ATR; ``None`` when a valid stop cannot be built."""
    if side == "no_trade" or atr is None or atr <= 0 or close <= 0:
        return None
    direction = 1.0 if side == "long" else -1.0
    stop = close - direction * STOP_ATR_MULT * atr
    target = close + direction * STOP_ATR_MULT * atr * TARGET_R_MULTIPLE
    if stop <= 0 or target <= 0:
        return None
    risk = abs(close - stop)
    reward = abs(target - close)
    if risk <= 0:
        return None
    return {
        "entry": round(close, 8),
        "stop": round(stop, 8),
        "target": round(target, 8),
        "risk_per_unit": round(risk, 8),
        "reward_per_unit": round(reward, 8),
        "rr": round(reward / risk, 3),
    }


def size_position(
    *,
    equity: float,
    risk_pct: float,
    entry: float,
    stop: float,
    max_notional: float | None = None,
) -> dict[str, Any]:
    """RiskGate-compatible sizing: risk a fixed fraction of equity per trade.

    The risk budget carries a small headroom (:data:`RISK_HEADROOM`) so the resulting
    order always sits strictly inside the RiskGate per-trade limit. ``max_notional``
    caps the position by the account's available cash, which is what the paper engine
    actually enforces.
    """
    risk_amount = max(0.0, float(equity) * float(risk_pct) * RISK_HEADROOM)
    distance = abs(float(entry) - float(stop))
    cash_cap = equity if max_notional is None else min(equity, max(0.0, float(max_notional)))
    min_notional = max(1.0, float(equity) * MIN_NOTIONAL_FRACTION)
    if distance <= 0 or entry <= 0 or cash_cap <= 0:
        return {
            "risk_amount": round(risk_amount, 2),
            "quantity": 0.0,
            "notional": 0.0,
            "actual_risk": 0.0,
            "capped_by_cash": cash_cap <= 0,
            "blocked_reason": (
                f"no spendable cash (free balance {max(0.0, cash_cap):,.2f})"
                if cash_cap <= 0
                else None
            ),
        }
    quantity = risk_amount / distance
    notional = quantity * entry
    capped = False
    if notional > cash_cap:
        quantity = cash_cap / entry
        notional = quantity * entry
        capped = True
    if notional < min_notional:
        # A capped order below a cent-scale size is dust, not a trade. Say so
        # instead of submitting an untradeable quantity.
        return {
            "risk_amount": round(risk_amount, 2),
            "quantity": 0.0,
            "notional": 0.0,
            "actual_risk": 0.0,
            "capped_by_cash": True,
            "blocked_reason": (
                f"only {max(0.0, cash_cap):,.2f} of spendable cash is free; "
                f"a tradable size needs at least {min_notional:,.2f} — close or reduce "
                "an open position to free capital"
            ),
        }
    return {
        "risk_amount": round(risk_amount, 2),
        "quantity": round(quantity, 8),
        "notional": round(notional, 2),
        "actual_risk": round(quantity * distance, 2),
        "capped_by_cash": capped,
        "blocked_reason": None,
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def _analyze(market: Market, candles: Sequence[Candle]) -> dict[str, Any]:
    if len(candles) < MIN_CANDLES:
        raise ValueError(f"only {len(candles)} candles (need {MIN_CANDLES})")
    bundle = _bundle(candles)
    index = len(candles) - 1
    score = score_at(bundle, index)
    levels = build_levels(score.close, score.atr, score.side)
    if score.side != "no_trade" and levels is None:
        raise ValueError("cannot build ATR-based stop/target for this series")
    first_close = bundle["closes"][0]
    change_pct = (score.close - first_close) / first_close * 100.0 if first_close else None
    last = candles[-1]
    return {
        "symbol": market.symbol,
        "asset_class": market.asset_class,
        "timeframe": market.timeframe,
        "provider": market.provider,
        "side": score.side,
        "actionable": score.side != "no_trade",
        "score": score.score,
        "confidence": score.confidence,
        "confidence_pct": round(score.confidence * 100.0, 2),
        "last_price": score.close,
        "atr": score.atr,
        "change_pct": round(change_pct, 4) if change_pct is not None else None,
        "reasons": score.reasons,
        "components": score.components,
        "levels": levels,
        "horizon_bars": market.horizon_bars,
        "decision_candle_timestamp": last.timestamp.isoformat(),
        "decision_bar_index": index,
        "candles": len(candles),
        "data_source": last.source,
    }


def scan_markets(
    *,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
) -> dict[str, Any]:
    """Score every instrument in the universe. Never raises for a dead provider."""
    by_symbol, failures = _load_candles(refresh=refresh, candle_getter=candle_getter)
    items: list[dict] = []
    skipped: list[dict] = list(failures)
    for market in UNIVERSE:
        candles = by_symbol.get(market.symbol)
        if not candles:
            continue
        try:
            items.append(_analyze(market, candles))
        except Exception as exc:  # noqa: BLE001 - per-instrument failure is data
            skipped.append(
                {
                    "symbol": market.symbol,
                    "asset_class": market.asset_class,
                    "provider": market.provider,
                    "reason": f"{type(exc).__name__}: {exc}"[:240],
                }
            )
    skipped.extend(_uncovered_reasons())
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "live": candle_getter is None,
        "universe_size": len(UNIVERSE),
        "scanned": len(items),
        "items": items,
        "skipped": sorted(skipped, key=lambda s: s["symbol"]),
        "providers": sorted({m.provider for m in UNIVERSE}),
    }


def recommend(
    *,
    asset_class: str | None = None,
    limit: int = 20,
    equity: float = 10_000.0,
    risk_pct: float = 0.005,
    max_notional: float | None = None,
    refresh: bool = False,
    include_no_trade: bool = False,
    candle_getter: CandleGetter | None = None,
) -> dict[str, Any]:
    """Ranked pre-trade ideas plus the exact sizing a RiskGate-approved order would use."""
    scan = scan_markets(refresh=refresh, candle_getter=candle_getter)
    items = scan["items"]
    if asset_class:
        items = [i for i in items if i["asset_class"] == asset_class]
    if not include_no_trade:
        items = [i for i in items if i["actionable"]]
    items = sorted(items, key=lambda i: (-i["confidence"], i["symbol"]))[: max(0, int(limit))]

    out: list[dict] = []
    for item in items:
        entry = dict(item)
        levels = entry.get("levels")
        if levels:
            entry["sizing"] = size_position(
                equity=equity,
                risk_pct=risk_pct,
                entry=levels["entry"],
                stop=levels["stop"],
                max_notional=max_notional,
            )
        else:
            entry["sizing"] = None
        out.append(entry)

    return {
        "generated_at": scan["generated_at"],
        "live": scan["live"],
        "universe_size": scan["universe_size"],
        "scanned": scan["scanned"],
        "count": len(out),
        "actionable_count": sum(1 for i in scan["items"] if i["actionable"]),
        "providers": scan["providers"],
        "equity": equity,
        "risk_pct": risk_pct,
        "max_notional": max_notional,
        "recommendations": out,
        "skipped": scan["skipped"],
        "no_trade": [
            {"symbol": i["symbol"], "score": i["score"], "reason": "score inside the neutral band"}
            for i in scan["items"]
            if not i["actionable"] and (not asset_class or i["asset_class"] == asset_class)
        ],
    }


def market_for(symbol: str) -> Market | None:
    return UNIVERSE_BY_SYMBOL.get(symbol)


# ---------------------------------------------------------------------------
# Self-vet: walk-forward replay of the same model over history
# ---------------------------------------------------------------------------
def walk_forward(
    market: Market,
    candles: Sequence[Candle],
    *,
    samples: int = 40,
) -> dict[str, Any]:
    """Replay the scoring model bar-by-bar and grade every call against what followed.

    The indicator series are computed once over the full window (all indicators in
    this codebase are causal), then :func:`score_at` is evaluated at each historic
    index using only values at or before that index.
    """
    horizon = market.horizon_bars
    n = len(candles)
    base = {
        "symbol": market.symbol,
        "asset_class": market.asset_class,
        "timeframe": market.timeframe,
        "horizon_bars": horizon,
        "samples": 0,
        "correct": 0,
        "accuracy_pct": None,
        "avg_return_pct": None,
        "avg_return_when_correct_pct": None,
        "avg_return_when_wrong_pct": None,
        "long": {"samples": 0, "correct": 0},
        "short": {"samples": 0, "correct": 0},
        "rows": [],
    }
    if n < MIN_CANDLES + horizon + 1:
        base["reason"] = f"series too short ({n} candles)"
        return base

    bundle = _bundle(candles)
    closes: list[float] = bundle["closes"]
    last_index = n - 1 - horizon
    start_index = max(MIN_CANDLES - 1, last_index - samples + 1)

    rows: list[dict] = []
    for i in range(start_index, last_index + 1):
        score = score_at(bundle, i)
        if score.side == "no_trade":
            continue
        entry = closes[i]
        exit_price = closes[i + horizon]
        if entry <= 0:
            continue
        move = (exit_price - entry) / entry
        correct = move > 0 if score.side == "long" else move < 0
        # Side-adjusted return: what a trade in the predicted direction would earn.
        trade_return = move if score.side == "long" else -move
        rows.append(
            {
                "evaluated_at": candles[i].timestamp.isoformat(),
                "side": score.side,
                "confidence": score.confidence,
                "entry": entry,
                "exit": exit_price,
                "return_pct": round(trade_return * 100.0, 4),
                "correct": correct,
            }
        )

    if not rows:
        base["reason"] = "model stayed neutral for every bar in the window"
        return base

    correct = sum(1 for r in rows if r["correct"])
    returns = [r["return_pct"] for r in rows]
    wins = [r["return_pct"] for r in rows if r["correct"]]
    losses = [r["return_pct"] for r in rows if not r["correct"]]
    long_rows = [r for r in rows if r["side"] == "long"]
    short_rows = [r for r in rows if r["side"] == "short"]
    base.update(
        {
            "samples": len(rows),
            "correct": correct,
            "accuracy_pct": round(correct / len(rows) * 100.0, 2),
            "avg_return_pct": round(sum(returns) / len(returns), 4),
            "avg_return_when_correct_pct": round(sum(wins) / len(wins), 4) if wins else None,
            "avg_return_when_wrong_pct": round(sum(losses) / len(losses), 4) if losses else None,
            "long": {"samples": len(long_rows), "correct": sum(1 for r in long_rows if r["correct"])},
            "short": {"samples": len(short_rows), "correct": sum(1 for r in short_rows if r["correct"])},
            "rows": rows,
        }
    )
    return base


def self_vet(
    *,
    samples: int = 40,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
) -> dict[str, Any]:
    """Walk-forward accuracy for the whole universe, aggregated in percentages."""
    by_symbol, failures = _load_candles(refresh=refresh, candle_getter=candle_getter)
    per_instrument: list[dict] = []
    for market in UNIVERSE:
        candles = by_symbol.get(market.symbol)
        if not candles:
            continue
        per_instrument.append(walk_forward(market, candles, samples=samples))

    graded = [r for r in per_instrument if r["samples"] > 0]
    total = sum(r["samples"] for r in graded)
    correct = sum(r["correct"] for r in graded)
    returns = [row["return_pct"] for r in graded for row in r["rows"]]
    high: list[dict] = []
    mid: list[dict] = []
    for r in graded:
        for row in r["rows"]:
            (high if row["confidence"] >= 0.5 else mid).append(row)

    def band(rows: list[dict]) -> dict[str, Any]:
        if not rows:
            return {"samples": 0, "correct": 0, "accuracy_pct": None, "avg_return_pct": None}
        wins = sum(1 for r in rows if r["correct"])
        return {
            "samples": len(rows),
            "correct": wins,
            "accuracy_pct": round(wins / len(rows) * 100.0, 2),
            "avg_return_pct": round(sum(r["return_pct"] for r in rows) / len(rows), 4),
        }

    high_band = band(high)
    mid_band = band(mid)
    edge = None
    if high_band["accuracy_pct"] is not None and mid_band["accuracy_pct"] is not None:
        edge = round(high_band["accuracy_pct"] - mid_band["accuracy_pct"], 2)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "window_bars": samples,
        "universe_size": len(UNIVERSE),
        "evaluated_instruments": len(graded),
        "overall": {
            "samples": total,
            "correct": correct,
            "wrong": total - correct,
            "accuracy_pct": round(correct / total * 100.0, 2) if total else None,
            "avg_return_pct": round(sum(returns) / len(returns), 4) if returns else None,
        },
        "by_confidence": [
            {"band": "high (>= 0.50)", **high_band},
            {"band": "medium (0.30 - 0.50)", **mid_band},
            {
                "band": "high-vs-medium edge",
                "samples": None,
                "correct": None,
                "accuracy_pct": edge,
                "avg_return_pct": None,
            },
        ],
        "by_instrument": [
            {
                "symbol": r["symbol"],
                "asset_class": r["asset_class"],
                "samples": r["samples"],
                "correct": r["correct"],
                "accuracy_pct": r["accuracy_pct"],
                "avg_return_pct": r["avg_return_pct"],
                "long": r["long"],
                "short": r["short"],
            }
            for r in sorted(graded, key=lambda r: (-(r["accuracy_pct"] or 0.0), r["symbol"]))
        ],
        "skipped": sorted(failures + _uncovered_reasons(), key=lambda s: s["symbol"]),
    }
