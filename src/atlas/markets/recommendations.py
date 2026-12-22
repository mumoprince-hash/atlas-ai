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
- **Learned, not hand-weighted.** :func:`score_at` exposes the 13 indicator
  votes; the direction comes from a ridge logistic model fitted on those votes
  by :mod:`atlas.markets.model`. The model only trades when its probability is
  outside the abstain band, which is what the walk-forward numbers measure.
- **Causal scoring.** :func:`score_at` only reads indicator values at or before
  the evaluation index, and :func:`walk_forward` retrains strictly on outcomes
  that resolved before each decision, so the percentage in ``self_vet`` is an
  out-of-sample number, not a backtest of a curve fit to the whole history.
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

import bisect
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from atlas.intelligence.elite_indicators import compute_indicator
from atlas.markets.model import FEATURES, LogisticModel, fit_logistic
from atlas.markets.registry import INSTRUMENTS
from atlas.models import Candle
from atlas.timeframes import duration_seconds

CandleGetter = Callable[[str, str, int], list[Candle]]

BARS = 320
MIN_CANDLES = 60
# Direction comes from a probability, so the live threshold is a probability
# edge: p >= 0.55 is long, p <= 0.45 is short, everything between is an explicit
# no-trade. `score` is (p - 0.5) * 2, which keeps the old [-1, 1] contract.
LONG_PROB = 0.55
SHORT_PROB = 0.45
# Fallback stance (cold start, or a series with nothing to learn): the legacy
# weighted vote only acts beyond this magnitude.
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
# Walk-forward needs enough resolved history to fit; below this the model
# abstains instead of pretending to have an edge.
MODEL_MIN_ROWS = 300
# A class-specific model is only trusted with this many rows: with fewer it
# would memorise a handful of symbols instead of learning the class.
CLASS_MODEL_MIN_ROWS = 1000
# Older rows are down-weighted so the fit follows the current regime.
RECENCY_HALF_LIFE_DAYS = 60.0
# Retraining cadence during the walk-forward replay (rows per fold).
REFIT_STRIDE = 40
# Multi-timeframe confluence: an idea on the primary timeframe only becomes
# actionable when the trend on the confirming (higher) timeframe agrees with it.
# The intent is fewer, better trades - the self-vet endpoint reports the measured
# accuracy delta rather than assuming the filter helps.
CONFIRM_TIMEFRAME: dict[str, str] = {"1h": "1d", "1d": "1w"}
CONFIRM_BARS = 120
# Enforcing the gate is opt-in. It was measured (see ``self_vet``'s ``confluence``
# block) and on the current window requiring higher-timeframe agreement *lowered*
# out-of-sample accuracy, so it ships as a reported signal plus an explicit switch
# rather than as a default rule that quietly destroys the edge.
REQUIRE_CONFLUENCE = False
# Primary bars per confirming bar when the provider cannot serve it natively.
RESAMPLE_RATIO: dict[tuple[str, str], int] = {("1h", "1d"): 24, ("1d", "1w"): 5}
HTF_FAST = 10
HTF_SLOW = 30
HTF_SLOPE_BARS = 5
HTF_MIN_BARS = HTF_SLOW + 1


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


# Captured at import: if ``default_candle_getter`` has been replaced (tests inject
# their own candle source), the scan treats itself as offline and will not reach
# the network for confirming timeframes or write the shared cache.
_CANONICAL_CANDLE_GETTER = default_candle_getter


# ---------------------------------------------------------------------------
# Confirming (higher) timeframe
# ---------------------------------------------------------------------------
def confirm_timeframe(timeframe: str) -> str | None:
    """Higher timeframe that has to agree before ``timeframe`` ideas are actionable."""
    return CONFIRM_TIMEFRAME.get(timeframe)


def _resample(candles: Sequence[Candle], ratio: int, timeframe: str) -> list[Candle]:
    """Aggregate ``ratio`` complete bars into one. The running (partial) group is dropped.

    Dropping the tail is what keeps the confirming series causal: a bar that is
    still forming cannot be used to confirm a decision taken inside it.
    """
    if ratio < 2 or len(candles) < ratio * 2:
        return []
    groups = len(candles) // ratio
    out: list[Candle] = []
    for g in range(groups):
        chunk = candles[g * ratio : (g + 1) * ratio]
        first, last = chunk[0], chunk[-1]
        out.append(
            Candle(
                symbol=first.symbol,
                timeframe=timeframe,
                timestamp=first.timestamp,
                open=float(first.open),
                high=max(float(c.high) for c in chunk),
                low=min(float(c.low) for c in chunk),
                close=float(last.close),
                volume=sum(float(c.volume) for c in chunk),
                source=first.source,
                asset_class=getattr(first, "asset_class", "unknown") or "unknown",
            )
        )
    return out


def _ema_series(values: Sequence[float], period: int) -> list[float]:
    """Causal EMA seeded with an SMA of the first ``period`` values."""
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    seed = sum(values[:period]) / min(period, len(values))
    out = [seed] * len(values)
    for i in range(1, len(values)):
        out[i] = out[i - 1] + alpha * (values[i] - out[i - 1])
    return out


def _frame(series: Sequence[Candle], timeframe: str) -> dict[str, Any] | None:
    """Trend frame for a confirming series (closes + causal EMA pair + close times)."""
    if len(series) < HTF_MIN_BARS:
        return None
    closes = [float(c.close) for c in series]
    span = duration_seconds(timeframe)
    return {
        "timeframe": timeframe,
        "closes": closes,
        "fast": _ema_series(closes, HTF_FAST),
        "slow": _ema_series(closes, HTF_SLOW),
        "close_times": [c.timestamp + timedelta(seconds=span) for c in series],
        "bars": len(closes),
        "source": str(getattr(series[-1], "source", "") or ""),
    }


def _trend_at(frame: dict[str, Any], index: int) -> str:
    """``up`` / ``down`` / ``flat`` from values at or before ``index``."""
    closes: list[float] = frame["closes"]
    if index < HTF_SLOW or index - HTF_SLOPE_BARS < 0:
        return "flat"
    fast = frame["fast"][index]
    slow = frame["slow"][index]
    prev = closes[index - HTF_SLOPE_BARS]
    slope = (closes[index] - prev) / prev if prev > 0 else 0.0
    if fast > slow and slope > 0:
        return "up"
    if fast < slow and slope < 0:
        return "down"
    return "flat"


def _trend_for(frame: dict[str, Any], moment: datetime) -> str | None:
    """Trend known at ``moment`` (only bars that had already closed)."""
    times: list[datetime] = frame["close_times"]
    index = bisect.bisect_right(times, moment) - 1
    if index < HTF_SLOW:
        return None
    return _trend_at(frame, index)


def _confluence_block(frame: dict[str, Any] | None, side: str) -> dict[str, Any]:
    """Compare the primary-timeframe side with the confirming-timeframe trend."""
    if frame is None:
        return {
            "available": False,
            "timeframe": None,
            "trend": None,
            "agrees": None,
            "passed": False,
            "bars": 0,
            "source": None,
            "reason": "confirming timeframe unavailable (not enough higher-timeframe history)",
        }
    # The last bar of a live fetch is often still forming; only closed bars count.
    now = datetime.now(UTC)
    times: list[datetime] = frame["close_times"]
    index = bisect.bisect_right(times, now) - 1
    trend = _trend_at(frame, index) if index >= HTF_SLOW else "flat"
    wants = "up" if side == "long" else "down"
    agrees = trend == wants if side in {"long", "short"} else None
    slope_prev = frame["closes"][max(0, index - HTF_SLOPE_BARS)]
    slope_pct = None
    if slope_prev:
        slope_pct = round((frame["closes"][index] - slope_prev) / slope_prev * 100.0, 3)
    if side == "no_trade":
        reason = "primary timeframe already abstained"
    elif agrees:
        reason = f"{frame['timeframe']} trend {trend} confirms the {side}"
    elif trend == "flat":
        reason = f"{frame['timeframe']} trend is flat - no confirmation for the {side}"
    else:
        reason = f"{frame['timeframe']} trend {trend} contradicts the {side}"
    return {
        "available": True,
        "timeframe": frame["timeframe"],
        "trend": trend,
        "agrees": agrees,
        "passed": bool(agrees),
        "bars": frame["bars"],
        "source": frame["source"] or None,
        "slope_pct": slope_pct,
        "reason": reason,
    }


def _confirm_series(
    market: Market, candles: Sequence[Candle], getter: CandleGetter
) -> list[Candle]:
    """Higher-timeframe candles: provider-native when possible, else resampled.

    The primary getter is reused so a caller that injects its own candle source
    (tests, offline replay) never reaches the network through this path.
    """
    confirm = confirm_timeframe(market.timeframe)
    if confirm is None:
        return []
    try:
        native = getter(market.symbol, confirm, CONFIRM_BARS)
        if native:
            return list(native)
    except Exception:  # noqa: BLE001 - fall back to resampling the primary series
        pass
    ratio = RESAMPLE_RATIO.get((market.timeframe, confirm), 0)
    return _resample(candles, ratio, confirm) if ratio else []


def _load_confirming(
    by_symbol: dict[str, list[Candle]],
    getter: CandleGetter,
    *,
    live: bool,
    refresh: bool = False,
) -> dict[str, tuple[str, list[Candle]]]:
    """Confirming series per symbol, fetched once per scan window.

    ``live=False`` (tests inject their own candles) never writes the shared cache:
    a synthetic series must not outlive the test that produced it.
    """
    if live and not refresh and _CACHE["confirm"]:
        return dict(_CACHE["confirm"])

    out: dict[str, tuple[str, list[Candle]]] = {}

    def work(market: Market) -> tuple[str, str, list[Candle]] | None:
        confirm = confirm_timeframe(market.timeframe)
        candles = by_symbol.get(market.symbol)
        if confirm is None or not candles:
            return None
        series = _confirm_series(market, candles, getter)
        if not series:
            return None
        return market.symbol, confirm, series

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(work, m) for m in UNIVERSE if confirm_timeframe(m.timeframe)]
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception:  # noqa: BLE001 - a missing confirming series is not fatal
                continue
            if result is None:
                continue
            symbol, confirm, series = result
            out[symbol] = (confirm, series)

    if live:
        with _CACHE_LOCK:
            _CACHE["confirm"] = dict(out)
    return out


_CACHE_LOCK = threading.Lock()
_FETCH_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"ts": 0.0, "candles": {}, "failures": [], "confirm": {}}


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
            _CACHE["confirm"] = {}
        return by_symbol, failures


def reset_cache() -> None:
    """Drop the cached scan (used by tests and by the refresh button)."""
    with _CACHE_LOCK:
        _CACHE["ts"] = 0.0
        _CACHE["candles"] = {}
        _CACHE["failures"] = []
        _CACHE["confirm"] = {}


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
    probability: float | None = None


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


def _feature_vector(bundle: dict[str, Any], i: int) -> list[float] | None:
    """Fixed-order feature vector for the fitted model (missing votes = 0 = neutral)."""
    components = _components(bundle, i)
    if not components:
        return None
    values = {name: value for name, _, value, _ in components}
    return [values.get(name, 0.0) for name in FEATURES]


def score_at(bundle: dict[str, Any], index: int, model: LogisticModel | None = None) -> Score:
    """Score a single bar. Only reads values at or before ``index`` (causal).

    With a fitted ``model`` the direction is the model's probability of an up
    move over the horizon; without one it falls back to the transparent
    hand-weighted vote (used by the unit tests and as a cold-start stance).
    """
    components = _components(bundle, index)
    close = bundle["closes"][index]
    atr = _last_value(bundle["atr"], index)
    reasons = [r for _, _, v, r in components if r and abs(v) >= 0.5]

    if model is not None:
        features = _feature_vector(bundle, index)
        probability = model.probability(features) if features is not None else 0.5
        score = _clamp((probability - 0.5) * 2.0)
        if probability >= LONG_PROB:
            side = "long"
        elif probability <= SHORT_PROB:
            side = "short"
        else:
            side = "no_trade"
        return Score(
            score=round(score, 4),
            confidence=round(abs(score), 4),
            side=side,
            reasons=reasons,
            components={name: round(value, 4) for name, _, value, _ in components},
            close=float(close),
            atr=float(atr) if atr is not None else None,
            probability=round(probability, 4),
        )

    total_weight = sum(w for _, w, _, _ in components)
    raw = sum(w * v for _, w, v, _ in components) / total_weight if total_weight else 0.0
    score = _clamp(raw)
    if score >= ACTION_THRESHOLD:
        side = "long"
    elif score <= -ACTION_THRESHOLD:
        side = "short"
    else:
        side = "no_trade"
    return Score(
        score=round(score, 4),
        confidence=round(abs(score), 4),
        side=side,
        reasons=reasons,
        components={name: round(value, 4) for name, _, value, _ in components},
        close=float(close),
        atr=float(atr) if atr is not None else None,
        probability=None,
    )


def score_series(candles: Sequence[Candle], model: LogisticModel | None = None) -> Score:
    """Score the most recent bar of ``candles``."""
    if not candles:
        raise ValueError("no candles to score")
    return score_at(_bundle(candles), len(candles) - 1, model)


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
def _analyze(
    market: Market,
    candles: Sequence[Candle],
    model: LogisticModel | None = None,
    confirming: tuple[str, Sequence[Candle]] | None = None,
    *,
    require_confluence: bool | None = None,
) -> dict[str, Any]:
    if len(candles) < MIN_CANDLES:
        raise ValueError(f"only {len(candles)} candles (need {MIN_CANDLES})")
    bundle = _bundle(candles)
    index = len(candles) - 1
    score = score_at(bundle, index, model)
    levels = build_levels(score.close, score.atr, score.side)
    if score.side != "no_trade" and levels is None:
        raise ValueError("cannot build ATR-based stop/target for this series")
    # Multi-timeframe confluence: always measured, only enforced when asked for.
    enforced = REQUIRE_CONFLUENCE if require_confluence is None else bool(require_confluence)
    frame = None
    if confirming is not None and confirm_timeframe(market.timeframe) is not None:
        frame = _frame(confirming[1], confirming[0])
    confluence = _confluence_block(frame, score.side)
    confluence["enforced"] = enforced
    signal_side = score.side
    actionable = score.side != "no_trade"
    blocked = bool(actionable and enforced and confluence["available"] and not confluence["passed"])
    if blocked:
        actionable = False
    first_close = bundle["closes"][0]
    change_pct = (score.close - first_close) / first_close * 100.0 if first_close else None
    last = candles[-1]
    return {
        "symbol": market.symbol,
        "asset_class": market.asset_class,
        "timeframe": market.timeframe,
        "provider": market.provider,
        "side": score.side,
        "signal_side": signal_side,
        "actionable": actionable,
        "blocked_by_confluence": blocked,
        "confluence": confluence,
        "score": score.score,
        "confidence": score.confidence,
        "confidence_pct": round(score.confidence * 100.0, 2),
        "probability": score.probability,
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


# ---------------------------------------------------------------------------
# Fitted direction model (pooled across instruments)
# ---------------------------------------------------------------------------
def _dataset(
    bundle: dict[str, Any],
    candles: Sequence[Candle],
    market: Market,
) -> list[dict[str, Any]]:
    """Every labelled row in one series: features at ``i``, outcome over the horizon."""
    horizon = market.horizon_bars
    closes: list[float] = bundle["closes"]
    n = len(closes)
    rows: list[dict[str, Any]] = []
    for i in range(MIN_CANDLES - 1, n - horizon):
        features = _feature_vector(bundle, i)
        if features is None:
            continue
        entry = closes[i]
        exit_price = closes[i + horizon]
        if entry <= 0:
            continue
        # Keep the transparent vote alongside the features so the replay still
        # has an honest stance when the fit has nothing to learn from.
        legacy = score_at(bundle, i)
        rows.append(
            {
                "timestamp": candles[i].timestamp,
                "index": i,
                "atr": _last_value(bundle["atr"], i),
                "features": features,
                "label": 1 if exit_price > entry else 0,
                "entry": entry,
                "exit": exit_price,
                "legacy_side": legacy.side,
                "legacy_confidence": legacy.confidence,
            }
        )
    return rows


@dataclass(frozen=True)
class DirectionModels:
    """One pooled model plus per-asset-class models where enough rows exist.

    Crypto, FX and equities do not share dynamics; a class model fits that
    class when it has enough rows to be trustworthy, and the pooled model covers
    everything else so a two-instrument class never gets its own memorised fit.
    """

    pooled: LogisticModel | None
    per_class: dict[str, LogisticModel]

    def for_class(self, asset_class: str) -> LogisticModel | None:
        return self.per_class.get(asset_class) or self.pooled

    @property
    def fitted(self) -> bool:
        return self.pooled is not None or bool(self.per_class)


def _fit_models_from_rows(rows: Sequence[dict[str, Any]], cutoff: datetime) -> DirectionModels:
    """Fit pooled + per-class direction models from labelled rows.

    ``cutoff`` is the decision time being predicted: rows are weighted by how
    recent they are relative to it (half-life :data:`RECENCY_HALF_LIFE_DAYS`).
    """
    if len(rows) < MODEL_MIN_ROWS:
        return DirectionModels(None, {})

    weights = [
        0.5
        ** (
            max(0.0, (cutoff - row["timestamp"]).total_seconds())
            / 86_400.0
            / RECENCY_HALF_LIFE_DAYS
        )
        for row in rows
    ]
    pooled = fit_logistic(
        [row["features"] for row in rows],
        [row["label"] for row in rows],
        weights=weights,
    )

    per_class: dict[str, LogisticModel] = {}
    for asset_class in {row["asset_class"] for row in rows}:
        indices = [i for i, row in enumerate(rows) if row["asset_class"] == asset_class]
        if len(indices) < CLASS_MODEL_MIN_ROWS:
            continue
        model = fit_logistic(
            [rows[i]["features"] for i in indices],
            [rows[i]["label"] for i in indices],
            weights=[weights[i] for i in indices],
        )
        if model is not None:
            per_class[asset_class] = model
    return DirectionModels(pooled, per_class)


def _fit_models(by_symbol: dict[str, list[Candle]]) -> DirectionModels:
    """Fit the direction models on the latest history of every instrument."""
    rows: list[dict[str, Any]] = []
    for market in UNIVERSE:
        candles = by_symbol.get(market.symbol)
        if not candles or len(candles) < MIN_CANDLES + market.horizon_bars + 1:
            continue
        try:
            series = _dataset(_bundle(candles), candles, market)
        except Exception:  # noqa: BLE001 - one bad series must not kill the scan
            continue
        for row in series:
            row["asset_class"] = market.asset_class
        rows.extend(series)
    return _fit_models_from_rows(rows, datetime.now(UTC))


def scan_markets(
    *,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
    require_confluence: bool | None = None,
) -> dict[str, Any]:
    """Score every instrument in the universe. Never raises for a dead provider."""
    by_symbol, failures = _load_candles(refresh=refresh, candle_getter=candle_getter)
    getter = candle_getter or default_candle_getter
    confirming = _load_confirming(
        by_symbol,
        getter,
        live=getter is _CANONICAL_CANDLE_GETTER,
        refresh=refresh,
    )
    models = _fit_models(by_symbol)
    items: list[dict] = []
    skipped: list[dict] = list(failures)
    for market in UNIVERSE:
        candles = by_symbol.get(market.symbol)
        if not candles:
            continue
        try:
            items.append(
                _analyze(
                    market,
                    candles,
                    models.for_class(market.asset_class),
                    confirming.get(market.symbol),
                    require_confluence=require_confluence,
                )
            )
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
        "model": _model_summary(models),
        "confluence": {
            "enabled": True,
            "enforced": bool(REQUIRE_CONFLUENCE if require_confluence is None else require_confluence),
            "rule": ", ".join(f"{k} confirmed by {v}" for k, v in CONFIRM_TIMEFRAME.items()),
            "measured": sum(1 for i in items if (i.get("confluence") or {}).get("available")),
            "blocked": sum(1 for i in items if i.get("blocked_by_confluence")),
        },
        "items": items,
        "skipped": sorted(skipped, key=lambda s: s["symbol"]),
        "providers": sorted({m.provider for m in UNIVERSE}),
    }


def _model_summary(models: DirectionModels) -> dict[str, Any]:
    pooled = models.pooled
    return {
        "fitted": models.fitted,
        "family": "ridge-logistic (per asset class when enough rows)" if models.fitted else None,
        "reason": None if models.fitted else "not enough resolved history to fit the direction model",
        "samples": pooled.samples if pooled else 0,
        "positives": pooled.positives if pooled else 0,
        "coefficients": pooled.coefficients if pooled else None,
        "per_class_models": {
            asset_class: {"samples": model.samples, "positives": model.positives}
            for asset_class, model in sorted(models.per_class.items())
        },
        "long_probability": LONG_PROB,
        "short_probability": SHORT_PROB,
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
    require_confluence: bool | None = None,
) -> dict[str, Any]:
    """Ranked pre-trade ideas plus the exact sizing a RiskGate-approved order would use."""
    scan = scan_markets(
        refresh=refresh, candle_getter=candle_getter, require_confluence=require_confluence
    )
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
        "model": scan["model"],
        "confluence": scan["confluence"],
        "count": len(out),
        "actionable_count": sum(1 for i in scan["items"] if i["actionable"]),
        "filtered_by_confluence": sum(
            1 for i in scan["items"] if i.get("blocked_by_confluence")
        ),
        "providers": scan["providers"],
        "equity": equity,
        "risk_pct": risk_pct,
        "max_notional": max_notional,
        "recommendations": out,
        "skipped": scan["skipped"],
        "no_trade": [
            {
                "symbol": i["symbol"],
                "score": i["score"],
                "reason": (
                    (i.get("confluence") or {}).get("reason")
                    if i.get("blocked_by_confluence")
                    else "score inside the neutral band"
                ),
            }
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
    model: LogisticModel | None = None,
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
        score = score_at(bundle, i, model)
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


def _walk_forward_graded(
    by_symbol: dict[str, list[Candle]],
    *,
    samples: int,
    frames: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Out-of-sample walk-forward over the whole universe.

    For every graded bar the direction model is refitted only on rows whose
    horizon had already resolved *before* that bar's timestamp. Nothing from the
    graded window can therefore reach the weights that grade it.

    When ``frames`` carries confirming-timeframe trend frames, each graded row is
    also tagged with the higher-timeframe trend known at that bar, which is what
    makes the confluence delta measurable instead of assumed.
    """
    frames = frames or {}
    pooled: list[dict[str, Any]] = []
    datasets: dict[str, list[dict[str, Any]]] = {}
    for market in UNIVERSE:
        candles = by_symbol.get(market.symbol)
        if not candles or len(candles) < MIN_CANDLES + market.horizon_bars + 1:
            continue
        try:
            rows = _dataset(_bundle(candles), candles, market)
        except Exception:  # noqa: BLE001 - one bad series must not kill the audit
            continue
        if not rows:
            continue
        horizon_seconds = duration_seconds(market.timeframe) * market.horizon_bars
        for row in rows:
            row["resolved_at"] = row["timestamp"] + timedelta(seconds=horizon_seconds)
            row["symbol"] = market.symbol
            row["asset_class"] = market.asset_class
        datasets[market.symbol] = rows
        pooled.extend(rows)

    test_points: list[dict[str, Any]] = []
    for rows in datasets.values():
        test_points.extend(rows[-samples:])
    test_points.sort(key=lambda row: row["timestamp"])

    graded: list[dict[str, Any]] = []
    folds = 0
    fallback_rows = 0
    last_book = DirectionModels(None, {})
    pooled.sort(key=lambda row: row["resolved_at"])

    for start in range(0, len(test_points), REFIT_STRIDE):
        chunk = test_points[start : start + REFIT_STRIDE]
        cutoff = chunk[0]["timestamp"]
        train = [row for row in pooled if row["resolved_at"] <= cutoff]
        last_book = _fit_models_from_rows(train, cutoff)
        if last_book.fitted:
            folds += 1
        for row in chunk:
            model = last_book.for_class(row["asset_class"])
            if model is not None:
                probability = model.probability(row["features"])
                if probability >= LONG_PROB:
                    side = "long"
                elif probability <= SHORT_PROB:
                    side = "short"
                else:
                    continue
                confidence = abs(probability - 0.5) * 2.0
            else:
                # Cold start: no fittable labels yet, so use the transparent vote.
                side = row["legacy_side"]
                if side == "no_trade":
                    continue
                confidence = row["legacy_confidence"]
                probability = 0.5 + (confidence / 2.0) * (1.0 if side == "long" else -1.0)
                fallback_rows += 1
            correct = (row["label"] == 1) if side == "long" else (row["label"] == 0)
            move = (row["exit"] - row["entry"]) / row["entry"]
            trade_return = move if side == "long" else -move
            frame = frames.get(row["symbol"])
            trend = _trend_for(frame, row["timestamp"]) if frame else None
            confluence_ok = None
            if trend is not None:
                confluence_ok = trend == ("up" if side == "long" else "down")
            graded.append(
                {
                    "symbol": row["symbol"],
                    "asset_class": row["asset_class"],
                    "evaluated_at": row["timestamp"].isoformat(),
                    "side": side,
                    "probability": round(probability, 4),
                    "confidence": round(confidence, 4),
                    "entry": row["entry"],
                    "exit": row["exit"],
                    "return_pct": round(trade_return * 100.0, 4),
                    "correct": correct,
                    "confluence_trend": trend,
                    "confluence_ok": confluence_ok,
                }
            )

    pooled_model = last_book.pooled
    meta = {
        "family": "ridge-logistic" if folds else "legacy-vote (not enough labels to fit)",
        "walk_forward_folds": folds,
        "fallback_rows": fallback_rows,
        "training_rows_last_fit": pooled_model.samples if pooled_model is not None else 0,
        "coefficients": pooled_model.coefficients if pooled_model is not None else None,
        "per_class_models": sorted(last_book.per_class),
    }
    return graded, meta


def self_vet(
    *,
    samples: int = 40,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
) -> dict[str, Any]:
    """Walk-forward accuracy for the whole universe, aggregated in percentages.

    Reports the honest number even when it sits at or below chance: the point of
    this endpoint is to know, not to look good.
    """
    by_symbol, failures = _load_candles(refresh=refresh, candle_getter=candle_getter)
    vet_getter = candle_getter or default_candle_getter
    confirming = _load_confirming(
        by_symbol,
        vet_getter,
        live=vet_getter is _CANONICAL_CANDLE_GETTER,
        refresh=refresh,
    )
    frames: dict[str, dict[str, Any]] = {}
    for symbol, (confirm_tf, series) in confirming.items():
        frame = _frame(series, confirm_tf)
        if frame is not None:
            frames[symbol] = frame
    graded_rows, meta = _walk_forward_graded(by_symbol, samples=samples, frames=frames)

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

    total = len(graded_rows)
    correct = sum(1 for r in graded_rows if r["correct"])
    returns = [r["return_pct"] for r in graded_rows]

    by_symbol_rows: dict[str, list[dict]] = {}
    for row in graded_rows:
        by_symbol_rows.setdefault(row["symbol"], []).append(row)

    high = [r for r in graded_rows if r["confidence"] >= 0.20]
    mid = [r for r in graded_rows if r["confidence"] < 0.20]
    high_band = band(high)
    mid_band = band(mid)
    edge = None
    if high_band["accuracy_pct"] is not None and mid_band["accuracy_pct"] is not None:
        edge = round(high_band["accuracy_pct"] - mid_band["accuracy_pct"], 2)

    long_rows = [r for r in graded_rows if r["side"] == "long"]
    short_rows = [r for r in graded_rows if r["side"] == "short"]

    # Confluence delta, measured on the same graded rows. Rows whose confirming
    # series was too short to read a trend are reported as unmeasured rather than
    # being scored as passes.
    measured = [r for r in graded_rows if r.get("confluence_ok") is not None]
    kept = [r for r in measured if r["confluence_ok"]]
    filtered = [r for r in measured if not r["confluence_ok"]]
    kept_band = band(kept)
    filtered_band = band(filtered)
    overall_accuracy = round(correct / total * 100.0, 2) if total else None
    delta = None
    if kept_band["accuracy_pct"] is not None and overall_accuracy is not None:
        delta = round(kept_band["accuracy_pct"] - overall_accuracy, 2)
    separation = None
    if kept_band["accuracy_pct"] is not None and filtered_band["accuracy_pct"] is not None:
        separation = round(kept_band["accuracy_pct"] - filtered_band["accuracy_pct"], 2)
    if not measured:
        verdict = "not measurable - no confirming-timeframe history was available"
    elif delta is not None and delta > 0:
        verdict = "confluence filter raised out-of-sample accuracy"
    else:
        verdict = "confluence filter did not raise out-of-sample accuracy on this window"

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "window_bars": samples,
        "universe_size": len(UNIVERSE),
        "evaluated_instruments": len(by_symbol_rows),
        "model": {
            **meta,
            "long_probability": LONG_PROB,
            "short_probability": SHORT_PROB,
            "abstain_band": f"{SHORT_PROB:.2f} - {LONG_PROB:.2f}",
        },
        "confluence": {
            "rule": ", ".join(f"{k} confirmed by {v}" for k, v in CONFIRM_TIMEFRAME.items()),
            "measured_rows": len(measured),
            "unmeasured_rows": total - len(measured),
            "kept": {"band": "confluence pass", **kept_band},
            "filtered": {"band": "confluence blocked", **filtered_band},
            "accuracy_delta_vs_all_pct": delta,
            "kept_vs_filtered_pct": separation,
            "verdict": verdict,
        },
        "overall": {
            "samples": total,
            "correct": correct,
            "wrong": total - correct,
            "accuracy_pct": round(correct / total * 100.0, 2) if total else None,
            "avg_return_pct": round(sum(returns) / len(returns), 4) if returns else None,
            "beats_chance": (round(correct / total * 100.0, 2) > 50.0) if total else None,
        },
        "by_side": [
            {"band": "long", **band(long_rows)},
            {"band": "short", **band(short_rows)},
        ],
        "by_confidence": [
            {"band": "high (>= 0.20)", **high_band},
            {"band": "medium (< 0.20)", **mid_band},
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
                "symbol": symbol,
                "asset_class": rows[0]["asset_class"],
                "samples": len(rows),
                "correct": sum(1 for r in rows if r["correct"]),
                "accuracy_pct": round(sum(1 for r in rows if r["correct"]) / len(rows) * 100.0, 2),
                "avg_return_pct": round(sum(r["return_pct"] for r in rows) / len(rows), 4),
                "long": {
                    "samples": len([r for r in rows if r["side"] == "long"]),
                    "correct": sum(
                        1 for r in rows if r["side"] == "long" and r["correct"]
                    ),
                },
                "short": {
                    "samples": len([r for r in rows if r["side"] == "short"]),
                    "correct": sum(
                        1 for r in rows if r["side"] == "short" and r["correct"]
                    ),
                },
            }
            for symbol, rows in sorted(
                by_symbol_rows.items(),
                key=lambda item: (
                    -sum(1 for r in item[1] if r["correct"]) / len(item[1]),
                    item[0],
                ),
            )
        ],
        "skipped": sorted(failures + _uncovered_reasons(), key=lambda s: s["symbol"]),
    }
