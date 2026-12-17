"""Extended technical-indicator registry for the ATLAS Elite parity layer.

Exposes a uniform, name-addressed registry (>=12 indicators) that the chart UI,
screener and strategy agent can all consume. Every returned series is causal and
aligned to the input candles; warm-up positions are ``None``.

This module does not replace :mod:`atlas.intelligence.indicators`; it composes its
proven primitives (``sma``, ``ema_aligned``, ``rsi``, ``macd``, ``bollinger``,
``atr``, ``donchian``) and adds Stochastic, ADX, Ichimoku, OBV, VWAP and Williams %R.
"""
from __future__ import annotations

from collections.abc import Sequence

from atlas.models import Candle
from atlas.intelligence import indicators as _ind

Series = list[float | None]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _closes(candles: Sequence[Candle]) -> list[float]:
    return [float(c.close) for c in candles]


def _highs(candles: Sequence[Candle]) -> list[float]:
    return [float(c.high) for c in candles]


def _lows(candles: Sequence[Candle]) -> list[float]:
    return [float(c.low) for c in candles]


def _highest(values: Sequence[float], end: int, period: int) -> float:
    start = max(0, end - period + 1)
    return max(values[start : end + 1])


def _lowest(values: Sequence[float], end: int, period: int) -> float:
    start = max(0, end - period + 1)
    return min(values[start : end + 1])


def _rolling_mean(values: Sequence[float | None], period: int) -> Series:
    """SMA over a series that may contain ``None`` warm-up values."""
    out: Series = [None] * len(values)
    window: list[float] = []
    for i, v in enumerate(values):
        if v is None:
            continue
        window.append(v)
        if len(window) > period:
            window.pop(0)
        if len(window) == period:
            out[i] = sum(window) / period
    return out


def _wilder_smooth(values: list[float], period: int) -> Series:
    """Wilder's smoothing (RMA). First valid value is the seed sum; aligned."""
    n = len(values)
    out: Series = [None] * n
    if n < period:
        return out
    acc = sum(values[:period])
    out[period - 1] = acc
    for i in range(period, n):
        acc = acc - acc / period + values[i]
        out[i] = acc
    return out


# ---------------------------------------------------------------------------
# New indicators
# ---------------------------------------------------------------------------
def williams_r(candles: Sequence[Candle], period: int = 14) -> Series:
    """Williams %R: -100 * (highest_high - close) / (highest_high - lowest_low)."""
    n = len(candles)
    highs, lows, closes = _highs(candles), _lows(candles), _closes(candles)
    out: Series = [None] * n
    for i in range(period - 1, n):
        hh = _highest(highs, i, period)
        ll = _lowest(lows, i, period)
        if hh == ll:
            out[i] = -50.0
        else:
            out[i] = -100.0 * (hh - closes[i]) / (hh - ll)
    return out


def stochastic(
    candles: Sequence[Candle], period: int = 14, smooth: int = 3
) -> dict[str, Series]:
    """Stochastic oscillator: returns aligned ``k`` (%K) and ``d`` (SMA of %K)."""
    n = len(candles)
    highs, lows, closes = _highs(candles), _lows(candles), _closes(candles)
    k: Series = [None] * n
    for i in range(period - 1, n):
        hh = _highest(highs, i, period)
        ll = _lowest(lows, i, period)
        k[i] = 50.0 if hh == ll else 100.0 * (closes[i] - ll) / (hh - ll)
    d = _rolling_mean(k, smooth)
    return {"k": k, "d": d}


def adx(candles: Sequence[Candle], period: int = 14) -> dict[str, Series]:
    """Average Directional Index: returns aligned ``adx``, ``plus_di``, ``minus_di``."""
    n = len(candles)
    highs, lows, closes = _highs(candles), _lows(candles), _closes(candles)
    plus_di: Series = [None] * n
    minus_di: Series = [None] * n
    adx_series: Series = [None] * n
    if n < 2:
        return {"adx": adx_series, "plus_di": plus_di, "minus_di": minus_di}

    tr: list[float] = [0.0] * n
    plus_dm: list[float] = [0.0] * n
    minus_dm: list[float] = [0.0] * n
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    tr[0] = highs[0] - lows[0]

    tr_smooth = _wilder_smooth(tr, period)
    plus_smooth = _wilder_smooth(plus_dm, period)
    minus_smooth = _wilder_smooth(minus_dm, period)
    dx: list[float] = []
    for i in range(n):
        if (
            tr_smooth[i] is None
            or plus_smooth[i] is None
            or minus_smooth[i] is None
            or tr_smooth[i] == 0  # type: ignore[operator]
        ):
            plus_di[i] = None
            minus_di[i] = None
            continue
        pdi = 100.0 * plus_smooth[i] / tr_smooth[i]  # type: ignore[operator]
        mdi = 100.0 * minus_smooth[i] / tr_smooth[i]  # type: ignore[operator]
        plus_di[i] = pdi
        minus_di[i] = mdi
        denom = pdi + mdi
        dx.append(0.0 if denom == 0 else 100.0 * abs(pdi - mdi) / denom)
    if dx:
        adx_smooth = _wilder_smooth(dx, period)
        # dx only contains non-None entries from the first smooth point onward;
        # place adx values aligned to candle indices that have a DI value.
        di_indices = [i for i in range(n) if plus_di[i] is not None]
        for j, idx in enumerate(di_indices):
            if j < len(adx_smooth) and adx_smooth[j] is not None:
                adx_series[idx] = adx_smooth[j]
    return {"adx": adx_series, "plus_di": plus_di, "minus_di": minus_di}


def ichimoku(
    candles: Sequence[Candle],
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
) -> dict[str, Series]:
    """Ichimoku Cloud. Returns aligned ``tenkan``, ``kijun``, ``senkou_a``,
    ``senkou_b`` and ``chikou`` series (length == len(candles))."""
    n = len(candles)
    highs, lows, closes = _highs(candles), _lows(candles), _closes(candles)
    tenkan_s: Series = [None] * n
    kijun_s: Series = [None] * n
    senkou_a: Series = [None] * n
    senkou_b_s: Series = [None] * n
    chikou: Series = [None] * n

    def mid(i: int, period: int) -> float | None:
        if i < period - 1:
            return None
        return (_highest(highs, i, period) + _lowest(lows, i, period)) / 2.0

    for i in range(n):
        tenkan_s[i] = mid(i, tenkan)
        kijun_s[i] = mid(i, kijun)
        sb = mid(i, senkou_b)
        # Leading span: projected 26 bars forward => visible here at i if computed
        # at i-26.
        if i >= kijun and tenkan_s[i - kijun] is not None and kijun_s[i - kijun] is not None:
            senkou_a[i] = (tenkan_s[i - kijun] + kijun_s[i - kijun]) / 2.0  # type: ignore[operator]
        j = i - kijun
        if j >= senkou_b - 1:
            senkou_b_s[i] = (_highest(highs, j, senkou_b) + _lowest(lows, j, senkou_b)) / 2.0
        if i + kijun < n:
            chikou[i] = closes[i + kijun]
    return {
        "tenkan": tenkan_s,
        "kijun": kijun_s,
        "senkou_a": senkou_a,
        "senkou_b": senkou_b_s,
        "chikou": chikou,
    }


def obv(candles: Sequence[Candle]) -> Series:
    """On-Balance Volume: cumulative volume signed by close direction."""
    n = len(candles)
    closes = _closes(candles)
    out: Series = [None] * n
    running = 0.0
    for i in range(n):
        if i == 0:
            running += float(candles[i].volume)
        elif closes[i] > closes[i - 1]:
            running += float(candles[i].volume)
        elif closes[i] < closes[i - 1]:
            running -= float(candles[i].volume)
        out[i] = running
    return out


def vwap(candles: Sequence[Candle]) -> Series:
    """Anchored VWAP from the start of the series (session reset is the caller's job)."""
    n = len(candles)
    out: Series = [None] * n
    cum_pv = 0.0
    cum_v = 0.0
    for i in range(n):
        c = candles[i]
        typical = (float(c.high) + float(c.low) + float(c.close)) / 3.0
        v = float(c.volume)
        cum_pv += typical * v
        cum_v += v
        if cum_v > 0:
            out[i] = cum_pv / cum_v
    return out


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
INDICATOR_META: tuple[dict, ...] = (
    {"name": "sma", "kind": "overlay", "default_params": {"period": 20}},
    {"name": "ema", "kind": "overlay", "default_params": {"period": 20}},
    {"name": "bollinger", "kind": "overlay", "default_params": {"period": 20, "deviations": 2.0}},
    {"name": "rsi", "kind": "pane", "default_params": {"period": 14}},
    {"name": "macd", "kind": "pane", "default_params": {"fast": 12, "slow": 26, "signal": 9}},
    {"name": "atr", "kind": "pane", "default_params": {"period": 14}},
    {"name": "donchian", "kind": "overlay", "default_params": {"period": 20}},
    {"name": "stochastic", "kind": "pane", "default_params": {"period": 14, "smooth": 3}},
    {"name": "adx", "kind": "pane", "default_params": {"period": 14}},
    {"name": "ichimoku", "kind": "overlay", "default_params": {"tenkan": 9, "kijun": 26, "senkou_b": 52}},
    {"name": "obv", "kind": "pane", "default_params": {}},
    {"name": "vwap", "kind": "overlay", "default_params": {}},
    {"name": "williams_r", "kind": "pane", "default_params": {"period": 14}},
)


def list_indicators() -> list[dict]:
    """Return the registry metadata (copies, safe to mutate)."""
    return [dict(m) for m in INDICATOR_META]


def compute_indicator(
    name: str, candles: Sequence[Candle], params: dict | None = None
) -> dict[str, Series]:
    """Compute a registered indicator by name. Returns a dict of named series.

    All series are aligned to ``len(candles)`` with ``None`` warm-up.
    """
    p = params or {}
    closes = _closes(candles)

    if name == "sma":
        return {"sma": _ind.sma(closes, int(p.get("period", 20)))}
    if name == "ema":
        return {"ema": _ind.ema_aligned(closes, int(p.get("period", 20)))}
    if name == "bollinger":
        mid, upper, lower = _ind.bollinger(
            closes, int(p.get("period", 20)), float(p.get("deviations", 2.0))
        )
        return {"middle": mid, "upper": upper, "lower": lower}
    if name == "rsi":
        return {"rsi": _ind.rsi(closes, int(p.get("period", 14)))}
    if name == "macd":
        line, sig, hist = _ind.macd(
            closes,
            int(p.get("fast", 12)),
            int(p.get("slow", 26)),
            int(p.get("signal", 9)),
        )
        return {"macd": line, "signal": sig, "histogram": hist}
    if name == "atr":
        return {"atr": _ind.atr(candles, int(p.get("period", 14)))}
    if name == "donchian":
        upper, lower, middle = _ind.donchian(candles, int(p.get("period", 20)))
        return {"upper": upper, "lower": lower, "middle": middle}
    if name == "stochastic":
        return stochastic(candles, int(p.get("period", 14)), int(p.get("smooth", 3)))
    if name == "adx":
        return adx(candles, int(p.get("period", 14)))
    if name == "ichimoku":
        return ichimoku(
            candles,
            int(p.get("tenkan", 9)),
            int(p.get("kijun", 26)),
            int(p.get("senkou_b", 52)),
        )
    if name == "obv":
        return {"obv": obv(candles)}
    if name == "vwap":
        return {"vwap": vwap(candles)}
    if name == "williams_r":
        return {"williams_r": williams_r(candles, int(p.get("period", 14)))}
    raise ValueError(f"unknown indicator: {name}")
