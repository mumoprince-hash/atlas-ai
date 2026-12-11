"""Dependency-free technical indicators.

Every function is causal: the reading at index ``i`` uses only observations at
indexes ``<= i``. Warm-up positions are returned as ``None`` so a caller can
never mistake an unfinished window for a real reading.

Indicators are returned as aligned series (rather than "latest value" helpers)
because the backtester and engines need to inspect history without recomputing
the whole series at every bar.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

from ..models import Candle

Series = list[float | None]


def _require_period(period: int) -> None:
    if period <= 0:
        raise ValueError("period must be positive")


def sma(values: Sequence[float], period: int) -> Series:
    """Simple moving average, aligned to ``values``."""
    _require_period(period)
    count = len(values)
    result: Series = [None] * count
    if count < period:
        return result
    window = sum(float(value) for value in values[:period])
    result[period - 1] = window / period
    for index in range(period, count):
        window += float(values[index]) - float(values[index - period])
        result[index] = window / period
    return result


def ema_aligned(values: Sequence[float], period: int) -> Series:
    """Exponential moving average seeded with the first full SMA window."""
    _require_period(period)
    count = len(values)
    result: Series = [None] * count
    if count < period:
        return result
    alpha = 2.0 / (period + 1.0)
    previous = sum(float(value) for value in values[:period]) / period
    result[period - 1] = previous
    for index in range(period, count):
        previous = alpha * float(values[index]) + (1.0 - alpha) * previous
        result[index] = previous
    return result


def rolling_std(
    values: Sequence[float], period: int, *, sample: bool = False
) -> Series:
    """Rolling standard deviation (population by default)."""
    _require_period(period)
    count = len(values)
    result: Series = [None] * count
    if count < period:
        return result
    denominator = period - 1 if sample and period > 1 else period
    for index in range(period - 1, count):
        window = [float(value) for value in values[index - period + 1 : index + 1]]
        mean = sum(window) / period
        variance = sum((value - mean) ** 2 for value in window) / denominator
        result[index] = math.sqrt(max(0.0, variance))
    return result


def rsi(values: Sequence[float], period: int = 14) -> Series:
    """Wilder's Relative Strength Index."""
    _require_period(period)
    count = len(values)
    result: Series = [None] * count
    if count < period + 1:
        return result

    gains = 0.0
    losses = 0.0
    for index in range(1, period + 1):
        change = float(values[index]) - float(values[index - 1])
        gains += max(change, 0.0)
        losses += max(-change, 0.0)
    average_gain = gains / period
    average_loss = losses / period
    result[period] = _rsi_value(average_gain, average_loss)

    for index in range(period + 1, count):
        change = float(values[index]) - float(values[index - 1])
        average_gain = (average_gain * (period - 1) + max(change, 0.0)) / period
        average_loss = (average_loss * (period - 1) + max(-change, 0.0)) / period
        result[index] = _rsi_value(average_gain, average_loss)
    return result


def _rsi_value(average_gain: float, average_loss: float) -> float:
    if average_loss == 0.0:
        return 50.0 if average_gain == 0.0 else 100.0
    relative_strength = average_gain / average_loss
    return 100.0 - 100.0 / (1.0 + relative_strength)


def true_range(candles: Sequence[Candle]) -> list[float]:
    """Wilder true range, aligned to ``candles``."""
    if not candles:
        return []
    values = [float(candles[0].high - candles[0].low)]
    for previous, current in pairwise(candles):
        values.append(
            max(
                float(current.high - current.low),
                abs(float(current.high - previous.close)),
                abs(float(current.low - previous.close)),
            )
        )
    return values


def _wilder_average(values: Sequence[float], period: int) -> Series:
    _require_period(period)
    count = len(values)
    result: Series = [None] * count
    if count < period:
        return result
    previous = sum(float(value) for value in values[:period]) / period
    result[period - 1] = previous
    for index in range(period, count):
        previous = (previous * (period - 1) + float(values[index])) / period
        result[index] = previous
    return result


def atr(candles: Sequence[Candle], period: int = 14) -> Series:
    """Average true range using Wilder smoothing."""
    return _wilder_average(true_range(candles), period)


def _ema_over_optional(values: Sequence[float | None], period: int) -> Series:
    """EMA that tolerates a ``None`` warm-up prefix in ``values``."""
    _require_period(period)
    count = len(values)
    result: Series = [None] * count
    start = next((i for i, value in enumerate(values) if value is not None), None)
    if start is None or start + period > count:
        return result
    window = [values[i] for i in range(start, start + period)]
    if any(value is None for value in window):
        return result
    alpha = 2.0 / (period + 1.0)
    previous = sum(float(value) for value in window) / period  # type: ignore[arg-type]
    result[start + period - 1] = previous
    for index in range(start + period, count):
        value = values[index]
        if value is None:
            result[index] = previous
            continue
        previous = alpha * float(value) + (1.0 - alpha) * previous
        result[index] = previous
    return result


def macd(
    values: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[Series, Series, Series]:
    """MACD line, signal line and histogram, all aligned to ``values``."""
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    fast_ema = ema_aligned(values, fast)
    slow_ema = ema_aligned(values, slow)
    line: Series = [
        None if a is None or b is None else a - b
        for a, b in zip(fast_ema, slow_ema, strict=True)
    ]
    signal_line = _ema_over_optional(line, signal)
    histogram: Series = [
        None if a is None or b is None else a - b
        for a, b in zip(line, signal_line, strict=True)
    ]
    return line, signal_line, histogram


def bollinger(
    values: Sequence[float], period: int = 20, deviations: float = 2.0
) -> tuple[Series, Series, Series]:
    """Bollinger middle, upper and lower bands (population deviation)."""
    if deviations <= 0:
        raise ValueError("deviations must be positive")
    middle = sma(values, period)
    deviation = rolling_std(values, period)
    upper: Series = []
    lower: Series = []
    for mid, std in zip(middle, deviation, strict=True):
        if mid is None or std is None:
            upper.append(None)
            lower.append(None)
            continue
        upper.append(mid + deviations * std)
        lower.append(mid - deviations * std)
    return middle, upper, lower


def donchian(
    candles: Sequence[Candle], period: int = 20
) -> tuple[Series, Series, Series]:
    """Rolling highest high, lowest low and channel midpoint."""
    _require_period(period)
    count = len(candles)
    upper: Series = [None] * count
    lower: Series = [None] * count
    middle: Series = [None] * count
    if count < period:
        return upper, lower, middle
    for index in range(period - 1, count):
        window = candles[index - period + 1 : index + 1]
        high = max(float(candle.high) for candle in window)
        low = min(float(candle.low) for candle in window)
        upper[index] = high
        lower[index] = low
        middle[index] = (high + low) / 2.0
    return upper, lower, middle


def zscore(values: Sequence[float], period: int = 20) -> Series:
    """Deviation from the rolling mean in rolling standard deviations."""
    middle = sma(values, period)
    deviation = rolling_std(values, period)
    result: Series = []
    for value, mid, std in zip(values, middle, deviation, strict=True):
        if mid is None or std is None:
            result.append(None)
        elif std == 0.0:
            result.append(0.0)
        else:
            result.append((float(value) - mid) / std)
    return result


def pct_change(values: Sequence[float]) -> Series:
    """One-period fractional change; the first point is always ``None``."""
    result: Series = [None] * len(values)
    for index in range(1, len(values)):
        previous = float(values[index - 1])
        result[index] = (
            float(values[index]) / previous - 1.0 if previous != 0.0 else None
        )
    return result


def log_returns(values: Sequence[float]) -> Series:
    """One-period log returns; the first point is always ``None``."""
    result: Series = [None] * len(values)
    for index in range(1, len(values)):
        previous = float(values[index - 1])
        current = float(values[index])
        result[index] = (
            math.log(current / previous) if previous > 0.0 and current > 0.0 else None
        )
    return result


def kaufman_efficiency(values: Sequence[float], period: int) -> float | None:
    """Kaufman efficiency ratio in ``[0, 1]``.

    Near 1 means price travelled a long way with little backtracking (a clean
    trend); near 0 means it moved a lot without going anywhere (chop).
    """
    _require_period(period)
    if len(values) < period + 1:
        return None
    start = len(values) - period - 1
    net = abs(float(values[-1]) - float(values[start]))
    path = sum(
        abs(float(values[index]) - float(values[index - 1]))
        for index in range(start + 1, len(values))
    )
    return 0.0 if path == 0.0 else net / path


def latest(series: Sequence[float | None]) -> float | None:
    """Return the final aligned value, if it exists."""
    return series[-1] if series else None


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))
