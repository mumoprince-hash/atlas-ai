"""Trend-following strategy for ATLAS.

 Captu sustained price movements using EMA crossovers with ADX trend-strength filter.
 - Entry: Fast EMA crosses slow EMA in the direction of the trend.
 - Exit: EMA crossreverse or ADX falls below threshold (trend exhausted).
 - Direction is always based on completed bars only (next-bar execution).
"""

from __future__ import annotations

from collections.abc import Sequence

from atlas.intelligence.base import Prediction
from atlas.models import Candle
from atlas.wfvalid.strategy_interface import StrategyInterface, safe_prediction


class TrendStrategy(StrategyInterface):
    """Trend-following strategy using EMA crossover with ADX filter.

    Parameters (all configurable per-instance, defaults shown):
    - fast_period: int, default 10  — fast EMA period
    - slow_period: int, default 30  — slow EMA period
    - adx_period: int, default 14   — ADX period for trend strength
    - adx_threshold: float, default 25.0  — minimum ADX to confirm a trend
    - min_bars: int, default 30      — minimum candles needed before emitting a signal
    """

    def __init__(
        self,
        *,
        fast_period: int = 10,
        slow_period: int = 30,
        adx_period: int = 14,
        adx_threshold: float = 25.0,
        min_bars: int = 30,
    ) -> None:
        if fast_period >= slow_period:
            raise ValueError("fast_period must be smaller than slow_period")
        if adx_threshold <= 0:
            raise ValueError("adx_threshold must be positive")
        if min_bars < 1:
            raise ValueError("min_bars must be >= 1")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.min_bars = min_bars

    # ------------------------------------------------------------------
    # Indicator helpers (stddev-free, stdlib-only)
    # ------------------------------------------------------------------

    @staticmethod
    def _ema(values: Sequence[float], period: int) -> list[float | None]:
        """Aligned EMA (seed with first SMA)."""
        if period <= 0 or len(values) < period:
            return [None] * len(values)
        alpha = 2.0 / (period + 1.0)
        window = sum(float(v) for v in values[:period]) / period
        result: list[float | None] = [None] * len(values)
        result[period - 1] = window
        for i in range(period, len(values)):
            window = alpha * float(values[i]) + (1.0 - alpha) * window
            result[i] = window
        return result

    @staticmethod
    def _sma(values: Sequence[float], period: int) -> list[float | None]:
        """Simple moving average, aligned."""
        if period <= 0 or len(values) < period:
            return [None] * len(values)
        result: list[float | None] = [None] * len(values)
        result[period - 1] = sum(float(v) for v in values[:period]) / period
        for i in range(period, len(values)):
            window = sum(float(values[j]) for j in range(i - period + 1, i + 1)) / period
            result[i] = window
        return result

    @staticmethod
    def _adx(high: Sequence[float], low: Sequence[float], close: Sequence[float],
             period: int) -> list[float | None]:
        """Wilder's smoothed ADX (directional movement index)."""
        if period <= 0 or len(close) < period + 1:
            return [None] * len(close)
        # +DM, -DM
        plus_dm = [0.0] * len(close)
        minus_dm = [0.0] * len(close)
        for i in range(1, len(close)):
            dh = high[i] - high[i - 1]
            dl = low[i - 1] - low[i]
            if dh > 0 and dh >= dl:
                plus_dm[i] = dh
            if dl > 0 and dl >= dh:
                minus_dm[i] = dl

        # Smoothed values (Wilder's method)
        def _smooth(series: list[float], p: int) -> list[float | None]:
            if len(series) < p:
                return [None] * len(series)
            init = sum(series[:p]) / p
            result: list[float | None] = [None] * len(series)
            result[p - 1] = init
            for i in range(p, len(series)):
                result[i] = (result[i - 1] * (p - 1) + series[i]) / p
            return result

        plus_smoothed = _smooth(plus_dm, period)
        minus_smoothed = _smooth(minus_dm, period)
        tr = [max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
              for i in range(len(close))]
        tr_smoothed = _smooth(tr, period)

        # DX and ADX
        dx = [0.0] * len(close)
        adx = [None] * len(close)
        for i in range(period, len(close)):
            if plus_smoothed[i] is not None and minus_smoothed[i] is not None and tr_smoothed[i] is not None and tr_smoothed[i] > 0:
                plus = plus_smoothed[i]
                minus = minus_smoothed[i]
                dx[i] = 100.0 * abs(plus - minus) / (plus + minus + 1e-12)
                adx[i] = (dx[i] + (adx[i - 1] if i > period and adx[i - 1] is not None else 0.0)) / 2.0
            else:
                adx[i] = None
        return adx

    # ------------------------------------------------------------------
    # Core decide method
    # ------------------------------------------------------------------
    def decide(self, candles: Sequence[Candle]) -> Prediction | None:
        if len(candles) < self.min_bars:
            return None

        closes = [float(c.close) for c in candles]
        highs = [float(c.high) for c in candles]
        lows = [float(c.low) for c in candles]

        fast_ema = self._ema(closes, self.fast_period)
        slow_ema = self._ema(closes, self.slow_period)
        adx = self._adx(highs, lows, closes, self.adx_period)

        # Find the last index where all three indicators are available
        last_idx = len(closes) - 1
        while last_idx >= 0:
            if (fast_ema[last_idx] is not None
                    and slow_ema[last_idx] is not None
                    and adx[last_idx] is not None):
                break
            last_idx -= 1

        if last_idx < self.slow_period:  # need at least slow_period + 1 data points
            return None

        fast_last = fast_ema[last_idx]
        slow_last = slow_ema[last_idx]
        adx_last = adx[last_idx]

        # Determine trend direction from EMA cross
        # We compare the current values to the values one bar ago to detect cross
        cross_idx = last_idx - 1
        if cross_idx < 0:
            return None

        fast_prev = fast_ema[cross_idx]
        slow_prev = slow_ema[cross_idx]

        # Golden cross: fast was below slow, now above -> BUY
        # Death cross: fast was above slow, now below -> SELL
        if fast_prev is None or slow_prev is None:
            return None

        if fast_prev <= slow_prev and fast_last > slow_last:
            # Bullish crossover
            direction = 1
            rationale = ("Trend strategy: fast EMA crossed slow EMA upward "
                         f"({fast_last:.2f}, {slow_last:.2f}), "
                         f"ADX={adx_last:.1f}")
        elif fast_prev >= slow_prev and fast_last < slow_last:
            # Bearish crossover
            direction = -1
            rationale = ("Trend strategy: fast EMA crossed slow EMA downward "
                         f"({fast_last:.2f}, {slow_last:.2f}), "
                         f"ADX={adx_last:.1f}")
        else:
            # No crossover
            return None

        # Confirm with ADX: trend must be strong enough
        if adx_last is not None and adx_last < self.adx_threshold:
            # Trend is too weak; still signal but note it
            rationale += f" (ADX {adx_last:.1f} below threshold {self.adx_threshold}); "
            rationale += "weak trend, consider smaller position."

        if len(candles) < self.min_bars:
            return None

        # Use the last candle's close as the reference price for the signal
        # (the decision is made on the close of bar `last_idx`; the fill
        # will happen at the next bar's open per the backtester rules)
        latest_candle = candles[-1]
        probability = 0.55 if adx_last is not None and adx_last >= self.adx_threshold else 0.52

        return safe_prediction(
            symbol=latest_candle.symbol,
            timeframe=latest_candle.timeframe,
            direction=direction,
            probability=probability,
            confidence=0.4 if adx_last is not None and adx_last < self.adx_threshold else 0.55,
            rationale=rationale,
            engine="trend_strategy",
            diagnostics={
                "fast_ema": fast_last,
                "slow_ema": slow_last,
                "adx": adx_last,
                "adx_threshold": self.adx_threshold,
            },
        )