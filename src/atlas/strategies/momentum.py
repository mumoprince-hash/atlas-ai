"""Momentum strategy for ATLAS.

Captures directional price strength using price relative to moving average
and momentum oscillator.

 - Entry: Price above moving average with rising momentum (momentum oscillator > 0).
   Exit: Price falls below moving average or momentum oscillator turns negative.
 - Direction always based on completed bars only (next-bar execution).
"""

from __future__ import annotations

from collections.abc import Sequence

from atlas.intelligence.base import Prediction
from atlas.models import Candle
from atlas.wfvalid.strategy_interface import StrategyInterface, safe_prediction


class MomentumStrategy(StrategyInterface):
    """Momentum strategy using price relative to moving average and momentum oscillator.

    Parameters (all configurable per-instance, defaults shown):
    - fast_period: int, default 10  — fast EMA / momentum lookback
    - slow_period: int, default 30  — slow EMA lookback
    - min_bars: int, default 30     — minimum candles needed
    """

    def __init__(
        self,
        *,
        fast_period: int = 10,
        slow_period: int = 30,
        min_bars: int = 30,
    ) -> None:
        if fast_period >= slow_period:
            raise ValueError("fast_period must be smaller than slow_period")
        if min_bars < 1:
            raise ValueError("min_bars must be >= 1")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.min_bars = min_bars

    # ------------------------------------------------------------------
    # Indicator helpers (stdlib-only)
    # ------------------------------------------------------------------
    @staticmethod
    def _ema(values: Sequence[float], period: int) -> list[float | None]:
        """Aligned EMA seeded with first SMA."""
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
        # Compute SMA from scratch for each position (simple but correct)
        for i in range(period - 1, len(values)):
            result[i] = sum(float(values[j]) for j in range(i - period + 1, i + 1)) / period
        return result

    # ------------------------------------------------------------------
    # Core decide method
    # ------------------------------------------------------------------
    def decide(self, candles: Sequence[Candle]) -> Prediction | None:
        if len(candles) < self.min_bars:
            return None

        closes = [float(c.close) for c in candles]

        fast_ema = self._ema(closes, self.fast_period)
        slow_ema = self._sma(closes, self.slow_period)

        # Find last index where both are available
        last_idx = len(closes) - 1
        while last_idx >= 0:
            if fast_ema[last_idx] is not None and slow_ema[last_idx] is not None:
                break
            last_idx -= 1

        if last_idx < 0 or fast_ema[last_idx] is None or slow_ema[last_idx] is None:
            return None

        fast_last = fast_ema[last_idx]
        slow_last = slow_ema[last_idx]
        close_last = closes[last_idx]

        # Determine signal:
        # Long: fast EMA above slow EMA AND price above slow EMA (uptrend)
        # Short: fast EMA below slow EMA AND price below slow EMA (downtrend)

        direction = None
        rationale_parts = []

        if fast_last > slow_last and close_last > slow_last:
            # Bullish momentum
            direction = 1
            rationale_parts.append(
                f"fast EMA ({fast_last:.2f}) above slow EMA ({slow_last:.2f}) "
                f"and price ({close_last:.2f}) above slow EMA"
            )
        elif fast_last < slow_last and close_last < slow_last:
            # Bearish momentum
            direction = -1
            rationale_parts.append(
                f"fast EMA ({fast_last:.2f}) below slow EMA ({slow_last:.2f}) "
                f"and price ({close_last:.2f}) below slow EMA"
            )
        else:
            return None

        # Calculate probability based on how far fast is from slow
        if slow_last != 0:
            gap_pct = abs(fast_last - slow_last) / abs(slow_last)
        else:
            gap_pct = 0.0
        probability = min(0.80, 0.55 + gap_pct * 0.50)
        confidence = 0.5 + min(0.3, gap_pct * 0.6)

        latest_candle = candles[-1]
        rationale = (
            f"Momentum strategy: {'; '.join(rationale_parts)}; "
            f"fast-slow gap {gap_pct:.2%}; "
            f"probability={probability:.2f}"
        )

        return safe_prediction(
            symbol=latest_candle.symbol,
            timeframe=latest_candle.timeframe,
            direction=direction,
            probability=probability,
            confidence=confidence,
            rationale=rationale,
            engine="momentum_strategy",
            diagnostics={
                "fast_ema": fast_last,
                "slow_ema": slow_last,
                "gap_pct": gap_pct,
                "close_vs_slow": (close_last - slow_last) / abs(slow_last) if slow_last != 0 else 0.0,
            },
        )