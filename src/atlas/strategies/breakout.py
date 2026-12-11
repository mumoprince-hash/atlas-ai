"""Breakout strategy for ATLAS.

Detects when price escapes established ranges (Donchian channels).

 - Entry: Price closes above upper Donchian channel (long) or below lower 
   Donchian channel (short) for N consecutive bars.
 - Exit: Price re-enters the channel midpoint, or N bars have passed.
 - Direction always based on completed bars only (next-bar execution).
"""

from __future__ import annotations

from collections.abc import Sequence

from atlas.intelligence.base import Prediction
from atlas.models import Candle
from atlas.wfvalid.strategy_interface import StrategyInterface, safe_prediction


class BreakoutStrategy(StrategyInterface):
    """Breakout strategy using Donchian channels.

    Parameters (all configurable per-instance, defaults shown):
    - channel_period: int, default 20  — lookback period for Donchian channel
    - breakout_bars: int, default 2   — number of consecutive closes outside channel
    - min_bars: int, default 30       — minimum candles needed
    """

    def __init__(
        self,
        *,
        channel_period: int = 20,
        breakout_bars: int = 2,
        min_bars: int = 30,
    ) -> None:
        if channel_period < 1:
            raise ValueError("channel_period must be >= 1")
        if breakout_bars < 1:
            raise ValueError("breakout_bars must be >= 1")
        if min_bars < channel_period + 1:
            raise ValueError(
                f"min_bars must be at least channel_period ({channel_period}) + 1"
            )
        self.channel_period = channel_period
        self.breakout_bars = breakout_bars
        self.min_bars = min_bars

    # ------------------------------------------------------------------
    # Donchian channel calculation (rolling highest high / lowest low)
    # Channel at bar i is based on bars i-period+1 to i-1 (excludes current bar)
    # ------------------------------------------------------------------
    @staticmethod
    def _donchian_high(candles: Sequence[Candle], period: int) -> list[float | None]:
        """Rolling highest high from bars i-period+1 to i-1 (excludes current bar)."""
        if period <= 1 or len(candles) < period + 1:
            return [None] * len(candles)
        result: list[float | None] = [None] * len(candles)
        # For bar i, the window is candles[i-period+1 : i] (excludes candles[i])
        for i in range(period, len(candles)):  # start at index period (need i-1 >= 0)
            window = [float(c.high) for c in candles[i - period : i]]  # i-period to i-1
            result[i] = max(window)
        # For bars before we have enough history, result[i] stays None
        return result

    @staticmethod
    def _donchian_low(candles: Sequence[Candle], period: int) -> list[float | None]:
        """Rolling lowest low from bars i-period+1 to i-1 (excludes current bar)."""
        if period <= 1 or len(candles) < period + 1:
            return [None] * len(candles)
        result: list[float | None] = [None] * len(candles)
        for i in range(period, len(candles)):
            window = [float(c.low) for c in candles[i - period : i]]  # i-period to i-1
            result[i] = min(window)
        return result

    # ------------------------------------------------------------------
    # Core decide method
    # ------------------------------------------------------------------
    def decide(self, candles: Sequence[Candle]) -> Prediction | None:
        if len(candles) < self.min_bars:
            return None

        # Calculate Donchian channels (excludes current bar)
        highest_high = self._donchian_high(candles, self.channel_period)
        lowest_low = self._donchian_low(candles, self.channel_period)

        # Find last index where both channels are available
        last_idx = len(candles) - 1
        while last_idx >= 0:
            if highest_high[last_idx] is not None and lowest_low[last_idx] is not None:
                break
            last_idx -= 1

        if last_idx < self.channel_period:
            return None

        # Get values at last bar (based on preceding bars)
        hh = highest_high[last_idx]  # type: ignore
        ll = lowest_low[last_idx]  # type: ignore
        float(candles[last_idx].close)

        # Determine if this bar is a breakout
        # Upward: close > highest_high of preceding bars
        # Downward: close < lowest_low of preceding bars

        # Count consecutive bars meeting the breakout condition
        consecutive_up = 0
        consecutive_down = 0

        # Scan backwards from last bar (including last bar)
        for i in range(last_idx, max(last_idx - 10, -1), -1):
            if i < 0:
                break
            if highest_high[i] is not None and lowest_low[i] is not None:
                if float(candles[i].close) > highest_high[i]:
                    consecutive_up += 1
                elif float(candles[i].close) < lowest_low[i]:
                    consecutive_down += 1
                else:
                    # inside channel - reset counters
                    consecutive_up = 0
                    consecutive_down = 0
            else:
                break

        # Determine signal
        direction = None
        breakout_type = None

        if consecutive_up >= self.breakout_bars:
            direction = 1  # long
            breakout_type = "upward"
        elif consecutive_down >= self.breakout_bars:
            direction = -1  # short
            breakout_type = "downward"
        else:
            return None

        # Calculate probability based on how far above/below the channel
        # the breakout is. Use the channel values at the breakout bar.
        channel_width = (hh - ll) if (hh is not None and ll is not None and hh > ll) else 1.0

        if direction == 1 and hh is not None and channel_width > 0:
            distance_pct = (float(candles[last_idx].close) - hh) / channel_width
        elif direction == -1 and ll is not None and channel_width > 0:
            distance_pct = (ll - float(candles[last_idx].close)) / channel_width
        else:
            distance_pct = 0.0

        # Clamp probability
        probability = min(0.85, 0.55 + distance_pct * 0.30 + 
                          min(0.1, consecutive_up / self.breakout_bars * 0.1))
        confidence = 0.5 + min(0.3, consecutive_up / self.breakout_bars * 0.4)

        latest_candle = candles[-1]
        rationale = (
            f"Breakout strategy: price {breakout_type} after "
            f"{consecutive_up} consecutive closes outside channel; "
            f"channel period={self.channel_period}, breakout bars={self.breakout_bars}; "
            f"probability={probability:.2f}"
        )

        return safe_prediction(
            symbol=latest_candle.symbol,
            timeframe=latest_candle.timeframe,
            direction=direction,
            probability=probability,
            confidence=confidence,
            rationale=rationale,
            engine="breakout_strategy",
            diagnostics={
                "highest_high": hh,
                "lowest_low": ll,
                "close": float(candles[last_idx].close),
                "consecutive_up": consecutive_up,
                "consecutive_down": consecutive_down,
                "channel_width": channel_width,
                "breakout_bars": self.breakout_bars,
            },
        )