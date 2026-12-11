"""Mean reversion strategy for ATLAS.

Identifies when price has deviated from historical mean and expects a reversal.
Uses Bollinger Bands and RSI extremes as overbought/oversold signals.

 - Entry: Price outside Bollinger Band (lower for long, upper for short) AND
   RSI in extreme territory (oversold < 30 for long, overbought > 70 for short).
 - Exit: Price re-enters Bollinger Band midpoint OR RSI returns to neutral (40-60).
 - Direction always based on completed bars only (next-bar execution).
"""

from __future__ import annotations

from collections.abc import Sequence

from atlas.intelligence.base import Prediction
from atlas.intelligence.indicators import bollinger, rsi
from atlas.models import Candle
from atlas.wfvalid.strategy_interface import StrategyInterface, safe_prediction


class MeanReversionStrategy(StrategyInterface):
    """Mean reversion strategy using Bollinger Bands and RSI extremes.

    Parameters (all configurable per-instance, defaults shown):
    - bb_period: int, default 20  — Bollinger Band lookback period
    - bb_deviations: float, default 2.0  — number of standard deviations
    - rsi_period: int, default 14   — RSI lookback period
    - rsi_oversold: float, default 30.0  — RSI threshold for oversold
    - rsi_overbought: float, default 70.0  — RSI threshold for overbought
    - exit_band: str, default "midband"  — "midband" or "upper"/"lower"
    - min_bars: int, default 30     — minimum candles needed
    """

    def __init__(
        self,
        *,
        bb_period: int = 20,
        bb_deviations: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        exit_band: str = "midband",
        min_bars: int = 30,
    ) -> None:
        if bb_period < 1:
            raise ValueError("bb_period must be >= 1")
        if bb_deviations <= 0:
            raise ValueError("bb_deviations must be positive")
        if rsi_period < 1:
            raise ValueError("rsi_period must be >= 1")
        if not (0 < rsi_oversold < 50):
            raise ValueError("rsi_oversold must be in (0, 50)")
        if not (50 < rsi_overbought < 100):
            raise ValueError("rsi_overbought must be in (50, 100)")
        if exit_band not in ("midband", "upper", "lower"):
            raise ValueError("exit_band must be one of 'midband', 'upper', 'lower'")
        if min_bars < 1:
            raise ValueError("min_bars must be >= 1")
        self.bb_period = bb_period
        self.bb_deviations = bb_deviations
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.exit_band = exit_band
        self.min_bars = min_bars

    # ------------------------------------------------------------------
    # Core decide method
    # ------------------------------------------------------------------
    def decide(self, candles: Sequence[Candle]) -> Prediction | None:
        if len(candles) < self.min_bars:
            return None

        closes = [float(c.close) for c in candles]

        # Bollinger Bands (middle, upper, lower)
        bb_middle, bb_upper, bb_lower = bollinger(
            closes, self.bb_period, self.bb_deviations
        )

        # RSI
        rsi_series = rsi(closes, self.rsi_period)

        # Find last index where all indicators are available
        last_idx = len(closes) - 1
        while last_idx >= 0:
            if (bb_middle[last_idx] is not None
                    and bb_lower[last_idx] is not None
                    and bb_upper[last_idx] is not None
                    and rsi_series[last_idx] is not None):
                break
            last_idx -= 1

        if last_idx < min(self.bb_period, self.rsi_period):
            return None

        latest_close = closes[last_idx]
        latest_rsi = rsi_series[last_idx]
        latest_lower = bb_lower[last_idx]
        latest_upper = bb_upper[last_idx]
        latest_middle = bb_middle[last_idx]

        # Determine signal direction
        # Long: price at or below lower band AND RSI oversold
        # Short: price at or above upper band AND RSI overbought

        direction = None
        rationale_parts = []

        # Check for long (oversold) signal
        if latest_close <= latest_lower and latest_rsi < self.rsi_oversold:
            direction = 1  # long
            rationale_parts.append(
                f"price {latest_close:.2f} <= lower band {latest_lower:.2f} "
                f"and RSI {latest_rsi:.1f} < {self.rsi_oversold}"
            )
        # Check for short (overbought) signal
        elif latest_close >= latest_upper and latest_rsi > self.rsi_overbought:
            direction = -1  # short
            rationale_parts.append(
                f"price {latest_close:.2f} >= upper band {latest_upper:.2f} "
                f"and RSI {latest_rsi:.1f} > {self.rsi_overbought}"
            )
        else:
            # No extreme signal
            return None

        # Determine exit rationale
        if self.exit_band == "midband":
            exit_cond = "price re-enters Bollinger Band midpoint"
        elif self.exit_band == "upper":
            exit_cond = "price rises to upper band"
        else:
            exit_cond = "price falls to lower band"

        # Calculate probability based on how extreme the readings are
        # Simple heuristic: RSI distance from 50 divided by 50, capped
        rsi_distance = abs(latest_rsi - 50.0) / 50.0  # 0.0 to 1.0
        probability = min(0.85, 0.55 + rsi_distance * 0.30)
        confidence = 0.6 if abs(latest_close - (latest_lower if direction == 1 else latest_upper)) / latest_close < 0.02 else 0.4

        latest_candle = candles[-1]
        rationale = (
            f"Mean reversion strategy: {', '.join(rationale_parts)}; "
            f"exit: {exit_cond}; "
            f"RSI={latest_rsi:.1f}, price/{'lower' if direction == 1 else 'upper'} band"
        )

        return safe_prediction(
            symbol=latest_candle.symbol,
            timeframe=latest_candle.timeframe,
            direction=direction,
            probability=probability,
            confidence=confidence,
            rationale=rationale,
            engine="mean_reversion_strategy",
            diagnostics={
                "rsi": latest_rsi,
                "bb_lower": latest_lower,
                "bb_upper": latest_upper,
                "bb_middle": latest_middle,
                "bb_deviations": self.bb_deviations,
                "exit_band": self.exit_band,
            },
        )