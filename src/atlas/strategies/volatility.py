"""Volatility-aware strategy for ATLAS.

 Adapts behavior based on current market volatility regime.
 - High volatility: reduce position size, widen stops
 - Low volatility: increase position size, tighter stops
 - Regime detected using ATR-based volatility measure
 - Wraps another strategy and adjusts its output based on volatility.
"""

from __future__ import annotations

from collections.abc import Sequence

from atlas.intelligence.base import Prediction
from atlas.intelligence.indicators import atr
from atlas.models import Candle
from atlas.wfvalid.strategy_interface import StrategyInterface, safe_prediction


class VolatilityAwareStrategy(StrategyInterface):
    """Volatility-aware strategy that sizes and scales signals based on ATR.

    Wraps another strategy and adjusts its output based on current volatility.

    Parameters:
    - wrapped_strategy: StrategyInterface  - the strategy being wrapped
    - atr_period: int, default 14       — ATR lookback period
    - vol_threshold_high: float, default 2.0  — ATR above this = high volatility
    - vol_threshold_low: float, default 1.0   — ATR below this = low volatility
    - size_factor_high: float, default 0.5  — position size multiplier in high vol
    - size_factor_low: float, default 1.5   — position size multiplier in low vol
    - stop_multiplier: float, default 2.0   — stop distance multiplier
    - min_bars: int, default 30         — minimum candles needed for ATR calculation
    """

    def __init__(
        self,
        *,
        wrapped_strategy: StrategyInterface,
        atr_period: int = 14,
        vol_threshold_high: float = 2.0,
        vol_threshold_low: float = 1.0,
        size_factor_high: float = 0.5,
        size_factor_low: float = 1.5,
        stop_multiplier: float = 2.0,
        min_bars: int = 30,
    ) -> None:
        if not isinstance(wrapped_strategy, StrategyInterface):
            raise TypeError("wrapped_strategy must implement StrategyInterface")
        if atr_period < 1:
            raise ValueError("atr_period must be >= 1")
        if vol_threshold_high <= vol_threshold_low:
            raise ValueError("vol_threshold_high must be > vol_threshold_low")
        if size_factor_high <= 0 or size_factor_low <= 0:
            raise ValueError("size factors must be positive")
        if stop_multiplier <= 0:
            raise ValueError("stop_multiplier must be positive")
        if min_bars < 1:
            raise ValueError("min_bars must be >= 1")
        self.wrapped_strategy = wrapped_strategy
        self.atr_period = atr_period
        self.vol_threshold_high = vol_threshold_high
        self.vol_threshold_low = vol_threshold_low
        self.size_factor_high = size_factor_high
        self.size_factor_low = size_factor_low
        self.stop_multiplier = stop_multiplier
        self.min_bars = min_bars

    # ------------------------------------------------------------------
    # Core decide method
    # ------------------------------------------------------------------
    def decide(self, candles: Sequence[Candle]) -> Prediction | None:
        if len(candles) < self.min_bars:
            return None

        # Get decision from wrapped strategy
        wrapped_decision = self.wrapped_strategy.decide(candles)
        if wrapped_decision is None:
            return None

        # Calculate ATR for volatility assessment
        atr_series = atr(candles, self.atr_period)

        # Find last ATR value
        last_atr = None
        for i in range(len(atr_series) - 1, -1, -1):
            if atr_series[i] is not None:
                last_atr = atr_series[i]
                break

        if last_atr is None or last_atr <= 0:
            # Cannot assess volatility; return original decision unchanged
            return wrapped_decision

        # Get latest close for ATR percentage calculation
        latest_close = float(candles[-1].close)

        # Determine volatility regime
        # ATR as percentage of price
        atr_pct = last_atr / latest_close if latest_close > 0 else 0.0

        if atr_pct >= self.vol_threshold_high:
            # High volatility: reduce size, widen stops
            size_factor = self.size_factor_high
            adjusted_stop_multiplier = self.stop_multiplier * 1.5  # further widen
            regime = "high_vol"
        elif atr_pct <= self.vol_threshold_low:
            # Low volatility: increase size, tighten stops
            size_factor = self.size_factor_low
            adjusted_stop_multiplier = self.stop_multiplier * 0.5  # tighten
            regime = "low_vol"
        else:
            # Normal volatility: use original parameters
            size_factor = 1.0
            adjusted_stop_multiplier = self.stop_multiplier
            regime = "normal_vol"

        # Adjust the prediction's probability and confidence based on volatility
        # Higher uncertainty in high vol -> lower confidence
        # Lower uncertainty in low vol -> higher confidence
        original_confidence = wrapped_decision.confidence
        if regime == "high_vol":
            adjusted_confidence = max(0.1, original_confidence * 0.7)
        elif regime == "low_vol":
            adjusted_confidence = min(0.9, original_confidence * 1.2)
        else:
            adjusted_confidence = original_confidence

        # Adjust probability toward 0.5 (uncertainty) in high vol
        if regime == "high_vol":
            # Pull probability toward 0.5 (neutral)
            original_prob = wrapped_decision.probability
            adjusted_probability = 0.5 + (original_prob - 0.5) * 0.8
        elif regime == "low_vol":
            # Push probability away from 0.5 (more conviction)
            original_prob = wrapped_decision.probability
            adjusted_probability = 0.5 + (original_prob - 0.5) * 1.1
        else:
            adjusted_probability = wrapped_decision.probability

        # Adjust position size / risk in diagnostics
        diagnostics = dict(wrapped_decision.diagnostics)
        diagnostics["atr"] = last_atr
        diagnostics["atr_pct"] = atr_pct
        diagnostics["vol_regime"] = regime
        diagnostics["size_factor"] = size_factor
        diagnostics["adjusted_stop_multiplier"] = adjusted_stop_multiplier

        latest_candle = candles[-1]

        rationale = (
            f"Volatility-aware strategy: {wrapped_decision.rationale}; "
            f"vol regime={regime}, atr_pct={atr_pct:.2%}, "
            f"size_factor={size_factor:.2f}, adjusted_conf={adjusted_confidence:.2f}, "
            f"adjusted_prob={adjusted_probability:.2f}"
        )

        return safe_prediction(
            symbol=latest_candle.symbol,
            timeframe=latest_candle.timeframe,
            direction=wrapped_decision.direction,
            probability=adjusted_probability,
            confidence=adjusted_confidence,
            rationale=rationale,
            engine="volatility_aware_strategy",
            diagnostics=diagnostics,
        )