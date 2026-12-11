"""Regime-switching strategy for ATLAS.

Selects among different strategy families based on the current market regime.
Uses the detect_regime function to classify the market and chooses the most
appropriate strategy for the current conditions.

 - Regime detection: uses ATR, efficiency ratio and EMAs
 - Strategy mapping:
   - trend_up: trend following
   - trend_down: trend following (short)
   - range: mean reversion
   - volatile: reduced exposure, defensive positioning
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from atlas.intelligence.base import Prediction
from atlas.intelligence.regime import detect_regime
from atlas.models import Candle
from atlas.wfvalid.strategy_interface import StrategyInterface


class RegimeSwitchingStrategy(StrategyInterface):
    """Regime-switching strategy that selects among strategy families.

    Maps market regimes to appropriate strategy configurations.

    Parameters:
    - strategies: dict mapping Regime to StrategyInterface
    - default_strategy: StrategyInterface  - used when regime is unknown
    - min_bars: int, default 30          — minimum candles for regime detection
    """

    def __init__(
        self,
        *,
        strategies: dict,
        default_strategy,
        min_bars: int = 30,
    ) -> None:
        if not isinstance(strategies, dict):
            raise TypeError("strategies must be a dict mapping Regime to StrategyInterface")
        for regime, strat in strategies.items():
            if not isinstance(strat, StrategyInterface):
                raise TypeError(f"strategy for regime {regime} must implement StrategyInterface")
        if default_strategy is not None and not isinstance(default_strategy, StrategyInterface):
            raise TypeError("default_strategy must implement StrategyInterface")
        if min_bars < 1:
            raise ValueError("min_bars must be >= 1")
        self.strategies = strategies
        self.default_strategy = default_strategy
        self.min_bars = min_bars

    # ------------------------------------------------------------------
    # Core decide method
    # ------------------------------------------------------------------
    def decide(self, candles: Sequence[Candle]) -> Prediction | None:
        if len(candles) < self.min_bars:
            return None

        # Detect regime
        regime = detect_regime(candles)
        if regime is None:
            # Not enough data for regime detection; use default strategy
            selected_strategy = self.default_strategy
        else:
            # Select strategy for this regime
            regime_enum = regime.regime
            if regime_enum in self.strategies:
                selected_strategy = self.strategies[regime_enum]
            elif self.default_strategy is not None:
                selected_strategy = self.default_strategy
            else:
                return None

        # Get decision from selected strategy
        decision = selected_strategy.decide(candles)
        if decision is None:
            return None

        # Predictions are immutable: rebuild with regime diagnostics attached
        # instead of mutating the frozen dataclass.
        diagnostics = dict(decision.diagnostics or {})
        if regime is not None:
            diagnostics["regime_efficiency"] = regime.efficiency
            diagnostics["regime_atr_pct"] = regime.atr_pct
        regime_label = regime.regime.value if regime is not None else "unknown"

        return replace(
            decision,
            rationale=f"Regime {regime_label.upper()}: {decision.rationale}",
            regime=regime_label,
            diagnostics=diagnostics,
        )
