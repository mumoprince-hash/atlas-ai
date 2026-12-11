"""Adaptive ensemble for ATLAS.

Combines predictions from available strategies using out-of-sample historical
performance for weighting.  Does not use future information or final test-fold
performance when selecting weights.

Key design goals:
- Conservative weight changes (prevents sudden unstable adjustments).
- Minimum sample requirements before weights are used.
- disagreement and prediction dispersion measurement.
- Neutral predictions and abstention when evidence is insufficient.
- Records the contribution of each strategy.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

logger = logging.getLogger(__name__)

from ..intelligence.base import Prediction, neutral_prediction
from ..intelligence.regime import RegimeState, detect_regime
from ..intelligence.strategy_intelligence_manager import (
    StrategyIntelligenceManager,
    StrategyPerformanceSummary,
    StrategyPredictionRecord,
)
from ..models import Candle

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveEnsembleConfig:
    """Configuration for the adaptive ensemble."""

    # Minimum number of historical predictions per strategy before weights are used
    min_history: int = 30

    # Minimum number of predictions in a regime bucket before regime-specific weights
    min_history_by_regime: int = 20

    # Weight change conservatism: new weights must be within this fraction
    # of the old weights (0.0 = no change, 1.0 = full replacement).
    # A value like 0.3 means weights can change at most 30% per update.
    weight_change_fraction: float = 0.30

    # Minimum total weight for any single strategy (prevents one strategy dominating)
    weight_floor: float = 0.05

    # Maximum total weight for any single strategy (prevents one strategy dominating)
    weight_ceiling: float = 0.50

    # How many most recent folds/periods to consider for weight adaptation
    recent_periods: int = 10

    # If dispersion (disagreement) exceeds this threshold, recommend abstention
    max_dispersion_for_abstention: float = 0.20

    # If prediction probability edge (deviation from 0.5) is below this,
    # the ensemble is unconfident
    min_probability_edge: float = 0.05

    # Whether to use regime-specific weights
    use_regime_specific_weights: bool = True


# ---------------------------------------------------------------------------
# Adaptive weight manager
# ---------------------------------------------------------------------------

@dataclass
class StrategyWeights:
    """Current adaptive weights for each strategy."""

    # Maps strategy name -> weight (0.0 to 1.0, sum doesn't need to be 1.0
    # as the ensemble normalises)
    weights: dict[str, float] = field(default_factory=dict)

    # Maps strategy name -> last update timestamp
    last_update: dict[str, datetime] = field(default_factory=dict)

    # Maps strategy name -> history of past weights (for change detection)
    weight_history: dict[str, list[float]] = field(default_factory=dict)

    # Whether a strategy is currently excluded
    excluded: dict[str, bool] = field(default_factory=dict)

    def is_excluded(self, strategy: str) -> bool:
        return self.excluded.get(strategy, False)

    def set_excluded(self, strategy: str, excluded: bool) -> None:
        self.excluded[strategy] = excluded

    def get_weight(self, strategy: str, floor: float | None = None, ceiling: float | None = None) -> float:
        w = self.weights.get(strategy, 0.0)
        floor = floor or self.weight_floor
        ceiling = ceiling or self.weight_ceiling
        return max(floor, min(ceiling, w))

    def total_weight(self) -> float:
        return sum(self.weights.values())

    def normalize(self) -> None:
        """Normalise weights so they sum to total_weight (or redistribute if all zero)."""
        total = self.total_weight()
        if total > 0:
            for s in self.weights:
                self.weights[s] = self.weights[s] / total
        # If total is 0, weights stay at 0; the ensemble will abstain.


# ---------------------------------------------------------------------------
# Adaptive Ensemble
# ---------------------------------------------------------------------------

class AdaptiveEnsemble:
    """Adaptive ensemble that combines strategy predictions using learned weights.

    Weights are derived from out-of-sample historical performance tracked by the
    StrategyIntelligenceManager.  The ensemble does not use future information
    or test-fold performance.
    """

    def __init__(
        self,
        *,
        config: AdaptiveEnsembleConfig = None,
        intelligence_manager: StrategyIntelligenceManager = None,
    ) -> None:
        self.config = config or AdaptiveEnsembleConfig()
        self.intelligence_manager = intelligence_manager or get_intelligence_manager()
        self.weights = StrategyWeights()
        self._last_combined_probability: float | None = None
        self._last_combined_direction: int | None = None

    # ------------------------------------------------------------------
    # Weight adaptation
    # ------------------------------------------------------------------

    def adapt_weights(
        self,
        *,
        instrument: str,
        timeframe: str,
    ) -> None:
        """Adapt strategy weights based on historical performance.

        This examines the intelligence manager's records for the given instrument/timeframe
        and adjusts weights accordingly.  Designed to be called after a batch of
        predictions and outcomes have been recorded.
        """
        # Collect performance summaries for each registered strategy
        registered = self.intelligence_manager.get_registered_strategies()
        now = datetime.now(UTC)

        for strategy_name in registered:
            summary = self.intelligence_manager.get_performance_summary(
                strategy_name, instrument, timeframe
            )

            # Check sample sufficiency
            if not summary.is_sufficient:
                # Not enough data; keep or set weight to zero (exclude)
                if strategy_name in self.weights.weights:
                    # Gradually reduce weight if becoming insufficient
                    old = self.weights.weights[strategy_name]
                    self.weights.weights[strategy_name] = max(
                        self.config.weight_floor,
                        old * 0.5,  # halve every adaptation until sufficient
                    )
                    self.weights.last_update[strategy_name] = now
                    self.weights.weight_history[strategy_name].append(
                        self.weights.weights[strategy_name]
                    )
                    if len(self.weights.weight_history[strategy_name]) > self.config.recent_periods:
                        self.weights.weight_history[strategy_name] = (
                            self.weights.weight_history[strategy_name][-self.config.recent_periods:]
                        )
                else:
                    # Ensure exclusion flag is set
                    self.weights.set_excluded(strategy_name, True)
                continue

            # Strategy has sufficient data; compute weight based on performance
            # Use a combination of win rate, profitability rate, and calibration
            weight = self._compute_strategy_weight(summary)

            # Apply conservatism: limit how much the weight can change
            old_weight = self.weights.weights.get(strategy_name, 0.0)
            weight_change = abs(weight - old_weight)
            max_allowed_change = max(old_weight, self.config.weight_floor) * self.config.weight_change_fraction

            if old_weight > 0 and weight_change > max_allowed_change:
                # Adjust toward old weight direction
                if weight > old_weight:
                    weight = old_weight + max_allowed_change
                else:
                    weight = old_weight - max_allowed_change

            # Enforce floors and ceilings
            weight = max(self.config.weight_floor, min(self.config.weight_ceiling, weight))

            # Set the weight
            self.weights.weights[strategy_name] = weight
            self.weights.last_update[strategy_name] = now
            self.weights.weight_history[strategy_name].append(weight)
            self.weights.set_excluded(strategy_name, False)

            # Trim history
            wh = self.weights.weight_history.get(strategy_name, [])
            if len(wh) > self.config.recent_periods:
                self.weights.weight_history[strategy_name] = wh[-self.config.recent_periods:]

    def _compute_strategy_weight(self, summary: StrategyPerformanceSummary) -> float:
        """Compute a weight in [0, 1] based on a strategy's performance summary.

        The weight is a function of:
        - win_rate: direction correctness
        - profitability_rate: positive P&L after costs
        - expectancy: expected P&L per trade
        - calibration: how well probability matches observed frequency
        """
        # Base weight from win rate and profitability
        win_contribution = summary.win_rate  # 0.0 to 1.0
        profit_contribution = summary.profitability_rate  # 0.0 to 1.0

        # Expectancy adjusts the weight up or down
        # Positive expectancy increases weight, negative decreases it
        expectancy_adjustment = 0.0
        if abs(summary.expectancy) > 0.01:
            # Normalise expectancy to approximately [-0.5, 0.5] range
            # We don't know the exact scale, so use a soft adjustment
            expectancy_adjustment = max(-0.3, min(0.3, summary.expectancy * 10))

        # Calibration check: if mean probability is far from win rate, reduce confidence
        calibration_penalty = 0.0
        if summary.n_predictions >= 30:
            prob_diff = abs(summary.mean_probability - summary.win_rate)
            if prob_diff > 0.2:
                # Significant miscalibration; penalty proportional to difference
                calibration_penalty = min(0.3, prob_diff * 1.5)

        # Combine contributions: weighted average
        # win_rate and profitability_rate get equal weight; expectancy and calibration adjust
        raw_weight = (win_contribution * 0.4 + profit_contribution * 0.4 + expectancy_adjustment)
        raw_weight = max(0.0, min(1.0, raw_weight))  # clamp to [0, 1]

        # Apply calibration penalty
        final_weight = raw_weight - calibration_penalty
        final_weight = max(self.config.weight_floor, min(self.config.weight_ceiling, final_weight))

        # Ensure minimum floor
        final_weight = max(final_weight, self.config.weight_floor)

        return final_weight

    # ------------------------------------------------------------------
    # Combine predictions
    # ------------------------------------------------------------------

    def combine(
        self,
        *,
        predictions: list[Prediction],
        instruments: list[str],
        timeframe: str,
        candles: Sequence[Candle] | None = None,
    ) -> Prediction:
        """Combine strategy predictions using adaptive weights.

        Does not use future information.  Weights are adapted based on historical
        performance tracked by the intelligence manager.

        Returns a neutral prediction if evidence is insufficient or dispersion
        is too high (abstention).
        """
        if not predictions:
            return neutral_prediction(
                symbol=instruments[0] if instruments else "unknown",
                timeframe=timeframe,
                engine="adaptive_ensemble",
                rationale="no predictions provided",
                as_of=datetime.now(UTC),
            )

        # Ensure we have at least one valid prediction
        usable = [p for p in predictions if p is not None and direction_valid(p.direction)]
        if not usable:
            return neutral_prediction(
                symbol=instruments[0] if instruments else "unknown",
                timeframe=timeframe,
                engine="adaptive_ensemble",
                rationale="no valid predictions",
                as_of=datetime.now(UTC),
            )

        # Detect regime if we have candles
        regime = None
        if candles and len(candles) >= 10:
            try:
                regime = detect_regime(list(candles))
            except Exception as e:  # noqa: BLE001 - Broad catch: regime detection fallback; exception preserved via logging
                logger.warning(f"Regime detection failed: {e}")
                regime = None

        # Adapt weights based on historical performance
        # Use the first instrument for weight adaptation (in practice, each instrument
        # would have its own weights)
        target_instrument = instruments[0] if instruments else "unknown"
        self.adapt_weights(
            instrument=target_instrument,
            timeframe=timeframe,
        )

        # Build strategy -> weight mapping, excluding excluded strategies
        strategy_weights: dict[str, float] = {}
        for p in usable:
            strat = p.engine
            # Skip excluded strategies
            if self.weights.is_excluded(strat):
                continue
            # Ensure we have a weight for this strategy
            if strat not in self.weights.weights:
                # Default neutral weight
                self.weights.weights[strat] = 0.05  # minimum floor
            strategy_weights[strat] = self.weights.get_weight(strat)

        # If all strategies are excluded or have zero effective weight, abstain
        if not strategy_weights or all(w <= 0 for w in strategy_weights.values()):
            return neutral_prediction(
                symbol=instruments[0] if instruments else "unknown",
                timeframe=timeframe,
                engine="adaptive_ensemble",
                rationale="all strategies excluded or insufficient weight",
                as_of=datetime.now(UTC),
            )

        # Compute weighted combination
        # Sort by weight for deterministic processing
        sorted(strategy_weights.items(), key=lambda x: x[0])

        total_weight = sum(strategy_weights.values())

        if total_weight <= 0:
            # No usable weights; fall back to equal minimal weights
            n_valid = len(strategy_weights)
            if n_valid > 0:
                equal_weight = 1.0 / n_valid
                for strat in strategy_weights:
                    strategy_weights[strat] = equal_weight
                total_weight = equal_weight * n_valid

        # Weighted average probability
        weighted_probability_sum = 0.0
        weighted_confidence_sum = 0.0
        dispersion_sum = 0.0

        for strat, weight in strategy_weights.items():
            # Find the prediction from this strategy
            pred = self._find_prediction_by_engine(usable, strat)
            if pred is None:
                continue

            # Weight contributes to probability and confidence
            weighted_probability_sum += weight * pred.probability
            weighted_confidence_sum += weight * pred.confidence

            # Compute dispersion (absolute difference from weighted probability)
            if weighted_probability_sum > 0:
                dispersion_sum += weight * abs(pred.probability - (weighted_probability_sum / total_weight))

        if total_weight > 0:
            final_probability = weighted_probability_sum / total_weight
            final_confidence = weighted_confidence_sum / total_weight
        else:
            final_probability = 0.5
            final_confidence = 0.0

        # Compute dispersion metric
        if len(strategy_weights) > 1:
            # Average dispersion across strategies
            avg_dispersion = dispersion_sum / len(strategy_weights)
        else:
            avg_dispersion = 0.0

        # Determine direction
        abs(final_probability - 0.5)
        if final_probability >= 0.5 + self.config.min_probability_edge and final_confidence > 0:
            direction = 1  # long
        elif final_probability <= 0.5 - self.config.min_probability_edge and final_confidence > 0:
            direction = -1  # short
        else:
            direction = 0  # neutral / abstain

        # Check dispersion-based abstention
        if avg_dispersion > self.config.max_dispersion_for_abstention:
            # High disagreement among strategies; recommend abstention
            direction = 0
            final_probability = 0.5
            final_confidence = 0.0

        # Build diagnostics
        diagnostics = {
            "ensemble_probability": final_probability,
            "ensemble_confidence": final_confidence,
            "dispersion": avg_dispersion,
            "n_strategies": len(strategy_weights),
            "weight_breakdown": {strat: w for strat, w in strategy_weights.items()},
            "regime": regime.regime.value if regime else "unknown",
            "probability_edge": abs(final_probability - 0.5),
        }

        # Add regime-specific diagnostics if available
        if regime:
            diagnostics["regime_efficiency"] = regime.efficiency
            diagnostics["regime_atr_pct"] = regime.atr_pct

        # Rationale
        strategy_names = [strat for strat in strategy_weights]
        rationale_parts = [f"ensemble P(up)={final_probability:.2f}"]
        if strategy_names:
            rationale_parts.append(f"strategies={','.join(strategy_names)}")
        if regime:
            rationale_parts.append(f"regime={regime.regime.value}")
        if avg_dispersion > 0.1:
            rationale_parts.append(f"dispersion={avg_dispersion:.2f}")
        rationale = "; ".join(rationale_parts)

        # Record the combination for intelligence tracking
        self._record_combination(
            predictions=usable,
            strategy_weights=strategy_weights,
            final_probability=final_probability,
            final_direction=direction,
            avg_dispersion=avg_dispersion,
            regime=regime,
        )

        return Prediction(
            symbol=instruments[0] if instruments else "unknown",
            timeframe=timeframe,
            engine="adaptive_ensemble",
            direction=direction,
            probability=final_probability,
            confidence=final_confidence,
            horizon_bars=1,
            rationale=rationale,
            as_of=datetime.now(UTC),
            regime=regime.regime.value if regime else "unknown",
            diagnostics=diagnostics,
        )

    def _find_prediction_by_engine(
        self, predictions: list[Prediction], engine_name: str
    ) -> Prediction | None:
        """Find a prediction from a specific engine/strategy."""
        for p in predictions:
            if p.engine == engine_name:
                return p
        return None

    def _record_combination(
        self,
        predictions: list[Prediction],
        strategy_weights: dict[str, float],
        final_probability: float,
        final_direction: int,
        avg_dispersion: float,
        regime: RegimeState | None,
    ) -> None:
        """Record the ensemble combination for later intelligence analysis.

        This is called after each combine() to build up the historical record
        that future weight adaptation will use.
        """
        # Record each strategy's contribution
        for p in predictions:
            strat = p.engine
            weight = strategy_weights.get(strat, 0.0)
            # Record a prediction-like entry with the ensemble outcome
            # In a real system, this would be linked to actual realised outcomes
            StrategyPredictionRecord(
                timestamp=datetime.now(UTC),
                candle=None,  # no candle at ensemble level
                prediction=p,
                outcome=None,  # will be filled when trade closes
                regime=regime.regime.value if regime else "unknown",
                strategy_name=strat,
                instrument=p.symbol,
                timeframe=p.timeframe,
                transaction_cost=0.0,
                # Encode the ensemble result in diagnostics
                diagnostics={
                    "ensemble_probability": final_probability,
                    "ensemble_direction": final_direction,
                    "ensemble_weight": weight,
                    "ensemble_dispersion": avg_dispersion,
                },
            )
            # Store in the global intelligence manager
            self.intelligence_manager.record_prediction(
                strategy_name=strat,
                instrument=p.symbol,
                timeframe=p.timeframe,
                candle=None,  # ensemble-level, no specific candle
                prediction=p,
                regime=regime,
                transaction_cost=0.0,
            )

    # ------------------------------------------------------------------
    # Abstention decision
    # ------------------------------------------------------------------

    def should_abstain(
        self,
        *,
        instrument: str,
        timeframe: str,
        predictions: list[Prediction],
    ) -> tuple[bool, str]:
        """Determine if the ensemble should abstain from making a recommendation.

        Returns (should_abstain, reason).
        """
        if not predictions:
            return True, "no predictions provided"

        # Check dispersion (disagreement)
        directions = [p.direction for p in predictions if p.direction != 0]
        if len(directions) > 1:
            # Count direction frequencies
            dir_counts: dict[int, int] = {}
            for d in directions:
                dir_counts[d] = dir_counts.get(d, 0) + 1
            majority_dir = max(dir_counts, key=dir_counts.get)
            majority_fraction = dir_counts[majority_dir] / len(directions)

            # If no clear majority, abstain
            if majority_fraction < 0.6:
                return True, f"high strategy disagreement: majority {majority_fraction:.0%}"

        # Check if enough strategies have sufficient historical data
        registered = self.intelligence_manager.get_registered_strategies()
        data_sufficient = 0
        for p in predictions:
            strat = p.engine
            if strat in registered:
                summary = self.intelligence_manager.get_performance_summary(
                    strat, instrument, timeframe
                )
                if summary.is_sufficient:
                    data_sufficient += 1

        if data_sufficient < len(predictions) * 0.5:
            # Less than half have sufficient data
            return True, f"insufficient historical data: {data_sufficient}/{len(predictions)} strategies sufficient"

        # Check probability edge
        probs = [p.probability for p in predictions if 0 < p.probability < 1]
        if probs:
            avg_prob = sum(probs) / len(probs)
            edge = min(abs(avg_prob - 0.5), 0.5)
            if edge < self.config.min_probability_edge:
                return True, f"low probability edge: {edge:.3f} < {self.config.min_probability_edge:.3f}"

        return False, ""


def direction_valid(direction: int) -> bool:
    """Check if a direction value is valid (-1, 0, 1)."""
    return direction in (-1, 0, 1)


def get_intelligence_manager() -> StrategyIntelligenceManager:
    """Global intelligence manager instance."""
    from ..intelligence.strategy_intelligence_manager import (
        StrategyIntelligenceManager as _Manager,
    )
    return _Manager()
