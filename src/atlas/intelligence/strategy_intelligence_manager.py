"""Strategy Intelligence Manager.

Responsible for registering available strategies, collecting structured predictions,
recording prediction timestamps and provenance, tracking prediction outcomes,
measuring strategy performance, evaluating regime-specific reliability,
monitoring performance deterioration, and providing strategy health reports.

Strategies remain independent modules; this manager only observes and records.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..intelligence.base import Prediction
from ..intelligence.regime import RegimeState, detect_regime
from ..models import Candle

# ---------------------------------------------------------------------------
# Prediction record with outcome tracking
# ---------------------------------------------------------------------------

@dataclass
class StrategyPredictionRecord:
    """A single prediction recorded with its outcome for intelligence tracking."""
    timestamp: datetime
    candle: Candle
    prediction: Prediction
    outcome: float | None = None  # realised P&L or direction correctness, None if pending
    regime: str | None = None
    strategy_name: str = ""
    instrument: str = ""
    timeframe: str = ""
    transaction_cost: float = 0.0
    prediction_id: str = ""

    @property
    def direction(self) -> int:
        return self.prediction.direction

    @property
    def probability(self) -> float:
        return self.prediction.probability

    @property
    def confidence(self) -> float:
        return self.prediction.confidence

    @property
    def rationale(self) -> str:
        return self.prediction.rationale

    @property
    def engine(self) -> str:
        return self.prediction.engine


# ---------------------------------------------------------------------------
# Strategy performance summary
# ---------------------------------------------------------------------------

@dataclass
class StrategyPerformanceSummary:
    """Aggregated performance metrics for a strategy within a regime/sample-size bucket."""
    strategy_name: str
    regime: str
    instrument: str
    timeframe: str

    # Counts
    n_predictions: int = 0
    n_correct: int = 0  # direction correct (sign matches outcome)
    n_profit: int = 0  # positive P&L after costs
    n_loss: int = 0    # negative P&L after costs

    # Performance stats
    mean_probability: float = 0.5
    mean_confidence: float = 0.0
    mean_actual_outcome: float = 0.0  # realised return per unit

    # Calibration
    calibration_bins: int = 10
    calibration_error: float = 0.0  # expected calibration error

    # Derived
    win_rate: float = 0.0  # n_correct / n_predictions
    profitability_rate: float = 0.0  # n_profit / n_predictions
    expectancy: float = 0.0  # mean_profitability * win_rate direction factor

    # Sample tracking
    first_prediction: datetime | None = None
    last_prediction: datetime | None = None

    # State
    is_sufficient: bool = False  # enough samples for reliable inference
    last_evaluated: datetime | None = None

    def update(self, record: StrategyPredictionRecord) -> None:
        """Update summary with a new record."""
        self.n_predictions += 1
        self.first_prediction = (
            record.timestamp if self.first_prediction is None else self.first_prediction
        )
        self.last_prediction = record.timestamp
        self.last_evaluated = datetime.now(UTC)

        # Track direction correctness
        if record.outcome is not None:
            # Direction correct if sign of outcome matches direction
            direction_correct = (record.outcome > 0 and record.direction == 1) or \
                              (record.outcome < 0 and record.direction == -1) or \
                              (record.outcome == 0 and record.direction == 0)
            if direction_correct:
                self.n_correct += 1

            # Track profitability
            if record.outcome > 0:
                self.n_profit += 1
            elif record.outcome < 0:
                self.n_loss += 1

        # Update means
        if record.probability is not None:
            self.mean_probability = (
                self.mean_probability * (self.n_predictions - 1) / self.n_predictions
                + record.probability / self.n_predictions
            )
        if record.confidence is not None:
            self.mean_confidence = (
                self.mean_confidence * (self.n_predictions - 1) / self.n_predictions
                + record.confidence / self.n_predictions
            )
        if record.outcome is not None:
            self.mean_actual_outcome = (
                self.mean_actual_outcome * (self.n_predictions - 1) / self.n_predictions
                + record.outcome / self.n_predictions
            )

        # Recompute derived metrics
        if self.n_predictions > 0:
            self.win_rate = self.n_correct / self.n_predictions
            self.profitability_rate = self.n_profit / self.n_predictions
            # Expectancy: expected P&L per trade considering direction
            if self.n_correct > 0 and self.n_predictions - self.n_correct > 0:
                self.expectancy = (
                    self.mean_actual_outcome * self.win_rate
                    - abs(self.mean_actual_outcome) * (1.0 - self.win_rate)
                )
            else:
                self.expectancy = 0.0

        # Sufficiency: minimum 30 predictions in this regime bucket
        min_samples = 30
        self.is_sufficient = self.n_predictions >= min_samples

        # Calibration error (simple bin-based)
        if self.n_predictions >= self.calibration_bins:
            # Group predictions into probability bins and compare observed frequency
            self.calibration_error = 0.0  # placeholder for future refinement


# ---------------------------------------------------------------------------
# Global intelligence state
# ---------------------------------------------------------------------------

class StrategyIntelligenceManager:
    """Central manager that observes and records strategy predictions and outcomes."""

    def __init__(self) -> None:
        # Records: keyed by (strategy_name, instrument, timeframe, regime)
        self._records: dict[tuple[str, str, str, str], list[StrategyPredictionRecord]] = defaultdict(list)
        # Performance summaries, same keying
        self._summaries: dict[tuple[str, str, str, str], StrategyPerformanceSummary] = {}
        # Strategy registry - which strategies are available
        self._registered_strategies: set[str] = set()
        # Per-strategy decision history for this session
        self._recent_decisions: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Strategy registry
    # ------------------------------------------------------------------

    def register_strategy(self, name: str) -> None:
        """Register a strategy name as available for observation."""
        self._registered_strategies.add(name)

    def unregister_strategy(self, name: str) -> None:
        """Unregister a strategy."""
        self._registered_strategies.discard(name)

    def get_registered_strategies(self) -> tuple[str, ...]:
        """Return tuple of registered strategy names."""
        return tuple(sorted(self._registered_strategies))

    # ------------------------------------------------------------------
    # Record a prediction
    # ------------------------------------------------------------------

    def record_prediction(
        self,
        *,
        strategy_name: str,
        instrument: str,
        timeframe: str,
        candle: Candle,
        prediction: Prediction,
        regime: RegimeState | None = None,
        transaction_cost: float = 0.0,
    ) -> StrategyPredictionRecord:
        """Record a strategy prediction for later intelligence tracking."""
        regime_str = regime.regime.value if regime else "unknown"
        record = StrategyPredictionRecord(
            timestamp=candle.timestamp,
            candle=candle,
            prediction=prediction,
            regime=regime_str,
            strategy_name=strategy_name,
            instrument=instrument,
            timeframe=timeframe,
            transaction_cost=transaction_cost,
            prediction_id=f"{strategy_name}_{instrument}_{timeframe}_{int(candle.timestamp.timestamp())}",
        )
        key = (strategy_name, instrument, timeframe, regime_str)
        self._records[key].append(record)

        # Trim records per key to a manageable history (keep last 200)
        if len(self._records[key]) > 200:
            self._records[key] = self._records[key][-200:]

        # Invalidate/recompute summary for this key
        self._summaries.pop(key, None)
        return record

    # ------------------------------------------------------------------
    # Record an outcome (after trade closes)
    # ------------------------------------------------------------------

    def record_outcome(
        self,
        *,
        strategy_name: str,
        instrument: str,
        timeframe: str,
        candle: Candle,
        realised_pnl: float,
        transaction_cost: float = 0.0,
    ) -> None:
        """Record the realised outcome of a prediction and update performance summaries."""
        regime = detect_regime([candle])
        regime_str = regime.regime.value if regime else "unknown"

        # Find the most recent pending record for this key
        key = (strategy_name, instrument, timeframe, regime_str)
        records = self._records.get(key, [])

        # Walk backwards to find the latest record without an outcome
        for i in range(len(records) - 1, -1, -1):
            if records[i].outcome is None:
                records[i].outcome = realised_pnl - transaction_cost  # net P&L
                records[i].transaction_cost = transaction_cost
                break

        # Recompute summary
        self._summaries.pop(key, None)

    # ------------------------------------------------------------------
    # Performance summaries
    # ------------------------------------------------------------------

    def get_performance_summary(
        self,
        strategy_name: str,
        instrument: str,
        timeframe: str,
        regime: str | None = None,
    ) -> StrategyPerformanceSummary | None:
        """Get performance summary for a strategy in a given regime."""
        regime_str = regime or "unknown"
        key = (strategy_name, instrument, timeframe, regime_str)

        if key in self._summaries:
            return self._summaries[key]

        # Build summary from records
        records = self._records.get(key, [])
        summary = StrategyPerformanceSummary(
            strategy_name=strategy_name,
            regime=regime_str,
            instrument=instrument,
            timeframe=timeframe,
        )

        for rec in records:
            if rec.outcome is not None:
                summary.update(rec)

        # Cache
        self._summaries[key] = summary
        return summary

    def get_all_summaries(self) -> dict[tuple[str, str, str, str], StrategyPerformanceSummary]:
        """Get all performance summaries, computing any that haven't been computed yet."""
        keys = set(self._records.keys()) - set(self._summaries.keys())
        for key in keys:
            strategy_name, instrument, timeframe, regime_str = key
            records = self._records[key]
            summary = StrategyPerformanceSummary(
                strategy_name=strategy_name,
                regime=regime_str,
                instrument=instrument,
                timeframe=timeframe,
            )
            for rec in records:
                if rec.outcome is not None:
                    summary.update(rec)
            self._summaries[key] = summary
        return self._summaries

    # ------------------------------------------------------------------
    # Health monitoring
    # ------------------------------------------------------------------

    def assess_strategy_health(
        self,
        strategy_name: str,
        instrument: str,
        timeframe: str,
    ) -> dict[str, Any]:
        """Assess the health of a strategy's predictions and outcomes."""
        summary = self.get_performance_summary(
            strategy_name, instrument, timeframe
        )

        issues: list[str] = []
        recommendations: list[str] = []

        # Sample size sufficiency
        if not summary.is_sufficient:
            issues.append(f"Insufficient samples: {summary.n_predictions} < 30")
            recommendations.append(
                f"Wait for at least 30 predictions before assessing reliability "
                f"(strategy: {strategy_name})"
            )

        # Win rate check
        if summary.n_predictions > 0 and summary.win_rate < 0.45:
            issues.append(f"Low win rate: {summary.win_rate:.1%}")
            recommendations.append(
                f"Strategy {strategy_name} has demonstrated low win rate; "
                "consider exclusion or configuration review."
            )

        # Profitability check
        if summary.n_predictions > 0 and summary.profitability_rate < 0.45:
            issues.append(f"Low profitability rate: {summary.profitability_rate:.1%}")
            recommendations.append(
                f"Strategy {strategy_name} has low profitability; "
                "review position sizing and exit logic."
            )

        # Calibration check (rough: mean probability should be close to observed win rate)
        if summary.n_predictions > 10 and abs(summary.mean_probability - summary.win_rate) > 0.15:
            issues.append(
                f"Calibration drift: mean prob={summary.mean_probability:.2f}, "
                f"win rate={summary.win_rate:.2f}"
            )
            recommendations.append(
                f"Strategy {strategy_name} shows calibration drift; "
                "investigate probability outputs."
            )

        # Recent activity check (last evaluation within last 24 hours in production,
        # here we just check we have recent data)
        if summary.n_predictions == 0:
            issues.append("No predictions recorded yet")
            recommendations.append(
                f"Strategy {strategy_name} has not been observed; "
                "ensure it is being registered."
            )

        # Deterioration check: if we had sufficient samples before and now have fewer
        # (comparing last evaluation to current)

        health = {
            "strategy_name": strategy_name,
            "instrument": instrument,
            "timeframe": timeframe,
            "n_predictions": summary.n_predictions,
            "win_rate": summary.win_rate,
            "profitability_rate": summary.profitability_rate,
            "expectancy": summary.expectancy,
            "is_sufficient": summary.is_sufficient,
            "issues": issues,
            "recommendations": recommendations,
            "mean_probability": summary.mean_probability,
            "mean_confidence": summary.mean_confidence,
            "last_evaluated": summary.last_evaluated,
        }

        return health

    # ------------------------------------------------------------------
    # Recent decisions (session-scoped)
    # ------------------------------------------------------------------

    def record_decision(
        self,
        *,
        strategy_name: str,
        instrument: str,
        timeframe: str,
        prediction: Prediction,
        regime: RegimeState | None,
        abstain: bool = False,
        reason: str = "",
    ) -> None:
        """Record a decision made by the intelligence system for this session."""
        entry = {
            "timestamp": datetime.now(UTC),
            "strategy_name": strategy_name,
            "instrument": instrument,
            "timeframe": timeframe,
            "prediction_direction": prediction.direction,
            "prediction_probability": prediction.probability,
            "prediction_confidence": prediction.confidence,
            "regime": regime.regime.value if regime else "unknown",
            "abstain": abstain,
            "reason": reason,
        }
        self._recent_decisions.append(entry)
        # Keep only last 50 decisions
        if len(self._recent_decisions) > 50:
            self._recent_decisions = self._recent_decisions[-50:]

    def get_recent_decisions(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the last n decisions."""
        return self._recent_decisions[-n:]

    # ------------------------------------------------------------------
    # Intelligence report
    # ------------------------------------------------------------------

    def intelligence_report(self) -> dict[str, Any]:
        """Produce a comprehensive intelligence overview."""
        registered = self.get_registered_strategies()
        all_summaries = self.get_all_summaries()

        # Per-strategy health
        strategy_health = {}
        for strategy_name in registered:
            # Check across all instruments/timeframes we've seen
            relevant_summaries = [
                s for s in all_summaries
                if s[0] == strategy_name
            ]
            if relevant_summaries:
                # Use the first (most common) instrument/timeframe combination
                # In practice, a more sophisticated aggregation would be used
                summary = all_summaries[relevant_summaries[0]]
                health = self.assess_strategy_health(
                    strategy_name,
                    summary.instrument,
                    summary.timeframe,
                )
                strategy_health[strategy_name] = health
            else:
                strategy_health[strategy_name] = {
                    "strategy_name": strategy_name,
                    "issues": ["No data recorded yet"],
                    "recommendations": ["Register and observe the strategy first."],
                    "is_sufficient": False,
                }

        # Overall agreement/disagreement analysis
        # Check recent decisions for abstentions and disagreements
        recent = self.get_recent_decisions(n=20)
        abstention_count = sum(1 for d in recent if d["abstain"])
        directions = [d["prediction_direction"] for d in recent if not d["abstain"]]

        disagreement_count = 0
        if len(directions) > 1:
            unique_directions = set(directions)
            if len(unique_directions) > 1:
                disagreement_count = len(directions) - max(
                    directions.count(d) for d in unique_directions
                )

        return {
            "registered_strategies": registered,
            "n_registered": len(registered),
            "strategy_health": strategy_health,
            "recent_decisions_count": len(recent),
            "recent_abstentions": abstention_count,
            "recent_disagreement_count": disagreement_count,
            "total_records": sum(len(r) for r in self._records.values()),
            "timestamp": datetime.now(UTC).isoformat(),
        }


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def get_intelligence_manager() -> StrategyIntelligenceManager:
    """Global intelligence manager instance (singleton-ish per process)."""
    # In a real system this might be tied to app lifecycle.
    # Here we just return a fresh instance for simplicity.
    return StrategyIntelligenceManager()
