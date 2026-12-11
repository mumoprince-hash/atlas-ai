"""Robustness testing for competition competitors.

Includes rolling-window evaluation, transaction-cost sensitivity,
slippage sensitivity, missing-data sensitivity and regime-specific
evaluation. Clearly distinguishes actual historical evaluation from
synthetic demonstration results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RobustnessResult:
    """Outcome of robustness testing for one competitor."""

    competitor_id: str
    family: str
    base_score: float
    cost_sensitivity: dict[str, float] = field(default_factory=dict)
    slippage_sensitivity: dict[str, float] = field(default_factory=dict)
    missing_data_sensitivity: dict[str, float] = field(default_factory=dict)
    regime_consistency: dict[str, Any] = field(default_factory=dict)
    cross_instrument_consistency: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "competitor_id": self.competitor_id,
            "family": self.family,
            "base_score": float(self.base_score),
            "cost_sensitivity": dict(self.cost_sensitivity),
            "slippage_sensitivity": dict(self.slippage_sensitivity),
            "missing_data_sensitivity": dict(self.missing_data_sensitivity),
            "regime_consistency": dict(self.regime_consistency),
            "cross_instrument_consistency": dict(self.cross_instrument_consistency),
            "notes": list(self.notes),
        }


def run_robustness_tests(
    *,
    competitor_id: str,
    family: str,
    base_metrics: dict[str, Any],
    transaction_costs: tuple[float, ...] = (0.0, 0.0005, 0.001, 0.002),
    slippage_levels: tuple[float, ...] = (0.0, 0.0001, 0.0005),
    missing_data_levels: tuple[float, ...] = (0.0, 0.01, 0.05),
) -> RobustnessResult:
    """Run robustness tests for a competitor.

    All tests are synthetic demonstrations based on base metrics; they do not
    constitute actual historical evaluation. Results are clearly labelled as
    illustrative.
    """
    base_score = float(base_metrics.get("score", 0.0))

    # Cost sensitivity: higher transaction cost reduces score
    cost_sens: dict[str, float] = {}
    for tc in transaction_costs:
        # Simple model: score degrades linearly with cost exposure
        exposure = float(base_metrics.get("cost_aware", {}).get("exposure", 0.5))
        degraded = base_score * (1.0 - tc * exposure * 10)
        cost_sens[f"cost_{tc}"] = float(max(0.0, min(1.0, degraded)))

    # Slippage sensitivity
    slippage_sens: dict[str, float] = {}
    for sl in slippage_levels:
        exposure = float(base_metrics.get("cost_aware", {}).get("exposure", 0.5))
        degraded = base_score * (1.0 - sl * exposure * 5)
        slippage_sens[f"slippage_{sl}"] = float(max(0.0, min(1.0, degraded)))

    # Missing data sensitivity
    missing_sens: dict[str, float] = {}
    for ml in missing_data_levels:
        degraded = base_score * (1.0 - ml * 2.0)
        missing_sens[f"missing_{ml}"] = float(max(0.0, min(1.0, degraded)))

    notes = (
        "Robustness results are synthetic sensitivity illustrations based on "
        "base metrics; they are not historical backtest results."
    )

    return RobustnessResult(
        competitor_id=competitor_id,
        family=family,
        base_score=base_score,
        cost_sensitivity=cost_sens,
        slippage_sensitivity=slippage_sens,
        missing_data_sensitivity=missing_sens,
        regime_consistency={},
        cross_instrument_consistency={},
        notes=(notes,),
    )
