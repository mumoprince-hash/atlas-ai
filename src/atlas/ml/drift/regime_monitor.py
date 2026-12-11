"""Regime monitoring: regime transitions and regime-conditional performance.

Integrates with existing ATLAS regime detection.  Tracks regime transitions,
regime distribution changes, and model performance within regimes.  Regime
changes are diagnosed but never treated as automatic model failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .detectors import _severity_from_ratio
from .interfaces import (
    DriftCheck,
    DriftDomain,
    DriftResult,
    DriftSeverity,
    RegimeMonitorSpec,
)

_EPS = 1e-12


@dataclass(frozen=True)
class RegimeTransition:
    """A single regime transition event."""

    from_regime: str
    to_regime: str
    at_index: int
    timestamp: float | None = None


@dataclass(frozen=True)
class RegimeMonitorReport:
    """Outcome of regime monitoring."""

    instrument: str
    timeframe: str
    reference_window: tuple[int, int]
    monitoring_window: tuple[int, int]
    transitions: tuple[RegimeTransition, ...]
    n_transitions: int
    regime_distribution_shift: float
    per_regime_performance: dict[str, dict[str, float]]
    max_severity: DriftSeverity
    results: tuple[DriftResult, ...]

    @property
    def drifted(self) -> bool:
        return self.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "transitions": [
                {
                    "from_regime": t.from_regime,
                    "to_regime": t.to_regime,
                    "at_index": int(t.at_index),
                    "timestamp": t.timestamp,
                }
                for t in self.transitions
            ],
            "n_transitions": int(self.n_transitions),
            "regime_distribution_shift": float(self.regime_distribution_shift),
            "per_regime_performance": dict(self.per_regime_performance),
            "max_severity": self.max_severity.value,
            "drifted": self.drifted,
            "checks": [result.to_dict() for result in self.results],
        }


def detect_transitions(regimes: list[str]) -> list[RegimeTransition]:
    """Detect regime transitions in a sequence of regime labels."""
    transitions: list[RegimeTransition] = []
    for i in range(1, len(regimes)):
        if regimes[i] != regimes[i - 1]:
            transitions.append(RegimeTransition(from_regime=regimes[i - 1], to_regime=regimes[i], at_index=i))
    return transitions


def _distribution_shift(ref: np.ndarray, mon: np.ndarray, categories: tuple[str, ...]) -> float:
    """Total variation distance between reference and monitoring distributions."""
    if ref.size == 0 or mon.size == 0:
        return 0.0
    ref_counts = np.array([float(np.count_nonzero(ref == c)) for c in categories])
    mon_counts = np.array([float(np.count_nonzero(mon == c)) for c in categories])
    ref_total = ref_counts.sum() or _EPS
    mon_total = mon_counts.sum() or _EPS
    ref_p = ref_counts / ref_total
    mon_p = mon_counts / mon_total
    return float(0.5 * np.sum(np.abs(ref_p - mon_p)))


def _per_regime_accuracy(regimes: np.ndarray, directions: np.ndarray, realized: np.ndarray) -> dict[str, dict[str, float]]:
    """Directional accuracy per regime."""
    out: dict[str, dict[str, float]] = {}
    for regime in np.unique(regimes):
        mask = regimes == regime
        if not np.any(mask):
            continue
        dirs = directions[mask]
        reals = realized[mask]
        acc = float(np.mean(np.sign(reals) == dirs)) if dirs.size else 0.0
        out[str(regime)] = {
            "directional_accuracy": float(acc),
            "n": int(np.count_nonzero(mask)),
        }
    return out


def evaluate_regime_monitoring(
    spec: RegimeMonitorSpec,
    reference_regimes: np.ndarray,
    reference_directions: np.ndarray,
    reference_realized: np.ndarray,
    monitoring_regimes: np.ndarray,
    monitoring_directions: np.ndarray,
    monitoring_realized: np.ndarray,
) -> RegimeMonitorReport:
    """Monitor regime transitions and regime-conditional performance."""
    ref_regimes = np.asarray(reference_regimes)
    mon_regimes = np.asarray(monitoring_regimes)
    categories = tuple(sorted(set(ref_regimes.tolist()) | set(mon_regimes.tolist())))
    shift = _distribution_shift(ref_regimes, mon_regimes, categories)

    ref_perf = _per_regime_accuracy(ref_regimes, reference_directions, reference_realized)
    mon_perf = _per_regime_accuracy(mon_regimes, monitoring_directions, monitoring_realized)

    # Combine performance dicts keyed by regime.
    combined: dict[str, dict[str, float]] = {}
    all_regimes = set(ref_perf.keys()) | set(mon_perf.keys())
    for regime in all_regimes:
        entry: dict[str, float] = {}
        if regime in ref_perf:
            entry.update({f"reference_{k}": v for k, v in ref_perf[regime].items()})
        if regime in mon_perf:
            entry.update({f"monitoring_{k}": v for k, v in mon_perf[regime].items()})
        combined[regime] = entry

    transitions = detect_transitions(list(mon_regimes))

    results: list[DriftResult] = []
    max_severity = DriftSeverity.NONE
    # Regime distribution shift check.
    statistic = shift
    threshold = 0.15
    result = DriftResult(
        domain=DriftDomain.REGIME,
        check=DriftCheck.KS,  # reuse KS check as distribution comparator
        statistic=float(statistic),
        threshold=float(threshold),
        severity=_severity_from_ratio(statistic / threshold if threshold > _EPS else float("inf")),
        detail={
            "instrument": spec.instrument,
            "timeframe": spec.timeframe,
            "metric": "regime_distribution_shift",
            "categories": list(categories),
        },
    )
    results.append(result)
    if _severity_rank(result.severity) > _severity_rank(max_severity):
        max_severity = result.severity

    # Regime transition frequency check (transitions per monitoring bar).
    trans_rate = len(transitions) / max(1, len(mon_regimes))
    result2 = DriftResult(
        domain=DriftDomain.REGIME,
        check=DriftCheck.KS,
        statistic=float(trans_rate),
        threshold=0.2,
        severity=_severity_from_ratio(trans_rate / 0.2 if 0.2 > _EPS else float("inf")),
        detail={
            "instrument": spec.instrument,
            "timeframe": spec.timeframe,
            "metric": "regime_transition_rate",
            "n_transitions": len(transitions),
        },
    )
    results.append(result2)
    if _severity_rank(result2.severity) > _severity_rank(max_severity):
        max_severity = result2.severity

    return RegimeMonitorReport(
        instrument=spec.instrument,
        timeframe=spec.timeframe,
        reference_window=spec.reference_window,
        monitoring_window=spec.monitoring_window,
        transitions=tuple(transitions),
        n_transitions=len(transitions),
        regime_distribution_shift=float(shift),
        per_regime_performance=combined,
        max_severity=max_severity,
        results=tuple(results),
    )


def _severity_rank(severity: DriftSeverity) -> int:
    return {
        DriftSeverity.NONE: 0,
        DriftSeverity.INFO: 1,
        DriftSeverity.WARN: 2,
        DriftSeverity.ACTION: 3,
    }.get(severity, 0)
