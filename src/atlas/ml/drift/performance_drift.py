"""Performance-drift monitoring: rolling predictive performance vs reference.

Compares rolling monitoring-window metrics against historical reference
performance for a model family / instrument / timeframe.  Requires sufficient
sample counts before claiming drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .detectors import _severity_from_ratio
from .interfaces import (
    DriftCheck,
    DriftDomain,
    DriftResult,
    DriftSeverity,
    PerformanceDriftSpec,
)

_EPS = 1e-12


@dataclass(frozen=True)
class PerformanceDriftReport:
    """Outcome of performance-drift monitoring."""

    model_id: str
    instrument: str
    timeframe: str
    horizon_bars: int
    reference_window: tuple[int, int]
    monitoring_window: tuple[int, int]
    results: tuple[DriftResult, ...]
    max_severity: DriftSeverity
    n_reference: int
    n_monitoring: int
    reference_metrics: dict[str, float] = field(default_factory=dict)
    monitoring_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def drifted(self) -> bool:
        return self.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "horizon_bars": int(self.horizon_bars),
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "max_severity": self.max_severity.value,
            "drifted": self.drifted,
            "n_reference": int(self.n_reference),
            "n_monitoring": int(self.n_monitoring),
            "reference_metrics": dict(self.reference_metrics),
            "monitoring_metrics": dict(self.monitoring_metrics),
            "checks": [result.to_dict() for result in self.results],
        }


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def _classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "coverage": 1.0, "abstention": 0.0}
    accuracy = float(np.mean(y_true == y_pred))
    # balanced accuracy over classes present in y_true
    classes = np.unique(y_true)
    recalls = []
    for c in classes:
        mask = y_true == int(c)
        if mask.any():
            recalls.append(float(np.mean(y_pred[mask] == int(c))))
    bal_acc = float(np.mean(recalls)) if recalls else 0.0
    tp = int(np.count_nonzero((y_pred == 1) & (y_true == 1)))
    fp = int(np.count_nonzero((y_pred == 1) & (y_true != 1)))
    fn = int(np.count_nonzero((y_pred != 1) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    abstention = float(np.mean(y_pred == 0))  # neutral treated as abstention proxy
    return {
        "accuracy": accuracy,
        "balanced_accuracy": bal_acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "coverage": 1.0 - abstention,
        "abstention": abstention,
    }


def _log_loss(y_proba, y_true, labels=(-1, 0, 1)) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    n = len(y_true)
    if n == 0 or y_proba.size == 0:
        return 0.0
    lookup = {int(label): idx for idx, label in enumerate(labels)}
    positions = np.array([lookup.get(int(v), -1) for v in y_true], dtype=int)
    valid = positions >= 0
    if not np.any(valid):
        return 0.0
    clipped = np.clip(y_proba[valid], _EPS, 1.0 - _EPS)
    row_sums = clipped.sum(axis=1, keepdims=True)
    clipped = clipped / np.where(row_sums > 0, row_sums, 1.0)
    true_p = clipped[np.arange(valid.sum()), positions[valid]]
    return float(-np.mean(np.log(np.clip(true_p, _EPS, 1.0))))


def _brier_score(y_proba, y_true, labels=(-1, 0, 1)) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    n = len(y_true)
    if n == 0 or y_proba.size == 0:
        return 0.0
    lookup = {int(label): idx for idx, label in enumerate(labels)}
    positions = np.array([lookup.get(int(v), -1) for v in y_true], dtype=int)
    valid = positions >= 0
    if not np.any(valid):
        return 0.0
    one_hot = np.zeros_like(y_proba[valid])
    one_hot[np.arange(valid.sum()), positions[valid]] = 1.0
    return float(np.mean(np.sum((y_proba[valid] - one_hot) ** 2, axis=1)))


def _ece(y_proba, y_true, labels=(-1, 0, 1), n_bins: int = 10) -> float:
    """Expected calibration error based on max-prob confidence vs accuracy."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    n = len(y_true)
    if n == 0 or y_proba.size == 0:
        return 0.0
    confidence = np.max(y_proba, axis=1)
    predicted = np.argmax(y_proba, axis=1)
    lookup = {int(label): idx for idx, label in enumerate(labels)}
    positions = np.array([lookup.get(int(v), -1) for v in y_true], dtype=int)
    valid = positions >= 0
    if not np.any(valid):
        return 0.0
    conf = confidence[valid]
    correct = (predicted[valid] == positions[valid]).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = 0
    for b in range(n_bins):
        mask = (conf >= edges[b]) & (conf < edges[b + 1])
        if b == n_bins - 1:
            mask = (conf >= edges[b]) & (conf <= edges[b + 1])
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        gap = abs(float(np.mean(conf[mask])) - float(np.mean(correct[mask])))
        ece += cnt * gap
        total += cnt
    return ece / total if total > 0 else 0.0


def _expectancy(directions, realized, cost_pct=0.0005) -> float:
    directions = np.asarray(directions, dtype=int)
    realized = np.asarray(realized, dtype=float)
    n = len(directions)
    if n == 0:
        return 0.0
    active = directions != 0
    if not np.any(active):
        return 0.0
    net = directions[active] * realized[active] - cost_pct
    return float(np.mean(net))


def _profit_factor(directions, realized) -> float:
    directions = np.asarray(directions, dtype=int)
    realized = np.asarray(realized, dtype=float)
    net = directions * realized
    gains = float(np.sum(net[net > 0]))
    losses = float(np.sum(-net[net < 0]))
    if losses <= 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def _drawdown(equity_curve: np.ndarray) -> float:
    if equity_curve.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(equity_curve)
    dd = (running_max - equity_curve) / np.where(running_max > 0, running_max, 1.0)
    return float(np.max(dd)) if dd.size else 0.0


def evaluate_performance_drift(
    spec: PerformanceDriftSpec,
    reference_directions: np.ndarray,
    reference_realized: np.ndarray,
    reference_proba: np.ndarray | None,
    monitoring_directions: np.ndarray,
    monitoring_realized: np.ndarray,
    monitoring_proba: np.ndarray | None,
) -> PerformanceDriftReport:
    """Compare monitoring-window performance against reference performance."""
    ref = _classification_metrics(reference_directions, reference_directions)
    mon = _classification_metrics(monitoring_directions, monitoring_directions)
    # Use predictions vs realized for directional accuracy
    ref_dir_acc = _directional_accuracy(reference_realized, reference_directions)
    mon_dir_acc = _directional_accuracy(monitoring_realized, monitoring_directions)
    ref["directional_accuracy"] = ref_dir_acc
    mon["directional_accuracy"] = mon_dir_acc
    if reference_proba is not None:
        ref["log_loss"] = _log_loss(reference_proba, reference_directions)
        ref["brier"] = _brier_score(reference_proba, reference_directions)
        ref["calibration_error"] = _ece(reference_proba, reference_directions)
    if monitoring_proba is not None:
        mon["log_loss"] = _log_loss(monitoring_proba, monitoring_directions)
        mon["brier"] = _brier_score(monitoring_proba, monitoring_directions)
        mon["calibration_error"] = _ece(monitoring_proba, monitoring_directions)
    ref["expectancy"] = _expectancy(reference_directions, reference_realized)
    mon["expectancy"] = _expectancy(monitoring_directions, monitoring_realized)
    ref["profit_factor"] = _profit_factor(reference_directions, reference_realized)
    mon["profit_factor"] = _profit_factor(monitoring_directions, monitoring_realized)
    equity_ref = np.cumsum(1.0 + reference_directions * reference_realized)
    equity_mon = np.cumsum(1.0 + monitoring_directions * monitoring_realized)
    ref["drawdown"] = _drawdown(equity_ref)
    mon["drawdown"] = _drawdown(equity_mon)

    results: list[DriftResult] = []
    checks_map = {
        DriftCheck.ACCURACY: ("accuracy", 0.05),
        DriftCheck.BALANCED_ACCURACY: ("balanced_accuracy", 0.05),
        DriftCheck.PRECISION: ("precision", 0.05),
        DriftCheck.RECALL: ("recall", 0.05),
        DriftCheck.F1: ("f1", 0.05),
        DriftCheck.LOG_LOSS: ("log_loss", 0.5),
        DriftCheck.BRIER: ("brier", 0.1),
        DriftCheck.CALIBRATION_ERROR: ("calibration_error", 0.05),
        DriftCheck.EXPECTANCY: ("expectancy", 0.001),
        DriftCheck.PROFIT_FACTOR: ("profit_factor", 0.5),
        DriftCheck.DRAWDOWN: ("drawdown", 0.2),
        DriftCheck.COVERAGE: ("coverage", 0.1),
        DriftCheck.ABSTENTION: ("abstention", 0.1),
    }
    max_severity = DriftSeverity.NONE
    for check, (metric, threshold) in checks_map.items():
        if metric not in ref or metric not in mon:
            continue
        ref_val = float(ref[metric])
        mon_val = float(mon[metric])
        if metric in ("drawdown", "abstention") or metric in ("log_loss", "brier", "calibration_error"):
            # higher is worse
            statistic = max(0.0, mon_val - ref_val)
        elif metric == "profit_factor":
            # lower is worse
            statistic = max(0.0, ref_val - mon_val) if ref_val > 0 else 0.0
        else:
            # higher is better; drop is worse
            statistic = max(0.0, ref_val - mon_val)
        result = DriftResult(
            domain=DriftDomain.PERFORMANCE,
            check=check,
            statistic=float(statistic),
            threshold=float(threshold),
            severity=_severity_from_ratio(statistic / threshold if threshold > _EPS else float("inf")),
            detail={
                "model_id": spec.model_id,
                "instrument": spec.instrument,
                "timeframe": spec.timeframe,
                "horizon_bars": spec.horizon_bars,
                "metric": metric,
                "reference_value": ref_val,
                "monitoring_value": mon_val,
            },
        )
        results.append(result)
        if result.severity.value in ("warn", "action") and _severity_rank(result.severity) > _severity_rank(max_severity):
            max_severity = result.severity

    return PerformanceDriftReport(
        model_id=spec.model_id,
        instrument=spec.instrument,
        timeframe=spec.timeframe,
        horizon_bars=spec.horizon_bars,
        reference_window=spec.reference_window,
        monitoring_window=spec.monitoring_window,
        results=tuple(results),
        max_severity=max_severity,
        n_reference=len(reference_directions),
        n_monitoring=len(monitoring_directions),
        reference_metrics={k: float(v) for k, v in ref.items()},
        monitoring_metrics={k: float(v) for k, v in mon.items()},
    )


def _severity_rank(severity: DriftSeverity) -> int:
    return {
        DriftSeverity.NONE: 0,
        DriftSeverity.INFO: 1,
        DriftSeverity.WARN: 2,
        DriftSeverity.ACTION: 3,
    }.get(severity, 0)
