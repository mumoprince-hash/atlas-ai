"""Calibration-drift monitoring integrated with M6.5 calibration.

Monitors Brier deterioration, log-loss deterioration, ECE changes, confidence
versus observed frequency, and class-specific calibration.  Changes produce
separately versioned calibration artifacts and evidence; nothing here silently
recalibrates models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .detectors import _severity_from_ratio
from .interfaces import (
    CalibrationDriftSpec,
    DriftCheck,
    DriftDomain,
    DriftResult,
    DriftSeverity,
)

_EPS = 1e-12


@dataclass(frozen=True)
class CalibrationDriftReport:
    """Outcome of calibration-drift monitoring."""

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
    class_calibration: dict[str, dict[str, float]] = field(default_factory=dict)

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
            "class_calibration": dict(self.class_calibration),
            "checks": [result.to_dict() for result in self.results],
        }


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


def _ece(y_proba, y_true, labels=(-1, 0, 1), n_bins: int = 10) -> float:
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
        mask = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == n_bins - 1 else (conf >= edges[b]) & (conf < edges[b + 1])
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        gap = abs(float(np.mean(conf[mask])) - float(np.mean(correct[mask])))
        ece += cnt * gap
        total += cnt
    return ece / total if total > 0 else 0.0


def _confidence_vs_accuracy_gap(y_proba, y_true, labels=(-1, 0, 1)) -> float:
    """Mean |confidence - accuracy| across confidence bins."""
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
    edges = np.linspace(0.0, 1.0, 5)
    gaps = []
    counts = []
    for b in range(4):
        mask = (conf >= edges[b]) & (conf < edges[b + 1]) if b < 3 else (conf >= edges[b]) & (conf <= edges[b + 1])
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        gaps.append(abs(float(np.mean(conf[mask])) - float(np.mean(correct[mask]))))
        counts.append(cnt)
    if not counts:
        return 0.0
    return float(sum(g * c for g, c in zip(gaps, counts)) / sum(counts))


def evaluate_calibration_drift(
    spec: CalibrationDriftSpec,
    reference_proba: np.ndarray,
    reference_y: np.ndarray,
    monitoring_proba: np.ndarray,
    monitoring_y: np.ndarray,
) -> CalibrationDriftReport:
    """Compare monitoring-window calibration against reference calibration."""
    ref_brier = _brier_score(reference_proba, reference_y)
    mon_brier = _brier_score(monitoring_proba, monitoring_y)
    ref_ll = _log_loss(reference_proba, reference_y)
    mon_ll = _log_loss(monitoring_proba, monitoring_y)
    ref_ece = _ece(reference_proba, reference_y)
    mon_ece = _ece(monitoring_proba, monitoring_y)
    ref_gap = _confidence_vs_accuracy_gap(reference_proba, reference_y)
    mon_gap = _confidence_vs_accuracy_gap(monitoring_proba, monitoring_y)

    results: list[DriftResult] = []
    max_severity = DriftSeverity.NONE

    def add(check: DriftCheck, ref_val: float, mon_val: float, threshold: float, detail: dict[str, Any]) -> None:
        nonlocal max_severity
        statistic = max(0.0, mon_val - ref_val)  # deterioration is worse
        result = DriftResult(
            domain=DriftDomain.CALIBRATION,
            check=check,
            statistic=float(statistic),
            threshold=float(threshold),
            severity=_severity_from_ratio(statistic / threshold if threshold > _EPS else float("inf")),
            detail={**detail, "reference_value": ref_val, "monitoring_value": mon_val},
        )
        results.append(result)
        if _severity_rank(result.severity) > _severity_rank(max_severity):
            max_severity = result.severity

    base_detail = {
        "model_id": spec.model_id,
        "instrument": spec.instrument,
        "timeframe": spec.timeframe,
        "horizon_bars": spec.horizon_bars,
    }
    add(DriftCheck.BRIER_DETERIORATION, ref_brier, mon_brier, 0.05, {**base_detail, "metric": "brier"})
    add(DriftCheck.LOG_LOSS_DETERIORATION, ref_ll, mon_ll, 0.5, {**base_detail, "metric": "log_loss"})
    add(DriftCheck.ECE_CHANGE, ref_ece, mon_ece, 0.05, {**base_detail, "metric": "ece"})
    add(
        DriftCheck.CONFIDENCE_VS_FREQUENCY,
        ref_gap,
        mon_gap,
        0.05,
        {**base_detail, "metric": "confidence_vs_accuracy_gap"},
    )

    # Class-specific calibration: per-class Brier/ECE where class present.
    class_calibration: dict[str, dict[str, float]] = {}
    labels = (-1, 0, 1)
    for label in labels:
        ref_mask = reference_y == int(label)
        mon_mask = monitoring_y == int(label)
        if not np.any(ref_mask) or not np.any(mon_mask):
            continue
        ref_cb = _brier_score(reference_proba[ref_mask], reference_y[ref_mask])
        mon_cb = _brier_score(monitoring_proba[mon_mask], monitoring_y[mon_mask])
        class_calibration[str(int(label))] = {
            "reference_brier": float(ref_cb),
            "monitoring_brier": float(mon_cb),
            "reference_n": int(np.count_nonzero(ref_mask)),
            "monitoring_n": int(np.count_nonzero(mon_mask)),
        }
        statistic = max(0.0, mon_cb - ref_cb)
        detail = {**base_detail, "metric": f"class_{int(label)}_brier", "class": int(label)}
        result = DriftResult(
            domain=DriftDomain.CALIBRATION,
            check=DriftCheck.CLASS_CALIBRATION,
            statistic=float(statistic),
            threshold=0.05,
            severity=_severity_from_ratio(statistic / 0.05 if 0.05 > _EPS else float("inf")),
            detail=detail,
        )
        results.append(result)
        if _severity_rank(result.severity) > _severity_rank(max_severity):
            max_severity = result.severity

    return CalibrationDriftReport(
        model_id=spec.model_id,
        instrument=spec.instrument,
        timeframe=spec.timeframe,
        horizon_bars=spec.horizon_bars,
        reference_window=spec.reference_window,
        monitoring_window=spec.monitoring_window,
        results=tuple(results),
        max_severity=max_severity,
        n_reference=len(reference_y),
        n_monitoring=len(monitoring_y),
        reference_metrics={
            "brier": float(ref_brier),
            "log_loss": float(ref_ll),
            "ece": float(ref_ece),
            "confidence_vs_accuracy_gap": float(ref_gap),
        },
        monitoring_metrics={
            "brier": float(mon_brier),
            "log_loss": float(mon_ll),
            "ece": float(mon_ece),
            "confidence_vs_accuracy_gap": float(mon_gap),
        },
        class_calibration=class_calibration,
    )


def _severity_rank(severity: DriftSeverity) -> int:
    return {
        DriftSeverity.NONE: 0,
        DriftSeverity.INFO: 1,
        DriftSeverity.WARN: 2,
        DriftSeverity.ACTION: 3,
    }.get(severity, 0)
