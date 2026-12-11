"""Drift manager: orchestrates scanning, detection and event recording.

Plans chronological reference/monitoring windows, runs data/concept/performance/
calibration/regime detectors, persists drift events and artifacts, and exposes
matured-label enforcement so no future outcome influences an earlier decision.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import (
    calibration_drift,
    concept_drift,
    data_drift,
    performance_drift,
    regime_monitor,
)
from .events import DriftEvent, DriftEventStore
from .interfaces import (
    CalibrationDriftSpec,
    ConceptDriftSpec,
    DataDriftSpec,
    DriftDomain,
    DriftPlan,
    DriftSeverity,
    PerformanceDriftSpec,
    RegimeMonitorSpec,
)
from .serialization import (
    DriftArtifact,
    build_drift_artifact,
    save_drift_artifact,
)
from .thresholds import DriftThresholds


@dataclass(frozen=True)
class DriftScanResult:
    """Outcome of a full drift scan."""

    domain: DriftDomain
    report: Any
    artifact: DriftArtifact | None
    event: DriftEvent | None
    max_severity: DriftSeverity

    @property
    def drifted(self) -> bool:
        return self.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION)


class DriftManager:
    """Plans, scans, and records drift events."""

    def __init__(
        self,
        storage_dir: str,
        *,
        thresholds: DriftThresholds | None = None,
    ) -> None:
        self.storage_dir = storage_dir
        self.thresholds = thresholds or DriftThresholds()
        self.event_store = DriftEventStore(storage_dir)

    # ------------------------------------------------------------------
    # Window planning
    # ------------------------------------------------------------------

    def plan_windows(
        self,
        *,
        n_rows: int,
        reference_end: int,
        monitoring_end: int,
        reference_size: int | None = None,
        monitoring_size: int | None = None,
    ) -> DriftPlan:
        """Build a chronological reference/monitoring plan.

        ``reference_end`` is the exclusive end of the reference window.
        ``monitoring_end`` is the exclusive end of the monitoring window.  The
        monitoring window must start at or after ``reference_end`` so the
        reference never overlaps the monitoring data.
        """
        if not 0 <= reference_end <= n_rows:
            raise ValueError(f"reference_end={reference_end} outside 0..{n_rows}")
        if not reference_end < monitoring_end <= n_rows:
            raise ValueError(
                f"monitoring_end={monitoring_end} must be > reference_end={reference_end} and <= {n_rows}"
            )
        ref_start = reference_end - (reference_size or reference_end)
        ref_start = max(ref_start, 0)
        mon_start = reference_end
        if monitoring_size is not None:
            mon_start = max(mon_start, monitoring_end - monitoring_size)
        return DriftPlan(
            domain=DriftDomain.DATA,
            checks=(),
            reference_window=(ref_start, reference_end),
            monitoring_window=(mon_start, monitoring_end),
            min_reference_samples=self.thresholds.min_reference_samples,
            min_monitoring_samples=self.thresholds.min_monitoring_samples,
        )

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def scan_data_drift(
        self,
        *,
        reference: np.ndarray,
        current: np.ndarray,
        feature_names: tuple[str, ...],
        instrument: str,
        timeframe: str,
        reference_window: tuple[int, int],
        monitoring_window: tuple[int, int],
        record_event: bool = True,
    ) -> DriftScanResult:
        spec = DataDriftSpec(
            domain=DriftDomain.DATA,
            checks=(),
            reference_window=reference_window,
            monitoring_window=monitoring_window,
            min_reference_samples=self.thresholds.min_reference_samples,
            min_monitoring_samples=self.thresholds.min_monitoring_samples,
            instrument=instrument,
            timeframe=timeframe,
        )
        report = data_drift.scan_feature_drift(
            reference,
            current,
            feature_names,
            spec=spec,
        )
        artifact = self._persist_artifact(
            domain=DriftDomain.DATA.value,
            instrument=instrument,
            reference_window=reference_window,
            monitoring_window=monitoring_window,
            results=[r.to_dict() for r in [fr for fr in report.features for fr in fr.results]],
            provenance={
                "instrument": instrument,
                "timeframe": timeframe,
                "n_features": report.n_features,
                "detector": "data_drift",
                "thresholds": {
                    "psi": self.thresholds.psi_action,
                    "ks": self.thresholds.ks_action,
                    "mean_shift": self.thresholds.mean_shift_action,
                    "var_shift": self.thresholds.var_shift_action,
                    "missing_rate": self.thresholds.missing_rate_action,
                    "range_anomaly": self.thresholds.range_anomaly_action,
                },
            },
        )
        event = None
        if report.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION) and record_event:
            event = self._record_event(
                event_type="data_drift",
                domain=DriftDomain.DATA,
                model_id=None,
                instrument=instrument,
                timeframe=timeframe,
                reference_window=reference_window,
                monitoring_window=monitoring_window,
                statistic=0.0,
                threshold=0.0,
                severity=report.max_severity,
                evidence={
                    "n_features": report.n_features,
                    "n_drifted": sum(1 for fr in report.features if fr.drifted),
                    "max_severity": report.max_severity.value,
                    "feature_reports": [fr.to_dict() for fr in report.features],
                },
                recommended_action=(
                    "Review drifted features; consider retraining proposal"
                    if report.max_severity == DriftSeverity.ACTION
                    else "Monitor more closely"
                ),
            )
        return DriftScanResult(
            domain=DriftDomain.DATA,
            report=report,
            artifact=artifact,
            event=event,
            max_severity=report.max_severity,
        )

    def scan_concept_drift(
        self,
        *,
        spec: ConceptDriftSpec,
        reference_errors: np.ndarray,
        monitoring_errors: np.ndarray,
        record_event: bool = True,
    ) -> DriftScanResult:
        report = concept_drift.evaluate_concept_drift(spec, reference_errors, monitoring_errors)
        artifact = self._persist_artifact(
            domain=DriftDomain.CONCEPT.value,
            instrument=spec.instrument,
            timeframe=spec.timeframe,
            reference_window=spec.reference_window,
            monitoring_window=spec.monitoring_window,
            results=[r.to_dict() for r in report.results],
            provenance={
                "model_id": spec.model_id,
                "instrument": spec.instrument,
                "timeframe": spec.timeframe,
                "horizon_bars": spec.horizon_bars,
                "detector": "concept_drift",
                "thresholds": {
                    "error_rate": self.thresholds.error_rate_action,
                    "adwin": self.thresholds.adwin_action,
                    "page_hinkley": self.thresholds.page_hinkley_action,
                },
            },
            model_id=spec.model_id,
        )
        event = None
        if report.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION) and record_event:
            event = self._record_event(
                event_type="concept_drift",
                domain=DriftDomain.CONCEPT,
                model_id=spec.model_id,
                instrument=spec.instrument,
                timeframe=spec.timeframe,
                reference_window=spec.reference_window,
                monitoring_window=spec.monitoring_window,
                statistic=report.results[0].statistic if report.results else 0.0,
                threshold=report.results[0].threshold if report.results else 0.0,
                severity=report.max_severity,
                evidence={
                    "n_reference": report.n_reference,
                    "n_monitoring": report.n_monitoring,
                    "max_severity": report.max_severity.value,
                    "checks": [r.to_dict() for r in report.results],
                },
                recommended_action=(
                    "Propose retraining on recent regime"
                    if report.max_severity == DriftSeverity.ACTION
                    else "Monitor concept stability"
                ),
            )
        return DriftScanResult(
            domain=DriftDomain.CONCEPT,
            report=report,
            artifact=artifact,
            event=event,
            max_severity=report.max_severity,
        )

    def scan_performance_drift(
        self,
        *,
        spec: PerformanceDriftSpec,
        reference_directions: np.ndarray,
        reference_realized: np.ndarray,
        reference_proba: np.ndarray | None,
        monitoring_directions: np.ndarray,
        monitoring_realized: np.ndarray,
        monitoring_proba: np.ndarray | None,
        record_event: bool = True,
    ) -> DriftScanResult:
        report = performance_drift.evaluate_performance_drift(
            spec,
            reference_directions,
            reference_realized,
            reference_proba,
            monitoring_directions,
            monitoring_realized,
            monitoring_proba,
        )
        artifact = self._persist_artifact(
            domain=DriftDomain.PERFORMANCE.value,
            instrument=spec.instrument,
            timeframe=spec.timeframe,
            reference_window=spec.reference_window,
            monitoring_window=spec.monitoring_window,
            results=[r.to_dict() for r in report.results],
            provenance={
                "model_id": spec.model_id,
                "instrument": spec.instrument,
                "timeframe": spec.timeframe,
                "horizon_bars": spec.horizon_bars,
                "detector": "performance_drift",
                "reference_metrics": report.reference_metrics,
                "monitoring_metrics": report.monitoring_metrics,
            },
            model_id=spec.model_id,
        )
        event = None
        if report.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION) and record_event:
            event = self._record_event(
                event_type="performance_drift",
                domain=DriftDomain.PERFORMANCE,
                model_id=spec.model_id,
                instrument=spec.instrument,
                timeframe=spec.timeframe,
                reference_window=spec.reference_window,
                monitoring_window=spec.monitoring_window,
                statistic=max((r.statistic for r in report.results), default=0.0),
                threshold=max((r.threshold for r in report.results), default=0.0),
                severity=report.max_severity,
                evidence={
                    "n_reference": report.n_reference,
                    "n_monitoring": report.n_monitoring,
                    "max_severity": report.max_severity.value,
                    "reference_metrics": report.reference_metrics,
                    "monitoring_metrics": report.monitoring_metrics,
                    "checks": [r.to_dict() for r in report.results],
                },
                recommended_action=(
                    "Evaluate retraining candidate"
                    if report.max_severity == DriftSeverity.ACTION
                    else "Monitor performance trend"
                ),
            )
        return DriftScanResult(
            domain=DriftDomain.PERFORMANCE,
            report=report,
            artifact=artifact,
            event=event,
            max_severity=report.max_severity,
        )

    def scan_calibration_drift(
        self,
        *,
        spec: CalibrationDriftSpec,
        reference_proba: np.ndarray,
        reference_y: np.ndarray,
        monitoring_proba: np.ndarray,
        monitoring_y: np.ndarray,
        record_event: bool = True,
    ) -> DriftScanResult:
        report = calibration_drift.evaluate_calibration_drift(
            spec,
            reference_proba,
            reference_y,
            monitoring_proba,
            monitoring_y,
        )
        artifact = self._persist_artifact(
            domain=DriftDomain.CALIBRATION.value,
            instrument=spec.instrument,
            timeframe=spec.timeframe,
            reference_window=spec.reference_window,
            monitoring_window=spec.monitoring_window,
            results=[r.to_dict() for r in report.results],
            provenance={
                "model_id": spec.model_id,
                "instrument": spec.instrument,
                "timeframe": spec.timeframe,
                "horizon_bars": spec.horizon_bars,
                "detector": "calibration_drift",
                "reference_metrics": report.reference_metrics,
                "monitoring_metrics": report.monitoring_metrics,
                "class_calibration": report.class_calibration,
            },
            model_id=spec.model_id,
        )
        event = None
        if report.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION) and record_event:
            event = self._record_event(
                event_type="calibration_drift",
                domain=DriftDomain.CALIBRATION,
                model_id=spec.model_id,
                instrument=spec.instrument,
                timeframe=spec.timeframe,
                reference_window=spec.reference_window,
                monitoring_window=spec.monitoring_window,
                statistic=max((r.statistic for r in report.results), default=0.0),
                threshold=max((r.threshold for r in report.results), default=0.0),
                severity=report.max_severity,
                evidence={
                    "n_reference": report.n_reference,
                    "n_monitoring": report.n_monitoring,
                    "max_severity": report.max_severity.value,
                    "reference_metrics": report.reference_metrics,
                    "monitoring_metrics": report.monitoring_metrics,
                    "class_calibration": report.class_calibration,
                    "checks": [r.to_dict() for r in report.results],
                },
                recommended_action=(
                    "Propose recalibration review (separate versioned artifact)"
                    if report.max_severity == DriftSeverity.ACTION
                    else "Monitor calibration stability"
                ),
            )
        return DriftScanResult(
            domain=DriftDomain.CALIBRATION,
            report=report,
            artifact=artifact,
            event=event,
            max_severity=report.max_severity,
        )

    def scan_regime_monitoring(
        self,
        *,
        spec: RegimeMonitorSpec,
        reference_regimes: np.ndarray,
        reference_directions: np.ndarray,
        reference_realized: np.ndarray,
        monitoring_regimes: np.ndarray,
        monitoring_directions: np.ndarray,
        monitoring_realized: np.ndarray,
        record_event: bool = True,
    ) -> DriftScanResult:
        report = regime_monitor.evaluate_regime_monitoring(
            spec,
            reference_regimes,
            reference_directions,
            reference_realized,
            monitoring_regimes,
            monitoring_directions,
            monitoring_realized,
        )
        artifact = self._persist_artifact(
            domain=DriftDomain.REGIME.value,
            instrument=spec.instrument,
            timeframe=spec.timeframe,
            reference_window=spec.reference_window,
            monitoring_window=spec.monitoring_window,
            results=[r.to_dict() for r in report.results],
            provenance={
                "instrument": spec.instrument,
                "timeframe": spec.timeframe,
                "detector": "regime_monitor",
                "n_transitions": report.n_transitions,
                "regime_distribution_shift": report.regime_distribution_shift,
                "per_regime_performance": report.per_regime_performance,
            },
        )
        event = None
        if report.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION) and record_event:
            event = self._record_event(
                event_type="regime_drift",
                domain=DriftDomain.REGIME,
                model_id=None,
                instrument=spec.instrument,
                timeframe=spec.timeframe,
                reference_window=spec.reference_window,
                monitoring_window=spec.monitoring_window,
                statistic=report.regime_distribution_shift,
                threshold=self.thresholds.regime_distribution_shift_action,
                severity=report.max_severity,
                evidence={
                    "n_transitions": report.n_transitions,
                    "regime_distribution_shift": report.regime_distribution_shift,
                    "per_regime_performance": report.per_regime_performance,
                    "checks": [r.to_dict() for r in report.results],
                },
                recommended_action=(
                    "Review regime-conditional model reliability"
                    if report.max_severity == DriftSeverity.ACTION
                    else "Monitor regime stability"
                ),
            )
        return DriftScanResult(
            domain=DriftDomain.REGIME,
            report=report,
            artifact=artifact,
            event=event,
            max_severity=report.max_severity,
        )

    # ------------------------------------------------------------------
    # Event access
    # ------------------------------------------------------------------

    def list_events(self) -> list[DriftEvent]:
        return self.event_store.list_events()

    def get_event(self, event_id: str) -> DriftEvent | None:
        return self.event_store.load(event_id)

    def acknowledge_event(self, event_id: str, *, by: str, note: str = "") -> DriftEvent | None:
        return self.event_store.acknowledge(event_id, by=by, note=note)

    def resolve_event(self, event_id: str, *, by: str, note: str = "") -> DriftEvent | None:
        return self.event_store.resolve(event_id, by=by, note=note)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _persist_artifact(
        self,
        *,
        domain: str,
        instrument: str,
        reference_window: tuple[int, int],
        monitoring_window: tuple[int, int],
        results: list[dict[str, Any]],
        provenance: dict[str, Any],
        model_id: str | None = None,
    ) -> DriftArtifact:
        artifact = build_drift_artifact(
            storage_dir=self.storage_dir,
            domain=domain,
            instrument=instrument,
            reference_window=reference_window,
            monitoring_window=monitoring_window,
            results=results,
            provenance=provenance,
            model_id=model_id,
        )
        return save_drift_artifact(artifact, self.storage_dir)

    def _record_event(
        self,
        *,
        event_type: str,
        domain: DriftDomain,
        model_id: str | None,
        instrument: str,
        timeframe: str,
        reference_window: tuple[int, int],
        monitoring_window: tuple[int, int],
        statistic: float,
        threshold: float,
        severity: DriftSeverity,
        evidence: dict[str, Any],
        recommended_action: str,
    ) -> DriftEvent:
        event = DriftEvent(
            event_id=f"drift_{uuid4_hex()}",
            event_type=event_type,
            domain=domain,
            model_id=model_id,
            instrument=instrument,
            timeframe=timeframe,
            detection_timestamp=time.time(),
            reference_window=reference_window,
            monitoring_window=monitoring_window,
            statistic=float(statistic),
            threshold=float(threshold),
            severity=severity,
            evidence=dict(evidence),
            recommended_action=recommended_action,
        )
        return self.event_store.save(event)


def uuid4_hex() -> str:
    import uuid

    return uuid.uuid4().hex[:12]
