"""Drift detection and controlled retraining framework for ATLAS ML.

Monitors model health across data, concept, performance and calibration
dimensions, and manages a candidate-only retraining workflow.  Nothing in
this package can execute trades, modify risk limits, or automatically promote
a model.

All modules are dependency-light: they import NumPy and the ATLAS ML
interfaces only, so the drift package imports without PyTorch, XGBoost,
LightGBM or scikit-learn.
"""

from __future__ import annotations

from . import (
    calibration_drift,
    concept_drift,
    data_drift,
    detectors,
    events,
    interfaces,
    manager,
    performance_drift,
    regime_monitor,
    serialization,
    thresholds,
)
from .calibration_drift import (
    CalibrationDriftReport,
    evaluate_calibration_drift,
)
from .concept_drift import (
    ADWINDetector,
    ConceptDriftReport,
    PageHinkleyDetector,
    evaluate_concept_drift,
)
from .data_drift import DataDriftReport, scan_feature_drift
from .detectors import (
    DriftDetector,
    DriftResult,
    DriftSeverity,
    make_ks_detector,
    make_psi_detector,
)
from .events import DriftEvent, DriftEventStore
from .interfaces import (
    CalibrationDriftSpec,
    ConceptDriftSpec,
    DataDriftSpec,
    DriftCheck,
    DriftDomain,
    DriftPlan,
    PerformanceDriftSpec,
    RegimeMonitorSpec,
)
from .manager import DriftManager, DriftScanResult
from .performance_drift import PerformanceDriftReport, evaluate_performance_drift
from .regime_monitor import RegimeMonitorReport, evaluate_regime_monitoring
from .serialization import (
    DRIFT_FORMAT_VERSION,
    DriftArtifact,
    load_drift_artifact,
    save_drift_artifact,
    verify_drift_artifact_integrity,
)
from .thresholds import DriftThresholds

__all__ = [
    "DRIFT_FORMAT_VERSION",
    "ADWINDetector",
    "CalibrationDriftReport",
    "CalibrationDriftSpec",
    "ConceptDriftReport",
    "ConceptDriftSpec",
    "DataDriftReport",
    "DataDriftSpec",
    "DriftArtifact",
    "DriftCheck",
    "DriftDetector",
    "DriftDomain",
    "DriftEvent",
    "DriftEventStore",
    "DriftManager",
    "DriftPlan",
    "DriftResult",
    "DriftScanResult",
    "DriftSeverity",
    "DriftThresholds",
    "PageHinkleyDetector",
    "PerformanceDriftReport",
    "PerformanceDriftSpec",
    "RegimeMonitorReport",
    "RegimeMonitorSpec",
    "calibration_drift",
    "concept_drift",
    "data_drift",
    "detectors",
    "evaluate_calibration_drift",
    "evaluate_concept_drift",
    "evaluate_performance_drift",
    "evaluate_regime_monitoring",
    "events",
    "interfaces",
    "load_drift_artifact",
    "make_ks_detector",
    "make_psi_detector",
    "manager",
    "performance_drift",
    "regime_monitor",
    "save_drift_artifact",
    "scan_feature_drift",
    "serialization",
    "thresholds",
    "verify_drift_artifact_integrity",
]
