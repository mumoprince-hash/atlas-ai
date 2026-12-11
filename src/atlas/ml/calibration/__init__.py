"""Probability calibration framework for ATLAS classification models.

Provides Platt/sigmoid and isotonic calibration with explicit multiclass
class alignment, purely out-of-sample chronological fitting, calibration
metrics and reliability diagnostics, and checksum-verified JSON persistence.

The package has no optional ML dependency: it imports without XGBoost,
LightGBM or scikit-learn.  Serialization is JSON-only (never pickle/joblib),
and no calibration operation can promote a model or place a trade.
"""

from __future__ import annotations

from . import (
    diagnostics,
    evaluator,
    interfaces,
    isotonic,
    manager,
    serialization,
    sigmoid,
)
from .evaluator import (
    brier_score,
    evaluate_calibration,
    evaluate_probabilities,
    expected_calibration_error,
    log_loss,
    maximum_calibration_error,
    reliability_bins,
    reliability_table,
)
from .interfaces import (
    DEFAULT_LABELS,
    CalibrationArtifactError,
    CalibrationConfig,
    CalibrationError,
    CalibrationEvidence,
    CalibrationLeakageError,
    CalibrationMethod,
    CalibrationMixin,
    CalibrationPlan,
    CalibrationStatus,
    CalibrationWindow,
    EligibilityResult,
    InsufficientCalibrationData,
)
from .isotonic import IsotonicCalibrator
from .manager import CalibrationFitResult, CalibrationManager
from .serialization import (
    CALIBRATION_FORMAT_VERSION,
    CALIBRATION_VERSION,
    CalibrationArtifact,
    build_calibration_artifact,
    build_calibrator,
    list_calibrations,
    load_calibration,
    load_calibrator_for_model,
    save_calibration,
    verify_calibration_integrity,
)
from .sigmoid import SigmoidCalibrator

__all__ = [
    "CALIBRATION_FORMAT_VERSION",
    "CALIBRATION_VERSION",
    "DEFAULT_LABELS",
    "CalibrationArtifact",
    "CalibrationArtifactError",
    "CalibrationConfig",
    "CalibrationError",
    "CalibrationEvidence",
    "CalibrationFitResult",
    "CalibrationLeakageError",
    "CalibrationManager",
    "CalibrationMethod",
    "CalibrationMixin",
    "CalibrationPlan",
    "CalibrationStatus",
    "CalibrationWindow",
    "EligibilityResult",
    "InsufficientCalibrationData",
    "IsotonicCalibrator",
    "SigmoidCalibrator",
    "brier_score",
    "build_calibration_artifact",
    "build_calibrator",
    "diagnostics",
    "evaluate_calibration",
    "evaluate_probabilities",
    "evaluator",
    "expected_calibration_error",
    "interfaces",
    "isotonic",
    "list_calibrations",
    "load_calibration",
    "load_calibrator_for_model",
    "log_loss",
    "manager",
    "maximum_calibration_error",
    "reliability_bins",
    "reliability_table",
    "save_calibration",
    "serialization",
    "sigmoid",
    "verify_calibration_integrity",
]
