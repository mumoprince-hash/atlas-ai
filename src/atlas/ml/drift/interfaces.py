"""Core contracts and value objects for drift detection.

Defines the status vocabulary, drift domains, check results, plans and
specs used by every drift detector and the DriftManager.  The module is
dependency-light: NumPy and ATLAS ML interfaces only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DriftSeverity(str, Enum):
    """Severity of a detected drift condition."""

    NONE = "none"
    """No drift detected; statistics within thresholds."""
    INFO = "info"
    """Statistical fluctuation noted; not yet actionable."""
    WARN = "warn"
    """Approaching thresholds; monitor more closely."""
    ACTION = "action"
    """Drift confirmed; a retraining proposal may be warranted."""


class DriftDomain(str, Enum):
    """Dimension of model health being monitored."""

    DATA = "data"
    """Input feature distribution drift."""
    CONCEPT = "concept"
    """Feature-to-outcome relationship drift."""
    PERFORMANCE = "performance"
    """Predictive performance deterioration."""
    CALIBRATION = "calibration"
    """Probability calibration deterioration."""
    REGIME = "regime"
    """Market regime distribution change."""


class DriftCheck(str, Enum):
    """Individual check within a drift domain."""

    # Data drift
    PSI = "psi"
    KS = "ks"
    MEAN_SHIFT = "mean_shift"
    VAR_SHIFT = "var_shift"
    MISSING_RATE = "missing_rate"
    RANGE_ANOMALY = "range_anomaly"

    # Concept drift
    ADWIN = "adwin"
    PAGE_HINKLEY = "page_hinkley"
    ERROR_RATE = "error_rate"

    # Performance drift
    ACCURACY = "accuracy"
    BALANCED_ACCURACY = "balanced_accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1 = "f1"
    LOG_LOSS = "log_loss"
    BRIER = "brier"
    CALIBRATION_ERROR = "calibration_error"
    EXPECTANCY = "expectancy"
    PROFIT_FACTOR = "profit_factor"
    DRAWDOWN = "drawdown"
    COVERAGE = "coverage"
    ABSTENTION = "abstention"

    # Calibration drift
    BRIER_DETERIORATION = "brier_deterioration"
    LOG_LOSS_DETERIORATION = "log_loss_deterioration"
    ECE_CHANGE = "ece_change"
    CONFIDENCE_VS_FREQUENCY = "confidence_vs_frequency"
    CLASS_CALIBRATION = "class_calibration"


@dataclass(frozen=True)
class DriftResult:
    """Outcome of a single drift check."""

    domain: DriftDomain
    check: DriftCheck
    statistic: float
    threshold: float
    severity: DriftSeverity
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def drifted(self) -> bool:
        return self.severity in (DriftSeverity.WARN, DriftSeverity.ACTION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain.value,
            "check": self.check.value,
            "statistic": float(self.statistic),
            "threshold": float(self.threshold),
            "severity": self.severity.value,
            "drifted": self.drifted,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class DriftPlan:
    """Configuration of what to monitor and with which thresholds."""

    domain: DriftDomain
    checks: tuple[DriftCheck, ...] = ()
    reference_window: tuple[int, int] = (0, 0)
    """Inclusive [start, end) row indices of the reference window."""
    monitoring_window: tuple[int, int] = (0, 0)
    """Inclusive [start, end) row indices of the monitoring window."""
    min_reference_samples: int = 30
    min_monitoring_samples: int = 30
    require_matured_labels: bool = True
    """When True, only labels whose outcome bar is <= current bar are used."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain.value,
            "checks": [check.value for check in self.checks],
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "min_reference_samples": int(self.min_reference_samples),
            "min_monitoring_samples": int(self.min_monitoring_samples),
            "require_matured_labels": bool(self.require_matured_labels),
        }


@dataclass(frozen=True)
class DataDriftSpec(DriftPlan):
    """Specification for data-drift monitoring on a feature column."""

    feature_name: str = ""
    instrument: str = ""
    timeframe: str = ""


@dataclass(frozen=True)
class ConceptDriftSpec(DriftPlan):
    """Specification for concept-drift monitoring."""

    model_id: str = ""
    instrument: str = ""
    timeframe: str = ""
    horizon_bars: int = 1


@dataclass(frozen=True)
class PerformanceDriftSpec(DriftPlan):
    """Specification for performance-drift monitoring."""

    model_id: str = ""
    instrument: str = ""
    timeframe: str = ""
    horizon_bars: int = 1


@dataclass(frozen=True)
class CalibrationDriftSpec(DriftPlan):
    """Specification for calibration-drift monitoring."""

    model_id: str = ""
    instrument: str = ""
    timeframe: str = ""
    horizon_bars: int = 1


@dataclass(frozen=True)
class RegimeMonitorSpec(DriftPlan):
    """Specification for regime-monitoring."""

    instrument: str = ""
    timeframe: str = ""
