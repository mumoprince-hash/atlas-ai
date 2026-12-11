"""Core contracts for probability calibration in ATLAS.

This module is deliberately dependency-light: it defines the value objects,
status vocabulary, error types and the chronological-window bookkeeping used
by every calibrator.  It imports NumPy and the ATLAS ML interfaces only, so
the calibration package can be imported when XGBoost, LightGBM or
scikit-learn are not installed.

Calibration is a *research* activity.  It can change how much trust a
probability deserves; it can never approve a trade, bypass :class:`RiskGate`
or promote a model automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np

#: ATLAS direction labels in their canonical probability order.
DEFAULT_LABELS: tuple[int, ...] = (-1, 0, 1)


class CalibrationMethod(str, Enum):
    """Supported calibration algorithms."""

    SIGMOID = "sigmoid"
    """Platt scaling: a logistic fit on the raw score (one-vs-rest for
    multiclass)."""

    ISOTONIC = "isotonic"
    """Isotonic regression: a monotone step fit requiring more evidence."""


class CalibrationStatus(str, Enum):
    """Explicit status reported with calibrated probabilities."""

    UNCALIBRATED = "uncalibrated"
    """No calibrator is attached; the reported probability is raw."""

    CALIBRATED = "calibrated"
    """A calibrator is attached and met the configured evidence thresholds."""

    UNAVAILABLE = "unavailable"
    """Calibration was requested but cannot be applied (missing or
    incompatible calibrator, or the model cannot produce probabilities)."""

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    """A calibrator exists but the evidence does not support using it."""


class CalibrationError(ValueError):
    """Base error for calibration failures."""


class InsufficientCalibrationData(CalibrationError):
    """Raised when a calibrator is asked to fit on inadequate evidence."""


class CalibrationLeakageError(CalibrationError):
    """Raised when a calibration plan would leak future information."""


class CalibrationArtifactError(CalibrationError):
    """Raised when a calibration artifact is missing, corrupted or foreign."""


@dataclass(frozen=True)
class CalibrationWindow:
    """A half-open chronological window of decision and outcome bars.

    ``decision_*`` indices are *feature rows* (or bars) whose prediction is
    made at that point using only information available at the decision bar.
    ``outcome_end`` is exclusive and equals ``decision_end + horizon``: the
    last outcome bar the labels in this window depend on.
    """

    name: str
    decision_start: int
    decision_end: int
    outcome_end: int
    n_rows: int
    label_horizon: int

    def __post_init__(self) -> None:
        if self.decision_end <= self.decision_start:
            raise CalibrationError(
                f"Window '{self.name}' is empty: decision_start={self.decision_start}, "
                f"decision_end={self.decision_end}"
            )
        if self.label_horizon < 1:
            raise CalibrationError(
                f"Window '{self.name}' label_horizon must be >= 1, "
                f"got {self.label_horizon}"
            )
        expected_outcome_end = self.decision_end + self.label_horizon
        if self.outcome_end != expected_outcome_end:
            raise CalibrationError(
                f"Window '{self.name}' outcome_end={self.outcome_end} is not "
                f"decision_end({self.decision_end}) + horizon({self.label_horizon})"
            )
        if self.n_rows != self.decision_end - self.decision_start:
            raise CalibrationError(
                f"Window '{self.name}' n_rows={self.n_rows} does not match "
                f"decision_end - decision_start"
            )

    @property
    def decision_interval(self) -> tuple[int, int]:
        """Half-open decision interval ``[start, end)``."""
        return (self.decision_start, self.decision_end)

    @property
    def outcome_interval(self) -> tuple[int, int]:
        """Half-open outcome interval ``[start, end)``."""
        return (self.decision_start, self.outcome_end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "decision_start": self.decision_start,
            "decision_end": self.decision_end,
            "outcome_start": self.decision_start,
            "outcome_end": self.outcome_end,
            "n_rows": self.n_rows,
            "label_horizon": self.label_horizon,
        }


@dataclass(frozen=True)
class CalibrationPlan:
    """Chronological plan for fitting and evaluating a calibrator.

    The plan is explicit about every interval so a leakage audit can be
    reproduced from the persisted artifact alone.
    """

    calibration: CalibrationWindow
    evaluation: CalibrationWindow
    train_end_row: int
    val_end_row: int
    holdout_start_row: int | None
    purge_rows: int = 0

    def __post_init__(self) -> None:
        if self.calibration.decision_start < self.val_end_row:
            raise CalibrationLeakageError(
                "Calibration decisions must start at or after the end of the "
                f"validation rows used for early stopping "
                f"(start={self.calibration.decision_start}, val_end={self.val_end_row})"
            )
        if self.evaluation.decision_start < self.calibration.outcome_end:
            raise CalibrationLeakageError(
                "Evaluation decisions must start after the calibration outcomes "
                f"end (eval_start={self.evaluation.decision_start}, "
                f"calibration_outcome_end={self.calibration.outcome_end})"
            )
        if self.holdout_start_row is not None and (
            self.holdout_start_row < self.evaluation.decision_end
        ):
            raise CalibrationLeakageError(
                "Final holdout must not begin before the evaluation window ends"
            )

    @property
    def evaluation_end_row(self) -> int:
        """Exclusive end row of the calibration evaluation window."""
        return self.evaluation.decision_end

    def assert_no_leakage(self) -> None:
        """Re-check every chronological boundary.  Raises on violation."""
        if self.calibration.decision_start < self.val_end_row:
            raise CalibrationLeakageError(
                "Calibration segment overlaps validation rows used for model "
                "selection; choose a dedicated out-of-sample segment."
            )
        if self.calibration.decision_start <= self.train_end_row:
            raise CalibrationLeakageError(
                "Calibration segment overlaps the training rows; calibration "
                "must use strictly out-of-sample predictions."
            )
        if self.evaluation.decision_start < self.calibration.outcome_end:
            raise CalibrationLeakageError(
                "Evaluation window starts before the calibration window's "
                "label outcomes are complete; future outcomes would influence "
                "the calibration fit."
            )
        if self.holdout_start_row is not None and (
            self.holdout_start_row < self.evaluation.decision_end
        ):
            raise CalibrationLeakageError(
                "The final holdout overlaps the calibration evaluation window."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration.to_dict(),
            "evaluation": self.evaluation.to_dict(),
            "train_end_row": self.train_end_row,
            "val_end_row": self.val_end_row,
            "holdout_start_row": self.holdout_start_row,
            "purge_rows": self.purge_rows,
            "holdout_used_for_calibration": False,
        }


@dataclass(frozen=True)
class CalibrationConfig:
    """Explicit, configurable calibration and evidence thresholds.

    The defaults are *ATLAS research defaults*, not universal truths.  They
    are conservative on purpose and are always recorded with the artifact so
    a reviewer can see exactly which bar a model had to clear.  Change them
    per instrument/timeframe research programme rather than loosening them
    silently.
    """

    method: CalibrationMethod = CalibrationMethod.SIGMOID
    """Calibration algorithm to fit."""

    n_bins: int = 10
    """Number of reliability bins over the confidence range."""

    cal_fraction: float = 0.40
    """Fraction of the post-validation rows used for the calibration fit."""

    evaluation_fraction: float = 0.35
    """Fraction of the post-validation rows used to evaluate the calibrator."""

    holdout_fraction: float = 0.25
    """Fraction of the post-validation rows left untouched as final holdout."""

    purge_rows: int = 0
    """Extra rows purged between adjacent calibration windows beyond the
    label horizon."""

    min_calibration_samples: int = 120
    """Minimum out-of-sample predictions used to fit a calibrator."""

    min_samples_per_class: int = 25
    """Minimum observed samples for every class the calibrator must learn."""

    min_evaluation_samples: int = 60
    """Minimum samples in the evaluation window before evidence is claimed."""

    min_improvement_brier: float = 0.01
    """Absolute Brier-score improvement required over raw probabilities."""

    max_expected_calibration_error: float = 0.10
    """Maximum acceptable calibrated ECE."""

    max_calibration_error: float = 0.25
    """Maximum acceptable calibrated maximum calibration error (MCE)."""

    max_ece_dispersion: float = 0.15
    """Maximum standard deviation of ECE across chronological sub-windows."""

    min_stability_windows: int = 2
    """Minimum number of chronological sub-windows used to judge stability."""

    isotonic_min_samples: int = 200
    """Isotonic regression is refused below this many calibration samples."""

    sigmoid_l2: float = 1e-6
    """L2 penalty used by the Platt/Newton fit for numerical stability."""

    min_segment_rows: int = 5
    """Minimum rows for each calibration/evaluation segment in a plan."""

    def __post_init__(self) -> None:
        if self.n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {self.n_bins}")
        for name in ("cal_fraction", "evaluation_fraction", "holdout_fraction"):
            value = getattr(self, name)
            if value < 0 or value >= 1:
                raise ValueError(f"{name} must be in [0, 1), got {value}")
        total = self.cal_fraction + self.evaluation_fraction + self.holdout_fraction
        if total <= 0 or total > 1 + 1e-9:
            raise ValueError(
                "cal_fraction + evaluation_fraction + holdout_fraction must be "
                f"in (0, 1], got {total}"
            )
        if self.purge_rows < 0:
            raise ValueError("purge_rows must be >= 0")
        for name in (
            "min_calibration_samples",
            "min_samples_per_class",
            "min_evaluation_samples",
            "min_stability_windows",
            "isotonic_min_samples",
            "min_segment_rows",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        for name in (
            "min_improvement_brier",
            "max_expected_calibration_error",
            "max_calibration_error",
            "max_ece_dispersion",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if not (0 <= self.max_expected_calibration_error <= 1):
            raise ValueError("max_expected_calibration_error must be in [0, 1]")
        if not (0 <= self.max_calibration_error <= 1):
            raise ValueError("max_calibration_error must be in [0, 1]")
        if self.sigmoid_l2 < 0:
            raise ValueError("sigmoid_l2 must be >= 0")


@dataclass(frozen=True)
class CalibrationEvidence:
    """Metrics and sample counts backing a calibration decision."""

    n_samples: int
    class_counts: dict[str, int]
    metrics_raw: dict[str, float]
    metrics_calibrated: dict[str, float] | None
    improvement: dict[str, float] = field(default_factory=dict)
    reliability_raw: tuple[dict[str, Any], ...] = ()
    reliability_calibrated: tuple[dict[str, Any], ...] = ()
    stability: dict[str, Any] = field(default_factory=dict)
    sample_adequate: bool = False
    evaluation_window: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "class_counts": dict(self.class_counts),
            "metrics_raw": dict(self.metrics_raw),
            "metrics_calibrated": (
                dict(self.metrics_calibrated)
                if self.metrics_calibrated is not None
                else None
            ),
            "improvement": dict(self.improvement),
            "reliability_raw": [dict(bin_) for bin_ in self.reliability_raw],
            "reliability_calibrated": [
                dict(bin_) for bin_ in self.reliability_calibrated
            ],
            "stability": dict(self.stability),
            "sample_adequate": bool(self.sample_adequate),
            "evaluation_window": dict(self.evaluation_window),
        }


@dataclass(frozen=True)
class EligibilityResult:
    """Outcome of applying the configured calibration evidence thresholds."""

    status: CalibrationStatus
    reasons: tuple[str, ...] = ()
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def is_eligible(self) -> bool:
        return self.status is CalibrationStatus.CALIBRATED

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "eligible": self.is_eligible,
            "reasons": list(self.reasons),
            "checks": {key: dict(value) for key, value in self.checks.items()},
        }


class CalibratorInterface(Protocol):
    """Duck-typed contract implemented by every calibrator."""

    method: CalibrationMethod
    labels: tuple[int, ...]
    n_samples: int

    def fit(self, proba: np.ndarray, y: np.ndarray) -> Any: ...

    def transform(self, proba: np.ndarray) -> np.ndarray: ...

    def to_dict(self) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Small numerical helpers shared by the calibrators
# ---------------------------------------------------------------------------

_EPS = 1e-12


def normalize_rows(proba: np.ndarray) -> np.ndarray:
    """Return non-negative, row-normalised probabilities.

    Rows that sum to zero (or contain invalid values) are replaced with a
    uniform distribution so downstream metrics never receive NaN.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise CalibrationError(f"probabilities must be 2-dimensional, got {proba.shape}")
    safe = np.where(np.isfinite(proba), proba, 0.0)
    safe = np.clip(safe, 0.0, None)
    totals = safe.sum(axis=1, keepdims=True)
    uniform = np.full_like(safe, 1.0 / safe.shape[1])
    return np.where(totals > _EPS, safe / np.where(totals > _EPS, totals, 1.0), uniform)


def align_to_labels(
    proba: np.ndarray,
    source_labels: tuple[int, ...],
    target_labels: tuple[int, ...] = DEFAULT_LABELS,
) -> np.ndarray:
    """Re-order probability columns from ``source_labels`` to ``target_labels``.

    Classes absent from ``source_labels`` receive probability 0.  This keeps
    ATLAS's ``[-1, 0, 1]`` order stable across datasets with missing classes.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise CalibrationError(f"probabilities must be 2-dimensional, got {proba.shape}")
    if proba.shape[1] != len(source_labels):
        raise CalibrationError(
            f"probability row has {proba.shape[1]} column(s) for "
            f"{len(source_labels)} label(s)"
        )
    aligned = np.zeros((proba.shape[0], len(target_labels)), dtype=float)
    position = {int(label): index for index, label in enumerate(target_labels)}
    for column, label in enumerate(source_labels):
        target = position.get(int(label))
        if target is None:
            raise CalibrationError(
                f"Calibrator label {label} is not part of ATLAS labels {target_labels}"
            )
        aligned[:, target] = proba[:, column]
    return aligned


def validate_label_rows(
    proba: np.ndarray,
    y: np.ndarray,
    labels: tuple[int, ...] = DEFAULT_LABELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned probability rows and labels, returning NumPy arrays."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y)
    if proba.ndim != 2 or proba.shape[1] != len(labels):
        raise CalibrationError(
            f"proba must have shape (n, {len(labels)}), got {proba.shape}"
        )
    if len(proba) != len(y):
        raise CalibrationError(
            f"proba and y must be aligned: {len(proba)} != {len(y)}"
        )
    if not np.all(np.isfinite(proba)):
        raise CalibrationError("probabilities contain NaN or Inf values")
    unknown = sorted({int(value) for value in y} - {int(label) for label in labels})
    if unknown:
        raise CalibrationError(f"labels outside {labels}: {unknown}")
    return proba, y


def stable_sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


class CalibrationMixin:
    """Attach a fitted calibrator to a direction classifier.

    The mixin never changes a regressor: calibration only applies to models
    that emit class probabilities.
    """

    #: Whether the attached calibrated probabilities passed evidence checks.
    probability_calibrated: bool = False

    #: Calibration status reported with predictions.
    calibration_status: str = CalibrationStatus.UNCALIBRATED.value

    #: Fitted calibrator object (duck-typed ``CalibratorInterface``).
    calibrator: Any | None = None

    #: Provenance for the attached calibrator.
    calibration_metadata: dict[str, Any] | None = None

    def attach_calibrator(
        self,
        calibrator: Any,
        *,
        metadata: dict[str, Any] | None = None,
        eligible: bool,
    ) -> None:
        """Attach a fitted calibrator and its provenance.

        ``eligible`` must reflect an explicit evidence decision; a calibrator
        that exists but lacks evidence is attached with status
        ``INSUFFICIENT_EVIDENCE`` and is not used for reported probabilities.
        """
        if not getattr(self, "probability_applicable", True):
            raise TypeError(
                "Calibration is only defined for direction classifiers; "
                "regressors must not receive probability outputs."
            )
        self.calibrator = calibrator
        self.calibration_metadata = dict(metadata or {})
        self.probability_calibrated = bool(eligible)
        self.calibration_status = (
            CalibrationStatus.CALIBRATED.value
            if eligible
            else CalibrationStatus.INSUFFICIENT_EVIDENCE.value
        )

    def detach_calibrator(self) -> None:
        """Remove any attached calibrator."""
        self.calibrator = None
        self.calibration_metadata = None
        self.probability_calibrated = False
        self.calibration_status = CalibrationStatus.UNCALIBRATED.value

    def calibrate_probability_row(
        self, raw_row: np.ndarray
    ) -> tuple[np.ndarray | None, CalibrationStatus]:
        """Return ``(calibrated_row, status)`` for one aligned raw row."""
        if self.calibrator is None:
            return None, CalibrationStatus.UNCALIBRATED

        labels = tuple(getattr(self.calibrator, "labels", ()) or ())
        model_labels = DEFAULT_LABELS
        if labels and not set(labels).issubset(set(model_labels)):
            return None, CalibrationStatus.UNAVAILABLE
        try:
            calibrated = self.calibrator.transform(
                np.asarray(raw_row, dtype=float).reshape(1, -1)
            )
        except Exception:  # noqa: BLE001 - incompatible calibrator => unavailable
            return None, CalibrationStatus.UNAVAILABLE
        calibrated = np.asarray(calibrated, dtype=float)
        if calibrated.shape != (1, len(model_labels)) or not np.all(
            np.isfinite(calibrated)
        ):
            return None, CalibrationStatus.UNAVAILABLE
        status = (
            CalibrationStatus.CALIBRATED
            if self.probability_calibrated
            else CalibrationStatus.INSUFFICIENT_EVIDENCE
        )
        return calibrated[0], status
