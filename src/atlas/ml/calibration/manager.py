"""Calibration orchestration with strict chronological leakage prevention.

The manager plans two disjoint, strictly later windows after the rows used
to train and select a model:

1. a **calibration** window whose out-of-sample predictions fit the
   calibrator, and
2. an **evaluation** window that is strictly later than the calibration
   outcomes and is never used to fit anything.

Any rows beyond the evaluation window are recorded as an untouched final
holdout.  Every boundary is checked before a fit happens, and the plan is
persisted with the artifact so the leakage audit is reproducible.

A calibrator that exists but lacks sufficient evidence is *not* treated as
usable: :class:`CalibrationStatus.INSUFFICIENT_EVIDENCE` is returned
explicitly.  Nothing in this module promotes a model or places a trade.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .evaluator import evaluate_calibration
from .interfaces import (
    DEFAULT_LABELS,
    CalibrationConfig,
    CalibrationError,
    CalibrationEvidence,
    CalibrationLeakageError,
    CalibrationMethod,
    CalibrationPlan,
    CalibrationStatus,
    CalibrationWindow,
    EligibilityResult,
    InsufficientCalibrationData,
)
from .isotonic import IsotonicCalibrator
from .sigmoid import SigmoidCalibrator


@dataclass(frozen=True)
class CalibrationFitResult:
    """Everything produced by a calibration attempt, including refusals."""

    calibrator: Any | None
    evidence: CalibrationEvidence | None
    eligibility: EligibilityResult
    plan: CalibrationPlan
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> CalibrationStatus:
        return self.eligibility.status

    @property
    def is_usable(self) -> bool:
        return self.calibrator is not None and self.eligibility.is_eligible


def _make_calibrator(config: CalibrationConfig) -> Any:
    if config.method is CalibrationMethod.ISOTONIC:
        return IsotonicCalibrator(
            min_samples=config.isotonic_min_samples,
            min_samples_per_class=config.min_samples_per_class,
        )
    if config.method is CalibrationMethod.SIGMOID:
        return SigmoidCalibrator(l2=config.sigmoid_l2)
    raise CalibrationError(f"Unsupported calibration method: {config.method}")


def collect_probabilities(
    model: Any,
    X: np.ndarray,
    window: CalibrationWindow,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect out-of-sample probabilities for a window.

    Returns ``(proba, decision_rows)``.  Rows where the model abstains are
    dropped, and the decision-bar indices are returned so the provenance is
    auditable.
    """
    X = np.asarray(X, dtype=float)
    if window.decision_end > len(X):
        raise CalibrationError(
            f"Window '{window.name}' ends at row {window.decision_end}, beyond "
            f"the available {len(X)} feature rows"
        )

    rows: list[np.ndarray] = []
    kept: list[int] = []
    for row in range(window.decision_start, window.decision_end):
        proba = model.predict_proba(X[row : row + 1])
        if proba is None:
            continue
        row_values = np.asarray(proba, dtype=float).reshape(-1)
        if row_values.shape[0] != len(DEFAULT_LABELS):
            raise CalibrationError(
                "Model probabilities are not aligned to ATLAS labels "
                f"{DEFAULT_LABELS}: got {row_values.shape[0]} column(s)"
            )
        if not np.all(np.isfinite(row_values)):
            continue
        rows.append(row_values)
        kept.append(row)

    if not rows:
        return np.zeros((0, len(DEFAULT_LABELS))), np.zeros(0, dtype=int)
    return np.vstack(rows), np.asarray(kept, dtype=int)


def _labels_for_model(model: Any) -> tuple[int, ...]:
    """Return the ATLAS labels the model can emit probabilities for."""
    classification = getattr(model, "classification_classes", None)
    if classification:
        return tuple(int(label) for label in classification)
    return DEFAULT_LABELS


class CalibrationManager:
    """Plans, fits and judges calibration evidence."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def plan_windows(
        self,
        *,
        val_end_row: int,
        n_rows: int,
        label_horizon: int = 1,
        purge_rows: int | None = None,
        train_end_row: int | None = None,
    ) -> CalibrationPlan:
        """Build the chronological fit/evaluate/holdout plan.

        ``val_end_row`` is the exclusive end of the rows used for early
        stopping and model selection.  Calibration begins only after that
        boundary plus the label horizon, so no validation outcome can
        influence the calibrator.
        """
        if label_horizon < 1:
            raise CalibrationError(f"label_horizon must be >= 1, got {label_horizon}")
        if n_rows < 3:
            raise CalibrationError("At least 3 feature rows are required")
        if not 0 <= val_end_row < n_rows:
            raise CalibrationError(
                f"val_end_row={val_end_row} is outside 0..{n_rows - 1}"
            )
        if train_end_row is None:
            train_end_row = max(0, val_end_row - 1)
        if train_end_row >= val_end_row:
            raise CalibrationError(
                "train_end_row must be before val_end_row so validation is "
                "genuinely out-of-sample for the model"
            )
        purge = self.config.purge_rows if purge_rows is None else int(purge_rows)
        if purge < 0:
            raise CalibrationError("purge_rows must be >= 0")

        gap = label_horizon + purge
        cal_start = val_end_row + label_horizon
        usable = n_rows - cal_start - 2 * gap
        if usable < 3 * max(1, self.config.min_segment_rows):
            raise CalibrationError(
                "Not enough out-of-sample rows for a calibration plan: "
                f"usable={usable} after val_end_row={val_end_row}, "
                f"horizon={label_horizon}, purge={purge}. "
                "Provide more history or a smaller evaluation demand."
            )

        cal_n = int(usable * self.config.cal_fraction)
        eval_n = int(usable * self.config.evaluation_fraction)
        holdout_n = usable - cal_n - eval_n
        minimum = max(1, self.config.min_segment_rows)
        if cal_n < minimum or eval_n < minimum:
            raise CalibrationError(
                f"Calibration plan segments are too small: calibration={cal_n}, "
                f"evaluation={eval_n}, minimum={minimum}"
            )

        cal_end = cal_start + cal_n
        eval_start = cal_end + gap
        eval_end = eval_start + eval_n
        holdout_start = eval_end if holdout_n > 0 else None
        if eval_end > n_rows:
            raise CalibrationError(
                f"Evaluation window ends at {eval_end}, beyond {n_rows} rows"
            )

        plan = CalibrationPlan(
            calibration=CalibrationWindow(
                name="calibration",
                decision_start=cal_start,
                decision_end=cal_end,
                outcome_end=cal_end + label_horizon,
                n_rows=cal_n,
                label_horizon=label_horizon,
            ),
            evaluation=CalibrationWindow(
                name="evaluation",
                decision_start=eval_start,
                decision_end=eval_end,
                outcome_end=eval_end + label_horizon,
                n_rows=eval_n,
                label_horizon=label_horizon,
            ),
            train_end_row=train_end_row,
            val_end_row=val_end_row,
            holdout_start_row=holdout_start,
            purge_rows=purge,
        )
        plan.assert_no_leakage()
        if plan.evaluation.outcome_end > n_rows + label_horizon:
            raise CalibrationError("Evaluation outcomes extend beyond the data")
        return plan

    # ------------------------------------------------------------------
    # Fitting and evaluation
    # ------------------------------------------------------------------

    def fit(
        self,
        raw_proba: np.ndarray,
        y: np.ndarray,
        *,
        calibration_rows: np.ndarray | None = None,
    ) -> Any:
        """Fit a calibrator on out-of-sample probability rows only."""
        calibrator = _make_calibrator(self.config)
        self._validate_fit_inputs(raw_proba, y, calibration_rows)
        if self.config.method is CalibrationMethod.SIGMOID:
            calibrator.fit(
                raw_proba,
                y,
                min_samples=self.config.min_calibration_samples,
                min_samples_per_class=self.config.min_samples_per_class,
            )
        else:
            calibrator.fit(raw_proba, y)
        return calibrator

    def _validate_fit_inputs(
        self,
        raw_proba: np.ndarray,
        y: np.ndarray,
        calibration_rows: np.ndarray | None,
    ) -> None:
        raw_proba = np.asarray(raw_proba, dtype=float)
        y = np.asarray(y)
        if raw_proba.ndim != 2 or raw_proba.shape[1] != len(DEFAULT_LABELS):
            raise CalibrationError(
                f"Calibration probabilities must have shape (n, {len(DEFAULT_LABELS)}), "
                f"got {raw_proba.shape}"
            )
        if len(raw_proba) != len(y):
            raise CalibrationError(
                f"Calibration probabilities and labels are misaligned: "
                f"{len(raw_proba)} != {len(y)}"
            )
        if len(y) == 0:
            raise InsufficientCalibrationData(
                "No out-of-sample predictions were available for calibration"
            )
        unknown = sorted({int(value) for value in y} - set(DEFAULT_LABELS))
        if unknown:
            raise CalibrationError(f"Labels outside {DEFAULT_LABELS}: {unknown}")
        if calibration_rows is not None:
            rows = np.asarray(calibration_rows, dtype=int)
            if len(rows) > 0 and np.any(np.diff(rows) <= 0):
                raise CalibrationLeakageError(
                    "Calibration rows must be strictly increasing in time"
                )

    def fit_and_evaluate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        plan: CalibrationPlan,
        *,
        model_metadata: dict[str, Any] | None = None,
    ) -> CalibrationFitResult:
        """Fit on the calibration window and evaluate on the later window.

        Refuses models that cannot emit probabilities (regressors), and
        refuses any plan whose boundaries violate chronological ordering.
        A calibrator that cannot be fitted for lack of evidence is reported
        with status ``INSUFFICIENT_EVIDENCE`` rather than raising.
        """
        if not getattr(model, "probability_applicable", True):
            raise TypeError(
                "Regressors do not produce class probabilities and must not "
                "receive a probability calibrator"
            )
        if getattr(model, "label_type", "direction") != "direction":
            raise TypeError(
                "Calibration is only defined for direction classifiers; "
                f"this model labels {getattr(model, 'label_type', 'unknown')!r}"
            )

        plan.assert_no_leakage()
        y = np.asarray(y)
        if len(y) != len(np.asarray(X)):
            raise CalibrationError(
                f"Labels ({len(y)}) and feature rows ({len(np.asarray(X))}) "
                "must be aligned"
            )

        raw_cal, cal_rows = collect_probabilities(model, X, plan.calibration)
        if len(cal_rows) > 0:
            y_cal = y[cal_rows]
        else:
            y_cal = np.zeros(0, dtype=int)

        metadata = dict(model_metadata or {})
        metadata.update(
            {
                "config": asdict(self.config),
                "plan": plan.to_dict(),
                "model_labels": [int(label) for label in _labels_for_model(model)],
                "calibration_decision_rows": [int(row) for row in cal_rows],
            }
        )

        try:
            calibrator = self.fit(raw_cal, y_cal, calibration_rows=cal_rows)
        except InsufficientCalibrationData as exc:
            return CalibrationFitResult(
                calibrator=None,
                evidence=None,
                eligibility=EligibilityResult(
                    status=CalibrationStatus.INSUFFICIENT_EVIDENCE,
                    reasons=(str(exc),),
                    checks={},
                ),
                plan=plan,
                metadata=metadata,
            )

        raw_eval, eval_rows = collect_probabilities(model, X, plan.evaluation)
        if len(eval_rows) == 0:
            return CalibrationFitResult(
                calibrator=calibrator,
                evidence=None,
                eligibility=EligibilityResult(
                    status=CalibrationStatus.INSUFFICIENT_EVIDENCE,
                    reasons=("The evaluation window produced no predictions",),
                    checks={},
                ),
                plan=plan,
                metadata=metadata,
            )

        y_eval = y[eval_rows]
        calibrated_eval = calibrator.transform(raw_eval)
        evidence = evaluate_calibration(
            raw_eval,
            calibrated_eval,
            y_eval,
            config=self.config,
            evaluation_window={
                "decision_rows": [int(row) for row in eval_rows],
                **plan.evaluation.to_dict(),
            },
        )
        eligibility = self.evaluate_eligibility(
            evidence,
            calibration_n_samples=len(y_cal),
            calibration_class_counts=_class_counts(y_cal),
            evaluation_n_samples=len(y_eval),
        )
        metadata["calibration_class_counts"] = _class_counts(y_cal)
        metadata["evaluation_class_counts"] = _class_counts(y_eval)
        return CalibrationFitResult(
            calibrator=calibrator,
            evidence=evidence,
            eligibility=eligibility,
            plan=plan,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Eligibility
    # ------------------------------------------------------------------

    def evaluate_eligibility(
        self,
        evidence: CalibrationEvidence,
        *,
        calibration_n_samples: int,
        calibration_class_counts: dict[str, int],
        evaluation_n_samples: int,
    ) -> EligibilityResult:
        """Apply the configured evidence thresholds to a fitted calibrator."""
        config = self.config
        checks: dict[str, dict[str, Any]] = {}
        reasons: list[str] = []

        def record(name: str, observed: Any, required: Any, passed: bool) -> None:
            checks[name] = {
                "observed": observed,
                "required": required,
                "passed": bool(passed),
            }
            if not passed:
                reasons.append(f"{name}: observed {observed}, required {required}")

        record(
            "minimum_calibration_samples",
            calibration_n_samples,
            config.min_calibration_samples,
            calibration_n_samples >= config.min_calibration_samples,
        )
        smallest_class = min(calibration_class_counts.values(), default=0)
        record(
            "minimum_samples_per_class",
            smallest_class,
            config.min_samples_per_class,
            bool(calibration_class_counts)
            and smallest_class >= config.min_samples_per_class,
        )
        record(
            "minimum_evaluation_samples",
            evaluation_n_samples,
            config.min_evaluation_samples,
            evaluation_n_samples >= config.min_evaluation_samples,
        )

        raw_brier = evidence.metrics_raw.get("brier_score")
        calibrated_brier = (evidence.metrics_calibrated or {}).get("brier_score")
        improvement = (
            None
            if raw_brier is None or calibrated_brier is None
            else float(raw_brier - calibrated_brier)
        )
        record(
            "minimum_brier_improvement",
            improvement,
            config.min_improvement_brier,
            improvement is not None and improvement >= config.min_improvement_brier,
        )

        ece = (evidence.metrics_calibrated or {}).get("expected_calibration_error")
        record(
            "maximum_expected_calibration_error",
            ece,
            config.max_expected_calibration_error,
            ece is not None and ece <= config.max_expected_calibration_error,
        )
        mce = (evidence.metrics_calibrated or {}).get("maximum_calibration_error")
        record(
            "maximum_calibration_error",
            mce,
            config.max_calibration_error,
            mce is not None and mce <= config.max_calibration_error,
        )

        stability = evidence.stability or {}
        windows = int(stability.get("n_windows") or 0)
        dispersion = stability.get("ece_std")
        record(
            "minimum_stability_windows",
            windows,
            config.min_stability_windows,
            windows >= config.min_stability_windows,
        )
        record(
            "maximum_ece_dispersion",
            dispersion,
            config.max_ece_dispersion,
            dispersion is not None and float(dispersion) <= config.max_ece_dispersion,
        )
        record(
            "evaluation_sample_adequate",
            bool(evidence.sample_adequate),
            True,
            bool(evidence.sample_adequate),
        )

        status = (
            CalibrationStatus.CALIBRATED
            if not reasons
            else CalibrationStatus.INSUFFICIENT_EVIDENCE
        )
        return EligibilityResult(status=status, reasons=tuple(reasons), checks=checks)


def _class_counts(y: np.ndarray) -> dict[str, int]:
    if len(y) == 0:
        return {}
    values, counts = np.unique(np.asarray(y, dtype=int), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


__all__ = [
    "CalibrationFitResult",
    "CalibrationManager",
    "collect_probabilities",
]
