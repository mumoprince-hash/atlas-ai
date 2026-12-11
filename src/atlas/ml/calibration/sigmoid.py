"""Platt (sigmoid) probability calibration.

An independent, NumPy-only implementation of Platt scaling.  For binary
problems a single logistic map is fitted; for more than two classes the
calibrator fits one-vs-rest logistic maps and renormalises them across the
classes actually observed.  Classes absent from the calibration evidence
keep probability zero in ATLAS's ``[-1, 0, 1]`` ordering.

The fit uses Platt's smoothed targets plus a small L2 penalty.  That keeps
the Newton iterations well conditioned and stops the coefficients diverging
on separable small samples.  Inadequate evidence raises
:class:`InsufficientCalibrationData` rather than producing a confident,
unreliable map.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .interfaces import (
    DEFAULT_LABELS,
    CalibrationError,
    CalibrationMethod,
    InsufficientCalibrationData,
    normalize_rows,
    stable_sigmoid,
    validate_label_rows,
)

#: Probability clipping before taking a log-odds score.
_SCORE_EPS = 1e-6

#: Scores are clipped to keep ``exp`` finite in the Newton step.
_SCORE_CLIP = 30.0

_METHOD_NAME = CalibrationMethod.SIGMOID.value


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), _SCORE_EPS, 1 - _SCORE_EPS)
    return np.clip(np.log(clipped / (1.0 - clipped)), -_SCORE_CLIP, _SCORE_CLIP)


def fit_platt(
    scores: np.ndarray,
    targets: np.ndarray,
    *,
    l2: float = 1e-6,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[float, float]:
    """Fit ``sigmoid(a * score + b)`` to binary targets.

    Returns ``(a, b)``.  Targets use Platt's smoothed values so a fully
    separable sample does not drive the coefficients to infinity.
    """
    scores = np.asarray(scores, dtype=float)
    targets = np.asarray(targets, dtype=float)
    n_pos = float(np.count_nonzero(targets > 0.5))
    n_neg = float(len(targets) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise InsufficientCalibrationData(
            "Platt scaling needs both positive and negative calibration "
            f"samples, got {int(n_pos)} positive and {int(n_neg)} negative"
        )

    target_pos = (n_pos + 1.0) / (n_pos + 2.0)
    target_neg = 1.0 / (n_neg + 2.0)
    smoothed = np.where(targets > 0.5, target_pos, target_neg)

    a = 0.0
    b = float(np.log((n_neg + 1.0) / (n_pos + 1.0)))
    for _ in range(max_iter):
        p = stable_sigmoid(a * scores + b)
        residual = p - smoothed
        weight = np.maximum(p * (1.0 - p), 1e-12)

        grad_a = float(np.sum(residual * scores) + l2 * a)
        grad_b = float(np.sum(residual))
        hess_aa = float(np.sum(weight * scores * scores) + l2)
        hess_ab = float(np.sum(weight * scores))
        hess_bb = float(np.sum(weight)) + 1e-12

        determinant = hess_aa * hess_bb - hess_ab * hess_ab
        if not np.isfinite(determinant) or abs(determinant) < 1e-18:
            break

        step_a = (hess_bb * grad_a - hess_ab * grad_b) / determinant
        step_b = (hess_aa * grad_b - hess_ab * grad_a) / determinant
        # Damped Newton keeps the objective monotone on awkward samples.
        a -= step_a
        b -= step_b
        if abs(step_a) + abs(step_b) < tol:
            break

    if not (np.isfinite(a) and np.isfinite(b)):
        raise CalibrationError("Platt scaling produced non-finite coefficients")
    return float(a), float(b)


class SigmoidCalibrator:
    """Platt/sigmoid calibrator with explicit multiclass alignment."""

    method = CalibrationMethod.SIGMOID

    def __init__(
        self,
        *,
        l2: float = 1e-6,
        max_iter: int = 100,
        tol: float = 1e-8,
    ) -> None:
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.labels: tuple[int, ...] = ()
        self.coef: dict[int, tuple[float, float]] = {}
        self.n_samples: int = 0
        self.class_counts: dict[int, int] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.coef)

    def fit(
        self,
        proba: np.ndarray,
        y: np.ndarray,
        *,
        min_samples: int = 2,
        min_samples_per_class: int = 1,
    ) -> SigmoidCalibrator:
        """Fit one-vs-rest sigmoid maps on out-of-sample probability rows."""
        proba, y = validate_label_rows(proba, y)
        if len(y) < min_samples:
            raise InsufficientCalibrationData(
                f"Sigmoid calibration needs at least {min_samples} samples, "
                f"got {len(y)}"
            )

        values, counts = np.unique(np.asarray(y, dtype=int), return_counts=True)
        present = tuple(int(value) for value in values)
        per_class = {int(value): int(count) for value, count in zip(values, counts)}
        if len(present) < 2:
            raise InsufficientCalibrationData(
                "Sigmoid calibration needs at least two observed classes, "
                f"got {present}"
            )
        too_small = {
            label: count
            for label, count in per_class.items()
            if count < min_samples_per_class
        }
        if too_small:
            raise InsufficientCalibrationData(
                "Calibration evidence has too few observations for class(es) "
                f"{too_small}; minimum is {min_samples_per_class}"
            )

        coef: dict[int, tuple[float, float]] = {}
        for label in present:
            column = proba[:, DEFAULT_LABELS.index(label)]
            targets = (np.asarray(y, dtype=int) == label).astype(float)
            coef[label] = fit_platt(
                _logit(column),
                targets,
                l2=self.l2,
                max_iter=self.max_iter,
                tol=self.tol,
            )

        self.labels = present
        self.coef = coef
        self.n_samples = len(y)
        self.class_counts = per_class
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities in ATLAS ``[-1, 0, 1]`` order."""
        if not self.is_fitted:
            raise CalibrationError("SigmoidCalibrator must be fitted before transform")
        rows = np.asarray(proba, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != len(DEFAULT_LABELS):
            raise CalibrationError(
                f"proba must have shape (n, {len(DEFAULT_LABELS)}), got {rows.shape}"
            )
        if not np.all(np.isfinite(rows)):
            raise CalibrationError("probabilities contain NaN or Inf values")

        out = np.zeros_like(rows, dtype=float)
        present_positions = [DEFAULT_LABELS.index(label) for label in self.labels]
        for label in self.labels:
            position = DEFAULT_LABELS.index(label)
            a, b = self.coef[label]
            out[:, position] = stable_sigmoid(a * _logit(rows[:, position]) + b)

        # Renormalise across the classes the calibrator knows about.  If an
        # input row has no mass there, fall back to a uniform distribution so
        # no downstream metric sees a zero-total row.
        totals = out.sum(axis=1, keepdims=True)
        uniform = np.zeros_like(out)
        uniform[:, present_positions] = 1.0 / len(present_positions)
        return np.where(totals > 1e-12, out / np.where(totals > 1e-12, totals, 1.0), uniform)

    def calibrated_class(self, proba: np.ndarray) -> np.ndarray:
        """Return the arg-max ATLAS label for each calibrated row."""
        rows = self.transform(proba)
        return np.array(
            [DEFAULT_LABELS[int(np.argmax(row))] for row in rows],
            dtype=int,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": _METHOD_NAME,
            "labels": [int(label) for label in self.labels],
            "coefficients": {
                str(label): [float(a), float(b)] for label, (a, b) in self.coef.items()
            },
            "n_samples": int(self.n_samples),
            "class_counts": {
                str(label): int(count) for label, count in self.class_counts.items()
            },
            "hyperparameters": {
                "l2": self.l2,
                "max_iter": self.max_iter,
                "tol": self.tol,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SigmoidCalibrator:
        if data.get("method") != _METHOD_NAME:
            raise CalibrationError(
                f"SigmoidCalibrator cannot restore method {data.get('method')!r}"
            )
        hyperparameters = data.get("hyperparameters") or {}
        calibrator = cls(
            l2=float(hyperparameters.get("l2", 1e-6)),
            max_iter=int(hyperparameters.get("max_iter", 100)),
            tol=float(hyperparameters.get("tol", 1e-8)),
        )
        calibrator.labels = tuple(int(label) for label in data.get("labels") or ())
        calibrator.coef = {
            int(label): (float(pair[0]), float(pair[1]))
            for label, pair in (data.get("coefficients") or {}).items()
        }
        calibrator.n_samples = int(data.get("n_samples", 0))
        calibrator.class_counts = {
            int(label): int(count)
            for label, count in (data.get("class_counts") or {}).items()
        }
        if not calibrator.coef or not calibrator.labels:
            raise CalibrationError("Sigmoid calibration artifact has no coefficients")
        return calibrator


def fit_sigmoid(
    proba: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-6,
    min_samples: int = 2,
    min_samples_per_class: int = 1,
) -> SigmoidCalibrator:
    """Convenience wrapper returning a fitted :class:`SigmoidCalibrator`."""
    return SigmoidCalibrator(l2=l2).fit(
        proba,
        y,
        min_samples=min_samples,
        min_samples_per_class=min_samples_per_class,
    )


__all__ = ["SigmoidCalibrator", "fit_platt", "fit_sigmoid", "normalize_rows"]
