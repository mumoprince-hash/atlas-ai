"""Isotonic probability calibration.

A NumPy-only pool-adjacent-violators (PAVA) implementation.  Isotonic
regression is more flexible than Platt scaling but needs materially more
out-of-sample evidence, so it is refused below a configurable sample floor
and when a class has too few observations.

As with the sigmoid calibrator, multiclass support is one-vs-rest with
explicit alignment to ATLAS's ``[-1, 0, 1]`` class order and renormalisation
across the observed classes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .interfaces import (
    DEFAULT_LABELS,
    CalibrationError,
    CalibrationMethod,
    InsufficientCalibrationData,
    validate_label_rows,
)

_METHOD_NAME = CalibrationMethod.ISOTONIC.value

#: Minimum number of distinct raw scores before an isotonic map is meaningful.
_MIN_DISTINCT_SCORES = 3


def pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the monotone non-decreasing least-squares fit (PAVA).

    ``values`` are block means and ``weights`` their integer counts.  The
    returned array has one fitted value per input element.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.shape != weights.shape:
        raise CalibrationError("PAVA values and weights must be aligned")
    if len(values) == 0:
        raise CalibrationError("PAVA requires at least one value")

    block_values: list[float] = []
    block_weights: list[float] = []
    for value, weight in zip(values, weights, strict=True):
        block_values.append(float(value))
        block_weights.append(float(weight))
        while len(block_values) >= 2 and block_values[-2] > block_values[-1]:
            last_value = block_values.pop()
            last_weight = block_weights.pop()
            previous_value = block_values.pop()
            previous_weight = block_weights.pop()
            total_weight = previous_weight + last_weight
            block_values.append(
                (previous_value * previous_weight + last_value * last_weight)
                / total_weight
            )
            block_weights.append(total_weight)

    fitted: list[float] = []
    for value, weight in zip(block_values, block_weights, strict=True):
        fitted.extend([value] * round(weight))
    return np.asarray(fitted, dtype=float)


def fit_isotonic(
    scores: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a monotone map from ``scores`` to binary ``targets``.

    Returns ``(unique_scores, fitted_probabilities)`` suitable for
    :func:`numpy.interp`.
    """
    scores = np.asarray(scores, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if scores.shape != targets.shape:
        raise CalibrationError("scores and targets must be aligned")
    if len(scores) == 0:
        raise InsufficientCalibrationData("Isotonic calibration needs samples")

    unique_scores, inverse = np.unique(scores, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique_scores)).astype(float)
    sums = np.bincount(inverse, weights=targets, minlength=len(unique_scores))
    block_means = sums / counts
    fitted = pava(block_means, counts)
    return unique_scores, np.clip(fitted, 0.0, 1.0)


class IsotonicCalibrator:
    """Isotonic calibrator with explicit multiclass class alignment."""

    method = CalibrationMethod.ISOTONIC

    def __init__(self, *, min_samples: int = 200, min_samples_per_class: int = 25) -> None:
        self.min_samples = int(min_samples)
        self.min_samples_per_class = int(min_samples_per_class)
        self.labels: tuple[int, ...] = ()
        self.maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.n_samples: int = 0
        self.class_counts: dict[int, int] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.maps)

    def fit(self, proba: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        """Fit one-vs-rest isotonic maps on out-of-sample probability rows."""
        proba, y = validate_label_rows(proba, y)
        if len(y) < self.min_samples:
            raise InsufficientCalibrationData(
                f"Isotonic calibration needs at least {self.min_samples} "
                f"out-of-sample samples, got {len(y)}"
            )

        values, counts = np.unique(np.asarray(y, dtype=int), return_counts=True)
        present = tuple(int(value) for value in values)
        per_class = {int(value): int(count) for value, count in zip(values, counts)}
        if len(present) < 2:
            raise InsufficientCalibrationData(
                "Isotonic calibration needs at least two observed classes, "
                f"got {present}"
            )
        too_small = {
            label: count
            for label, count in per_class.items()
            if count < self.min_samples_per_class
        }
        if too_small:
            raise InsufficientCalibrationData(
                "Calibration evidence has too few observations for class(es) "
                f"{too_small}; minimum is {self.min_samples_per_class}"
            )

        maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for label in present:
            column = proba[:, DEFAULT_LABELS.index(label)]
            targets = (np.asarray(y, dtype=int) == label).astype(float)
            if len(np.unique(column)) < _MIN_DISTINCT_SCORES:
                raise InsufficientCalibrationData(
                    "Isotonic calibration needs at least "
                    f"{_MIN_DISTINCT_SCORES} distinct raw scores for class "
                    f"{label}; the sample is degenerate"
                )
            maps[label] = fit_isotonic(column, targets)

        self.labels = present
        self.maps = maps
        self.n_samples = len(y)
        self.class_counts = per_class
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities in ATLAS ``[-1, 0, 1]`` order."""
        if not self.is_fitted:
            raise CalibrationError("IsotonicCalibrator must be fitted before transform")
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
            scores, fitted = self.maps[label]
            out[:, position] = np.interp(
                np.clip(rows[:, position], float(scores[0]), float(scores[-1])),
                scores,
                fitted,
                left=float(fitted[0]),
                right=float(fitted[-1]),
            )

        totals = out.sum(axis=1, keepdims=True)
        uniform = np.zeros_like(out)
        uniform[:, present_positions] = 1.0 / len(present_positions)
        return np.where(totals > 1e-12, out / np.where(totals > 1e-12, totals, 1.0), uniform)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": _METHOD_NAME,
            "labels": [int(label) for label in self.labels],
            "maps": {
                str(label): {
                    "scores": [float(value) for value in scores],
                    "fitted": [float(value) for value in fitted],
                }
                for label, (scores, fitted) in self.maps.items()
            },
            "n_samples": int(self.n_samples),
            "class_counts": {
                str(label): int(count) for label, count in self.class_counts.items()
            },
            "hyperparameters": {
                "min_samples": self.min_samples,
                "min_samples_per_class": self.min_samples_per_class,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IsotonicCalibrator:
        if data.get("method") != _METHOD_NAME:
            raise CalibrationError(
                f"IsotonicCalibrator cannot restore method {data.get('method')!r}"
            )
        hyperparameters = data.get("hyperparameters") or {}
        calibrator = cls(
            min_samples=int(hyperparameters.get("min_samples", 200)),
            min_samples_per_class=int(hyperparameters.get("min_samples_per_class", 25)),
        )
        calibrator.labels = tuple(int(label) for label in data.get("labels") or ())
        calibrator.maps = {}
        for label, payload in (data.get("maps") or {}).items():
            scores = np.asarray(payload.get("scores") or [], dtype=float)
            fitted = np.asarray(payload.get("fitted") or [], dtype=float)
            if len(scores) == 0 or len(scores) != len(fitted):
                raise CalibrationError(
                    f"Isotonic calibration map for class {label} is malformed"
                )
            calibrator.maps[int(label)] = (scores, fitted)
        calibrator.n_samples = int(data.get("n_samples", 0))
        calibrator.class_counts = {
            int(label): int(count)
            for label, count in (data.get("class_counts") or {}).items()
        }
        if not calibrator.maps or not calibrator.labels:
            raise CalibrationError("Isotonic calibration artifact has no maps")
        return calibrator


def fit_isotonic_calibrator(
    proba: np.ndarray,
    y: np.ndarray,
    *,
    min_samples: int = 200,
    min_samples_per_class: int = 25,
) -> IsotonicCalibrator:
    """Convenience wrapper returning a fitted :class:`IsotonicCalibrator`."""
    return IsotonicCalibrator(
        min_samples=min_samples,
        min_samples_per_class=min_samples_per_class,
    ).fit(proba, y)


__all__ = ["IsotonicCalibrator", "fit_isotonic", "fit_isotonic_calibrator", "pava"]
