"""Calibration metrics and reliability diagnostics.

All metrics are computed with NumPy.  Every function tolerates tiny samples
and empty bins: empty bins are reported with ``count == 0`` and ``None``
statistics, and metrics are only described as evidence when the caller's
sample thresholds are satisfied.  Nothing here claims profitability, and a
good calibration score is evidence about probability accuracy only.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from .interfaces import (
    DEFAULT_LABELS,
    CalibrationConfig,
    CalibrationError,
    CalibrationEvidence,
    validate_label_rows,
)

_EPS = 1e-15


def _label_positions(y: np.ndarray, labels: tuple[int, ...] = DEFAULT_LABELS) -> np.ndarray:
    lookup = {int(label): index for index, label in enumerate(labels)}
    positions = np.empty(len(y), dtype=int)
    for index, value in enumerate(y):
        position = lookup.get(int(value))
        if position is None:
            raise CalibrationError(f"Label {value} is not in {labels}")
        positions[index] = position
    return positions


def brier_score(
    proba: np.ndarray,
    y: np.ndarray,
    labels: tuple[int, ...] = DEFAULT_LABELS,
) -> float:
    """Multiclass Brier score (mean squared error against one-hot truth).

    Reduces to the usual binary Brier score when only two classes are
    present.  Lower is better.
    """
    proba, y = validate_label_rows(proba, y, labels)
    if len(y) == 0:
        raise CalibrationError("Brier score is undefined for an empty sample")
    positions = _label_positions(y, labels)
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(len(y)), positions] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def log_loss(
    proba: np.ndarray,
    y: np.ndarray,
    labels: tuple[int, ...] = DEFAULT_LABELS,
) -> float:
    """Multiclass log loss (cross-entropy) for aligned probability rows."""
    proba, y = validate_label_rows(proba, y, labels)
    if len(y) == 0:
        raise CalibrationError("Log loss is undefined for an empty sample")
    positions = _label_positions(y, labels)
    clipped = np.clip(proba, _EPS, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    true_probability = clipped[np.arange(len(y)), positions]
    return float(-np.mean(np.log(true_probability)))


def reliability_bins(
    proba: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = 10,
    labels: tuple[int, ...] = DEFAULT_LABELS,
) -> list[dict[str, Any]]:
    """Build confidence/accuracy reliability bins.

    Confidence is the maximum predicted probability; a prediction counts as
    correct when its arg-max label equals the observed label.  Empty bins are
    returned with ``count == 0`` and ``None`` statistics.
    """
    proba, y = validate_label_rows(proba, y, labels)
    if n_bins < 2:
        raise CalibrationError(f"n_bins must be >= 2, got {n_bins}")
    if len(y) == 0:
        return [
            {
                "bin": index,
                "lower": index / n_bins,
                "upper": (index + 1) / n_bins,
                "count": 0,
                "mean_confidence": None,
                "accuracy": None,
                "gap": None,
            }
            for index in range(n_bins)
        ]

    confidence = np.max(proba, axis=1)
    predicted = np.argmax(proba, axis=1)
    positions = _label_positions(y, labels)
    correct = (predicted == positions).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Include confidence == 1.0 in the final bin.
    indices = np.clip(np.digitize(confidence, edges[1:-1], right=False), 0, n_bins - 1)

    bins: list[dict[str, Any]] = []
    for index in range(n_bins):
        mask = indices == index
        count = int(np.count_nonzero(mask))
        if count == 0:
            bins.append(
                {
                    "bin": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        mean_confidence = float(np.mean(confidence[mask]))
        accuracy = float(np.mean(correct[mask]))
        bins.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "gap": float(abs(mean_confidence - accuracy)),
            }
        )
    return bins


def expected_calibration_error(bins: list[dict[str, Any]]) -> float:
    """Sample-weighted mean confidence/accuracy gap over non-empty bins."""
    total = sum(int(bin_["count"]) for bin_ in bins)
    if total == 0:
        return 0.0
    weighted = sum(
        int(bin_["count"]) * float(bin_["gap"])
        for bin_ in bins
        if int(bin_["count"]) > 0 and bin_["gap"] is not None
    )
    return float(weighted / total)


def maximum_calibration_error(bins: list[dict[str, Any]]) -> float:
    """Largest confidence/accuracy gap over non-empty bins."""
    gaps = [
        float(bin_["gap"])
        for bin_ in bins
        if int(bin_["count"]) > 0 and bin_["gap"] is not None
    ]
    return float(max(gaps)) if gaps else 0.0


def evaluate_probabilities(
    proba: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = 10,
    labels: tuple[int, ...] = DEFAULT_LABELS,
) -> dict[str, Any]:
    """Compute the full metric set for one probability series."""
    proba, y = validate_label_rows(proba, y, labels)
    if len(y) == 0:
        raise CalibrationError("Cannot evaluate an empty probability sample")

    bins = reliability_bins(proba, y, n_bins=n_bins, labels=labels)
    confidence = np.max(proba, axis=1)
    predicted = np.argmax(proba, axis=1)
    accuracy = float(np.mean(predicted == _label_positions(y, labels)))

    values, counts = np.unique(np.asarray(y, dtype=int), return_counts=True)
    return {
        "n_samples": len(y),
        "class_counts": {str(int(v)): int(c) for v, c in zip(values, counts)},
        "brier_score": brier_score(proba, y, labels),
        "log_loss": log_loss(proba, y, labels),
        "accuracy": accuracy,
        "mean_confidence": float(np.mean(confidence)),
        "expected_calibration_error": expected_calibration_error(bins),
        "maximum_calibration_error": maximum_calibration_error(bins),
        "reliability_bins": bins,
    }


def calibration_improvement(
    raw_metrics: dict[str, Any],
    calibrated_metrics: dict[str, Any],
) -> dict[str, float]:
    """Report raw-vs-calibrated differences.  Positive means improvement."""
    improvement: dict[str, float] = {}
    for metric in ("brier_score", "log_loss", "expected_calibration_error"):
        if metric in raw_metrics and metric in calibrated_metrics:
            improvement[metric] = float(raw_metrics[metric] - calibrated_metrics[metric])
    raw_brier = raw_metrics.get("brier_score")
    calibrated_brier = calibrated_metrics.get("brier_score")
    if raw_brier and raw_brier > 0 and calibrated_brier is not None:
        improvement["brier_relative"] = float(
            (raw_brier - calibrated_brier) / raw_brier
        )
    return improvement


def _stability(
    calibrated_proba: np.ndarray,
    y: np.ndarray,
    *,
    n_windows: int,
    n_bins: int,
    labels: tuple[int, ...],
) -> dict[str, Any]:
    """Chronological ECE dispersion across the evaluation window."""
    n = len(y)
    if n_windows < 2 or n < n_windows:
        return {
            "n_windows": 0,
            "window_ece": [],
            "window_sample_counts": [],
            "ece_mean": None,
            "ece_std": None,
            "max_window_ece": None,
            "sufficient": False,
        }
    edges = np.linspace(0, n, n_windows + 1).astype(int)
    window_ece: list[float] = []
    counts: list[int] = []
    for start, end in itertools.pairwise(edges):
        if end <= start:
            continue
        window_bins = reliability_bins(
            calibrated_proba[start:end], y[start:end], n_bins=n_bins, labels=labels
        )
        window_ece.append(expected_calibration_error(window_bins))
        counts.append(int(end - start))
    if len(window_ece) < 2:
        return {
            "n_windows": len(window_ece),
            "window_ece": window_ece,
            "window_sample_counts": counts,
            "ece_mean": None,
            "ece_std": None,
            "max_window_ece": None,
            "sufficient": False,
        }
    return {
        "n_windows": len(window_ece),
        "window_ece": window_ece,
        "window_sample_counts": counts,
        "ece_mean": float(np.mean(window_ece)),
        "ece_std": float(np.std(window_ece)),
        "max_window_ece": float(np.max(window_ece)),
        "sufficient": True,
    }


def evaluate_calibration(
    raw_proba: np.ndarray,
    calibrated_proba: np.ndarray,
    y: np.ndarray,
    *,
    config: CalibrationConfig | None = None,
    labels: tuple[int, ...] = DEFAULT_LABELS,
    evaluation_window: dict[str, Any] | None = None,
) -> CalibrationEvidence:
    """Compare raw and calibrated probabilities on a chronological window.

    The evidence records the sample counts, reliability bins and the
    chronological stability of the calibrated ECE.  ``sample_adequate`` is
    False whenever the configured minimum evaluation size or the per-class
    counts are not met, which prevents a weak sample from being presented as
    calibration quality.
    """
    config = config or CalibrationConfig()
    raw_proba, y = validate_label_rows(raw_proba, y, labels)
    calibrated_proba, _ = validate_label_rows(calibrated_proba, y, labels)

    raw_metrics = evaluate_probabilities(
        raw_proba, y, n_bins=config.n_bins, labels=labels
    )
    calibrated_metrics = evaluate_probabilities(
        calibrated_proba, y, n_bins=config.n_bins, labels=labels
    )

    class_counts = raw_metrics["class_counts"]
    sample_adequate = bool(
        len(y) >= config.min_evaluation_samples
        and all(
            int(count) >= config.min_samples_per_class
            for count in class_counts.values()
        )
        and len(class_counts) >= 2
    )

    stability = _stability(
        calibrated_proba,
        y,
        n_windows=config.min_stability_windows,
        n_bins=config.n_bins,
        labels=labels,
    )

    return CalibrationEvidence(
        n_samples=len(y),
        class_counts={str(key): int(value) for key, value in class_counts.items()},
        metrics_raw={
            key: float(value)
            for key, value in raw_metrics.items()
            if isinstance(value, (int, float))
        },
        metrics_calibrated={
            key: float(value)
            for key, value in calibrated_metrics.items()
            if isinstance(value, (int, float))
        },
        improvement=calibration_improvement(raw_metrics, calibrated_metrics),
        reliability_raw=tuple(raw_metrics["reliability_bins"]),
        reliability_calibrated=tuple(calibrated_metrics["reliability_bins"]),
        stability=stability,
        sample_adequate=sample_adequate,
        evaluation_window=dict(evaluation_window or {}),
    )


def reliability_table(bins: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    """Render a compact text reliability table for the CLI."""
    header = f"{'bin':>4}  {'range':>11}  {'n':>5}  {'confidence':>10}  {'accuracy':>9}  {'gap':>7}"
    lines = [header, "-" * len(header)]
    for bin_ in bins:
        if int(bin_["count"]) == 0:
            lines.append(
                f"{bin_['bin']:>4}  "
                f"{bin_['lower']:.2f}-{bin_['upper']:.2f}  "
                f"{0:>5}  {'-':>10}  {'-':>9}  {'-':>7}"
            )
            continue
        lines.append(
            f"{bin_['bin']:>4}  "
            f"{bin_['lower']:.2f}-{bin_['upper']:.2f}  "
            f"{int(bin_['count']):>5}  "
            f"{float(bin_['mean_confidence']):>10.4f}  "
            f"{float(bin_['accuracy']):>9.4f}  "
            f"{float(bin_['gap']):>7.4f}"
        )
    return "\n".join(lines)


__all__ = [
    "brier_score",
    "calibration_improvement",
    "evaluate_calibration",
    "evaluate_probabilities",
    "expected_calibration_error",
    "log_loss",
    "maximum_calibration_error",
    "reliability_bins",
    "reliability_table",
]
