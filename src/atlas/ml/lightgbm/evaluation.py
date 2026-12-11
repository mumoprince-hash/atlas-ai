"""LightGBM model evaluation metrics for ATLAS ML.

Metrics are computed with NumPy so the evaluation module has no dependency on
scikit-learn. Classification and regression metrics are reported separately:
a classification accuracy is never presented as evidence of profitability or
as a substitute for a regression metric.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Default ATLAS direction labels.
DEFAULT_LABELS: tuple[int, ...] = (-1, 0, 1)

#: Metric keys where a smaller value is better.
LOWER_IS_BETTER: tuple[str, ...] = (
    "mae",
    "rmse",
    "mse",
    "log_loss",
    "brier_score",
    "residual_std",
    "max_drawdown",
)


def _as_label_indices(
    values: np.ndarray,
    labels: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Map label values to indices, returning ``(indices, unknown_mask)``."""
    lookup = {int(label): index for index, label in enumerate(labels)}
    indices = np.empty(len(values), dtype=int)
    unknown = np.zeros(len(values), dtype=bool)
    for i, value in enumerate(values):
        index = lookup.get(int(value))
        if index is None:
            unknown[i] = True
            indices[i] = 0
        else:
            indices[i] = index
    return indices, unknown


def _confusion_matrix(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    n_labels: int,
) -> np.ndarray:
    matrix = np.zeros((n_labels, n_labels), dtype=int)
    for true_index, pred_index in zip(y_true_idx, y_pred_idx, strict=True):
        matrix[true_index, pred_index] += 1
    return matrix


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    labels: tuple[int, ...] = DEFAULT_LABELS,
) -> dict[str, Any]:
    """Compute classification metrics for direction prediction.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
        True and predicted ATLAS direction labels.
    y_proba : np.ndarray, optional
        Probability rows aligned to ``labels`` (shape ``(n, len(labels))``).
        When provided, log loss and the multiclass Brier score are computed.
        These are raw, uncalibrated probabilities.
    labels : tuple[int, ...]
        Label order used for probability columns.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be aligned")
    if len(y_true) == 0:
        return {
            "n_samples": 0.0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "confusion_matrix": [],
        }

    n_labels = len(labels)
    y_true_idx, unknown_true = _as_label_indices(y_true, labels)
    y_pred_idx, unknown_pred = _as_label_indices(y_pred, labels)
    unknown = unknown_true | unknown_pred
    if np.any(unknown):
        raise ValueError(
            f"Labels outside {labels} were supplied to the metrics: "
            f"{sorted({int(v) for v in y_true[unknown_true]} | {int(v) for v in y_pred[unknown_pred]})}"
        )

    matrix = _confusion_matrix(y_true_idx, y_pred_idx, n_labels)
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0

    # Balanced accuracy: mean per-class recall over classes present in truth.
    per_class_recall: list[float] = []
    true_counts = matrix.sum(axis=1)
    for index in range(n_labels):
        if true_counts[index] > 0:
            per_class_recall.append(float(matrix[index, index] / true_counts[index]))
    balanced_accuracy = (
        float(np.mean(per_class_recall)) if per_class_recall else 0.0
    )

    # Weighted precision/recall/F1 (weights = support in truth).
    predicted_counts = matrix.sum(axis=0)
    precisions = np.zeros(n_labels, dtype=float)
    recalls = np.zeros(n_labels, dtype=float)
    for index in range(n_labels):
        if predicted_counts[index] > 0:
            precisions[index] = matrix[index, index] / predicted_counts[index]
        if true_counts[index] > 0:
            recalls[index] = matrix[index, index] / true_counts[index]
    supports = true_counts.astype(float)
    support_total = supports.sum()
    if support_total > 0:
        precision = float(np.sum(precisions * supports) / support_total)
        recall = float(np.sum(recalls * supports) / support_total)
    else:
        precision = recall = 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    metrics: dict[str, Any] = {
        "n_samples": float(total),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": matrix.tolist(),
    }

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=float)
        if proba.ndim != 2 or proba.shape != (len(y_true), n_labels):
            raise ValueError(
                f"y_proba must have shape {(len(y_true), n_labels)}, got {proba.shape}"
            )
        if not np.all(np.isfinite(proba)):
            raise ValueError("y_proba contains NaN or Inf values")

        # Log loss (raw, uncalibrated probabilities).
        clipped = np.clip(proba, 1e-15, 1.0 - 1e-15)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        true_proba = clipped[np.arange(len(y_true)), y_true_idx]
        log_loss = float(-np.mean(np.log(true_proba)))

        # Multiclass Brier score: mean over rows of the summed squared error
        # against the one-hot encoding. Mathematically defined for any number
        # of classes, including the binary case.
        one_hot = np.zeros_like(clipped)
        one_hot[np.arange(len(y_true)), y_true_idx] = 1.0
        brier_score = float(np.mean(np.sum((clipped - one_hot) ** 2, axis=1)))

        metrics["log_loss"] = log_loss
        metrics["brier_score"] = brier_score
        metrics["probability_calibrated"] = 0.0

    return metrics


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics for forward-return prediction."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be aligned")
    if len(y_true) == 0:
        return {
            "n_samples": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "r_squared": 0.0,
            "directional_accuracy": 0.0,
        }

    residuals = y_pred - y_true
    mae = float(np.mean(np.abs(residuals)))
    mse = float(np.mean(residuals**2))
    rmse = float(np.sqrt(mse))

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    non_zero_truth = y_true != 0
    if np.any(non_zero_truth):
        directional_accuracy = float(
            np.mean(
                np.sign(y_pred[non_zero_truth])
                == np.sign(y_true[non_zero_truth])
            )
        )
    else:
        directional_accuracy = 0.0

    return {
        "n_samples": float(len(y_true)),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r_squared": r_squared,
        "directional_accuracy": directional_accuracy,
        "mean_prediction_error": float(np.mean(residuals)),
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
    }


def metric_direction(metric_name: str) -> str:
    """Return ``'lower'`` or ``'higher'`` describing the preferred direction."""
    return "lower" if metric_name in LOWER_IS_BETTER else "higher"


def compare_metric_sets(
    candidate_name: str,
    candidate: dict[str, float],
    baseline_name: str,
    baseline: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Compare two metric dicts, respecting each metric's preferred direction.

    Only metrics present in both dicts are compared. This never asserts that
    one model is superior; it reports the measured difference.
    """
    comparison: dict[str, dict[str, Any]] = {}
    for metric, candidate_value in candidate.items():
        if metric not in baseline:
            continue
        baseline_value = baseline[metric]
        direction = metric_direction(metric)
        difference = candidate_value - baseline_value
        if abs(difference) < 1e-12:
            better = "tie"
        elif (direction == "higher") == (difference > 0):
            better = candidate_name
        else:
            better = baseline_name
        comparison[metric] = {
            candidate_name: candidate_value,
            baseline_name: baseline_value,
            "difference": difference,
            "better": better,
            "higher_is_better": direction == "higher",
        }
    return comparison
