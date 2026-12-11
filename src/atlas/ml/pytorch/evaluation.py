"""Evaluation metrics for PyTorch experiments.

NumPy-only metrics so they can be computed without torch.  Supports
classification (accuracy, balanced accuracy, precision, recall, F1, log loss,
Brier score) and regression (MAE, RMSE, directional accuracy).
"""

from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 1e-15

#: ATLAS direction labels in canonical order.
DIRECTION_LABELS: tuple[int, ...] = (-1, 0, 1)


def _label_positions(y: np.ndarray, labels: tuple[int, ...] = DIRECTION_LABELS) -> np.ndarray:
    lookup = {int(label): index for index, label in enumerate(labels)}
    positions = np.empty(len(y), dtype=int)
    for index, value in enumerate(y):
        position = lookup.get(int(value))
        if position is None:
            raise ValueError(f"Label {value} is not in {labels}")
        positions[index] = position
    return positions


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correct predictions."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall over observed classes."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    values, _ = np.unique(y_true, return_counts=True)
    recalls = []
    for value in values:
        mask = y_true == int(value)
        if not np.any(mask):
            continue
        recalls.append(float(np.mean(y_pred[mask] == int(value))))
    return float(np.mean(recalls)) if recalls else 0.0


def precision_recall_f1(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    """Macro-averaged precision, recall and F1 over observed classes."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    values, _ = np.unique(y_true, return_counts=True)
    precisions, recalls, f1s = [], [], []
    for value in values:
        value = int(value)
        tp = int(np.count_nonzero((y_pred == value) & (y_true == value)))
        fp = int(np.count_nonzero((y_pred == value) & (y_true != value)))
        fn = int(np.count_nonzero((y_pred != value) & (y_true == value)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return (
        float(np.mean(precisions)) if precisions else 0.0,
        float(np.mean(recalls)) if recalls else 0.0,
        float(np.mean(f1s)) if f1s else 0.0,
    )


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction where predicted direction matches realized sign."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return 0.0
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def brier_score(
    proba: np.ndarray,
    y: np.ndarray,
    labels: tuple[int, ...] = DIRECTION_LABELS,
) -> float:
    """Multiclass Brier score (mean squared error against one-hot truth)."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y)
    if len(y) == 0:
        raise ValueError("Brier score is undefined for an empty sample")
    positions = _label_positions(y, labels)
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(len(y)), positions] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def log_loss(
    proba: np.ndarray,
    y: np.ndarray,
    labels: tuple[int, ...] = DIRECTION_LABELS,
) -> float:
    """Multiclass log loss (cross-entropy)."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y)
    if len(y) == 0:
        raise ValueError("Log loss is undefined for an empty sample")
    positions = _label_positions(y, labels)
    clipped = np.clip(proba, _EPS, 1.0)
    clipped = clipped / np.clip(clipped.sum(axis=1, keepdims=True), _EPS, None)
    true_probability = clipped[np.arange(len(y)), positions]
    return float(-np.mean(np.log(true_probability)))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the full classification metric set."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = accuracy(y_true, y_pred)
    bal_acc = balanced_accuracy(y_true, y_pred)
    precision, recall, f1 = precision_recall_f1(y_true, y_pred)
    metrics: dict[str, Any] = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "directional_accuracy": directional_accuracy(y_true, y_pred),
        "probability_calibrated": 0.0,
    }
    if y_proba is not None:
        y_proba = np.asarray(y_proba, dtype=float)
        metrics["log_loss"] = log_loss(y_proba, y_true)
        metrics["brier_score"] = brier_score(y_proba, y_true)
    return metrics


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute the full regression metric set."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "directional_accuracy": 0.0,
        }
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
    }
