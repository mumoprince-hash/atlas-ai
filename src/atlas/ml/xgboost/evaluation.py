"""XGBoost model evaluation for ATLAS ML.

Provides classification and regression metrics, baseline comparison,
and leakage protection verification for XGBoost models within the ATLAS
framework. Uses deterministic synthetic datasets and reports metrics
separately from existing tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.splitting import validate_split_integrity


# Classification metrics
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: tuple[int, ...] = (-1, 0, 1),
) -> dict[str, float]:
    """Compute classification metrics for direction prediction.

    Parameters
    ----------
    y_true : np.ndarray
        True direction labels.
    y_pred : np.ndarray
        Predicted direction labels.
    labels : Tuple[int, ...]
        Label values to include in metrics.

    Returns
    -------
    Dict[str, float]
        Classification metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    # Map labels to sequential indices for sklearn
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_true_idx = np.array([label_to_idx.get(int(l), 1) for l in y_true])  # neutral as default
    y_pred_idx = np.array([label_to_idx.get(int(l), 1) for l in y_pred])

    # Handle edge case: only one class present
    unique_true = np.unique(y_true_idx)
    unique_pred = np.unique(y_pred_idx)

    metrics: dict[str, float] = {}

    if len(unique_true) > 1 and len(unique_pred) > 1:
        metrics["accuracy"] = float(accuracy_score(y_true_idx, y_pred_idx))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true_idx, y_pred_idx, adjusted=False))
        metrics["precision"] = float(precision_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0))
        metrics["recall"] = float(recall_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0))
        metrics["f1"] = float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0))
    else:
        # Single class - accuracy is 1 if predictions match that class, 0 otherwise
        if len(unique_true) == 1:
            accuracy = float(np.all(y_pred_idx == y_true_idx))
            metrics["accuracy"] = accuracy
            metrics["balanced_accuracy"] = accuracy
        else:
            metrics["accuracy"] = 0.0
            metrics["balanced_accuracy"] = 0.0

    # Confusion matrix (display, not returned as array to avoid shape issues)
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(len(labels))), normalize="true")
    metrics["confusion_matrix_normalized"] = float(np.trace(cm) / np.sum(cm)) if np.sum(cm) > 0 else 0.0

    return metrics


# Regression metrics
def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics for return prediction.

    Parameters
    ----------
    y_true : np.ndarray
        True return targets.
    y_pred : np.ndarray
        Predicted return values.

    Returns
    -------
    Dict[str, float]
        Regression metrics.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    # Directional accuracy: sign match
    true_sign = np.sign(y_true)
    pred_sign = np.sign(y_pred)
    # Handle zero cases
    valid_mask = (true_sign != 0) | (pred_sign != 0)
    if np.any(valid_mask):
        directional_accuracy = float(np.sum(true_sign[valid_mask] == pred_sign[valid_mask]) / np.sum(valid_mask))
    else:
        directional_accuracy = 0.0

    # Mean prediction error
    mean_error = float(np.mean(y_pred - y_true))

    # Residual statistics
    residuals = y_pred - y_true
    mean_residual = float(np.mean(residuals))
    std_residual = float(np.std(residuals))

    return {
        "mae": mae,
        "rmse": rmse,
        "directional_accuracy": directional_accuracy,
        "mean_prediction_error": mean_error,
        "residual_mean": mean_residual,
        "residual_std": std_residual,
    }


# Metrics where a smaller value is better. Everything else is higher-is-better.
_LOWER_IS_BETTER = (
    "mae",
    "rmse",
    "mse",
    "residual_std",
    "max_drawdown",
)


def _metric_direction(metric_name: str) -> str:
    """Return 'lower' or 'higher' describing the preferred metric direction."""
    return "lower" if metric_name in _LOWER_IS_BETTER else "higher"


# Baseline comparison
def compare_with_strategies(
    xgb_metrics: dict[str, float],
    strategy_metrics: dict[str, float],
) -> dict[str, Any]:
    """Compare XGBoost metrics against existing strategy metrics.

    Strategy keys may be given either unprefixed (``"accuracy"``) or
    prefixed with the family name (``"trend_accuracy"``), which is how the
    six-family research comparison reports them.  Each match produces one
    entry keyed by the strategy metric name.

    The reported ``better``/``worse`` labels respect the metric's preferred
    direction (for example lower MAE is better).  A ``tie`` is reported when
    the two values are equal.

    Parameters
    ----------
    xgb_metrics : dict[str, float]
        XGBoost model metrics.
    strategy_metrics : dict[str, float]
        Existing strategy family metrics (e.g. trend, mean_reversion).

    Returns
    -------
    dict[str, Any]
        Comparison results.
    """
    comparison: dict[str, Any] = {}

    for xgb_key, xgb_val in xgb_metrics.items():
        matched_names = [
            strategy_key
            for strategy_key in strategy_metrics
            if strategy_key == xgb_key or strategy_key.endswith(f"_{xgb_key}")
        ]

        if not matched_names:
            comparison[xgb_key] = {
                "xgboost": xgb_val,
                "strategy": None,
                "better": None,
                "worse": None,
                "difference": None,
                "higher_is_better": _metric_direction(xgb_key) == "higher",
            }
            continue

        direction = _metric_direction(xgb_key)
        for strategy_key in matched_names:
            strategy_val = strategy_metrics[strategy_key]
            difference = xgb_val - strategy_val
            if abs(difference) < 1e-12:
                better, worse = "tie", "tie"
            elif (direction == "higher") == (difference > 0):
                better, worse = "xgboost", "strategy"
            else:
                better, worse = "strategy", "xgboost"

            comparison[strategy_key] = {
                "xgboost": xgb_val,
                "strategy": strategy_val,
                "better": better,
                "worse": worse,
                "difference": difference,
                "higher_is_better": direction == "higher",
            }

    return comparison


# Leakage protection verification
def verify_no_leakage(
    candles: list,
    split,
    label_horizon: int,
) -> tuple[bool, str | None]:
    """Verify that a split respects label horizon boundaries.

    Parameters
    ----------
    candles : list
        Candle series.
    split : ChronologicalSplit
        The split to verify.
    label_horizon : int
        The label horizon in bars.

    Returns
    -------
    Tuple[bool, Optional[str]]
        (is_valid, reason) where reason is None if valid.
    """
    is_valid, reason = validate_split_integrity(candles, split, label_horizon=label_horizon)
    return is_valid, reason


# Holdout isolation verification
def verify_holdout_isolation(
    split,
) -> dict[str, bool]:
    """Verify that the final holdout period is isolated from training/val.

    Parameters
    ----------
    split : ChronologicalSplit
        The split to verify.

    Returns
    -------
    Dict[str, bool]
        Isolation guarantees.
    """
    return {
        "train_end_lt_val_end": split.train_end < split.val_end,
        "val_end_lt_test_end": split.val_end < split.test_end,
        "train_end_lt_test_end": split.train_end < split.test_end,
    }