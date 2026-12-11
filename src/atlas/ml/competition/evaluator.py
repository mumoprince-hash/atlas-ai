"""Evaluation metrics for competition competitors.

Computes classification, regression and cost-aware metrics from predictions
and realised outcomes on a single chronological evaluation slice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class CompetitorMetrics:
    """Metrics for one competitor on one slice."""

    competitor_id: str
    family: str
    n_samples: int
    classification: dict[str, float] = field(default_factory=dict)
    regression: dict[str, float] = field(default_factory=dict)
    cost_aware: dict[str, float] = field(default_factory=dict)
    calibration: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "competitor_id": self.competitor_id,
            "family": self.family,
            "n_samples": self.n_samples,
            "classification": dict(self.classification),
            "regression": dict(self.regression),
            "cost_aware": dict(self.cost_aware),
            "calibration": dict(self.calibration),
        }


def _directional_accuracy(directions: np.ndarray, realised: np.ndarray) -> float:
    if realised.size == 0:
        return 0.0
    return float(np.mean(np.sign(realised) == directions))


def _precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    classes = np.unique(y_true)
    precisions, recalls, f1s = [], [], []
    for c in classes:
        c = int(c)
        tp = int(np.count_nonzero((y_pred == c) & (y_true == c)))
        fp = int(np.count_nonzero((y_pred == c) & (y_true != c)))
        fn = int(np.count_nonzero((y_pred != c) & (y_true == c)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)
    return (
        float(np.mean(precisions)) if precisions else 0.0,
        float(np.mean(recalls)) if recalls else 0.0,
        float(np.mean(f1s)) if f1s else 0.0,
    )


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    classes = np.unique(y_true)
    recalls = []
    for c in classes:
        c = int(c)
        mask = y_true == c
        if mask.any():
            recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls)) if recalls else 0.0


def _brier_score(proba: np.ndarray, y: np.ndarray, labels=(-1, 0, 1)) -> float:
    y = np.asarray(y, dtype=int)
    proba = np.asarray(proba, dtype=float)
    n = len(y)
    if n == 0 or proba.size == 0:
        return 0.0
    lookup = {int(l): i for i, l in enumerate(labels)}
    positions = np.array([lookup.get(int(v), -1) for v in y], dtype=int)
    valid = positions >= 0
    if not np.any(valid):
        return 0.0
    one_hot = np.zeros_like(proba[valid])
    one_hot[np.arange(valid.sum()), positions[valid]] = 1.0
    return float(np.mean(np.sum((proba[valid] - one_hot) ** 2, axis=1)))


def _log_loss(proba: np.ndarray, y: np.ndarray, labels=(-1, 0, 1)) -> float:
    y = np.asarray(y, dtype=int)
    proba = np.asarray(proba, dtype=float)
    n = len(y)
    if n == 0 or proba.size == 0:
        return 0.0
    lookup = {int(l): i for i, l in enumerate(labels)}
    positions = np.array([lookup.get(int(v), -1) for v in y], dtype=int)
    valid = positions >= 0
    if not np.any(valid):
        return 0.0
    clipped = np.clip(proba[valid], 1e-15, 1.0 - 1e-15)
    clipped = clipped / np.clip(clipped.sum(axis=1, keepdims=True), 1e-15, None)
    true_p = clipped[np.arange(valid.sum()), positions[valid]]
    return float(-np.mean(np.log(np.clip(true_p, 1e-15, 1.0))))


def _ece(proba: np.ndarray, y: np.ndarray, labels=(-1, 0, 1), n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=int)
    proba = np.asarray(proba, dtype=float)
    n = len(y)
    if n == 0 or proba.size == 0:
        return 0.0
    confidence = np.max(proba, axis=1)
    predicted = np.argmax(proba, axis=1)
    lookup = {int(l): i for i, l in enumerate(labels)}
    positions = np.array([lookup.get(int(v), -1) for v in y], dtype=int)
    valid = positions >= 0
    if not np.any(valid):
        return 0.0
    conf = confidence[valid]
    correct = (predicted[valid] == positions[valid]).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = 0
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (conf >= edges[b]) & (conf < edges[b + 1])
        else:
            mask = (conf >= edges[b]) & (conf <= edges[b + 1])
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        gap = abs(float(np.mean(conf[mask])) - float(np.mean(correct[mask])))
        ece += cnt * gap
        total += cnt
    return ece / total if total > 0 else 0.0


def _cost_aware_metrics(
    realised: np.ndarray,
    directions: np.ndarray,
    transaction_cost_pct: float = 0.0005,
) -> dict:
    realised = np.asarray(realised, dtype=float)
    directions = np.asarray(directions, dtype=int)
    n = len(realised)
    if n == 0:
        return {
            "net_return": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "win_rate": 0.0,
            "exposure": 0.0,
            "trade_count": 0,
            "transaction_cost_pct": transaction_cost_pct,
        }
    active = directions != 0
    n_actions = int(np.count_nonzero(active))
    if n_actions == 0:
        return {
            "net_return": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "win_rate": 0.0,
            "exposure": 0.0,
            "trade_count": 0,
            "transaction_cost_pct": transaction_cost_pct,
        }
    active_realised = realised[active]
    active_dirs = directions[active]
    gross = active_dirs * active_realised
    net = gross - transaction_cost_pct
    net_return = float(np.sum(net))
    expectancy = float(np.mean(net))
    win_rate = float(np.mean(net > 0)) if n_actions > 0 else 0.0
    exposure = float(n_actions / n)
    # Sharpe
    mean_net = float(np.mean(net))
    std_net = float(np.std(net))
    sharpe = float(mean_net / std_net) if std_net > 0 else 0.0
    # Sortino
    downside = net[net < 0]
    downside_std = float(np.std(downside)) if downside.size > 0 else 0.0
    sortino = float(mean_net / downside_std) if downside_std > 0 else 0.0
    # Max drawdown on cumulative
    cum = np.cumsum(net)
    running_max = np.maximum.accumulate(cum)
    dd = np.maximum(running_max - cum, 0.0)
    max_dd = float(np.max(dd)) if dd.size else 0.0
    # Profit factor
    gains = float(np.sum(net[net > 0]))
    losses = float(np.sum(-net[net < 0]))
    profit_factor = float(gains / losses) if losses > 0 else (float("inf") if gains > 0 else 0.0)
    return {
        "net_return": net_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "win_rate": win_rate,
        "exposure": exposure,
        "trade_count": n_actions,
        "transaction_cost_pct": transaction_cost_pct,
    }


def evaluate_competitor(
    *,
    competitor_id: str,
    family: str,
    directions: np.ndarray,
    realised: np.ndarray,
    probabilities: np.ndarray | None = None,
    transaction_cost_pct: float = 0.0005,
    labels=(-1, 0, 1),
) -> CompetitorMetrics:
    """Compute the full metric set for one competitor on one slice."""
    directions = np.asarray(directions, dtype=int)
    realised = np.asarray(realised, dtype=float)
    n = len(directions)

    classification: dict[str, float] = {}
    regression: dict[str, float] = {}
    calibration: dict[str, float] = {}

    classification["accuracy"] = float(np.mean(directions == realised)) if n else 0.0
    classification["balanced_accuracy"] = _balanced_accuracy(directions, realised)
    classification["directional_accuracy"] = _directional_accuracy(directions, realised)
    p, r, f = _precision_recall_f1(realised.astype(int), directions)
    classification["precision"] = p
    classification["recall"] = r
    classification["f1"] = f

    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=float)
        valid_mask = np.all(np.isfinite(probabilities), axis=1)
        if np.any(valid_mask):
            classification["log_loss"] = _log_loss(
                probabilities[valid_mask], realised[valid_mask], labels
            )
            classification["brier_score"] = _brier_score(
                probabilities[valid_mask], realised[valid_mask], labels
            )
            classification["expected_calibration_error"] = _ece(
                probabilities[valid_mask], realised[valid_mask], labels
            )

    regression["mae"] = float(np.mean(np.abs(realised - directions))) if n else 0.0
    regression["rmse"] = float(np.sqrt(np.mean((realised - directions) ** 2))) if n else 0.0
    regression["r_squared"] = 0.0
    if n and np.var(realised) > 0:
        ss_res = float(np.sum((realised - directions) ** 2))
        ss_tot = float(np.sum((realised - np.mean(realised)) ** 2))
        regression["r_squared"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    regression["directional_accuracy"] = _directional_accuracy(directions, realised)

    cost_aware = _cost_aware_metrics(realised, directions, transaction_cost_pct)

    return CompetitorMetrics(
        competitor_id=competitor_id,
        family=family,
        n_samples=n,
        classification=classification,
        regression=regression,
        cost_aware=cost_aware,
        calibration=calibration,
    )
