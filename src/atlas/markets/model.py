"""Walk-forward logistic model over the 13 indicator votes.

The hand-weighted average in :mod:`atlas.markets.recommendations` lost money to
chance out of sample: trend and mean-reversion votes were combined with fixed
weights that do not hold across asset classes and regimes. This module learns
the weights from history instead.

Every feature is already ATR-normalized and bounded in ``[-1, 1]``, so a single
pooled model can be fitted across instruments without one symbol's price scale
leaking into another's. Features are strictly backward-looking (the caller
builds them from causal indicators), and the caller only ever trains on rows
whose forward horizon has already resolved before the prediction timestamp.

The fit is a ridge-penalised logistic regression solved with IRLS. It is small
and deterministic: no randomness, no GPU, no external model server.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Order is part of the contract: callers build feature vectors in this order.
FEATURES: tuple[str, ...] = (
    "ema_trend",
    "macd",
    "adx",
    "rsi",
    "donchian",
    "vwap",
    "ichimoku",
    "obv",
    "momentum",
    "stochastic",
    "bollinger",
    "williams_r",
    "regime",
)

DEFAULT_L2 = 2.0
IRLS_ITERATIONS = 25


@dataclass(frozen=True)
class LogisticModel:
    """Fitted weights plus the standardization they were learned on."""

    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    samples: int
    positives: int

    @property
    def coefficients(self) -> dict[str, float]:
        """Feature weights in standardized space (bias excluded)."""
        return {name: round(float(w), 6) for name, w in zip(FEATURES, self.weights[1:], strict=False)}

    def probability(self, features: Sequence[float]) -> float:
        """P(up over the horizon) for one feature vector."""
        vector = (np.asarray(features, dtype=float) - self.mean) / self.scale
        z = float(np.dot(self.weights[1:], vector) + self.weights[0])
        z = max(-35.0, min(35.0, z))
        return 1.0 / (1.0 + math.exp(-z))


def fit_logistic(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    l2: float = DEFAULT_L2,
    weights: Sequence[float] | None = None,
) -> LogisticModel | None:
    """Ridge logistic regression via IRLS.

    ``weights`` lets the caller down-weight older rows so the fit follows the
    current regime instead of averaging over every past market state.

    Returns ``None`` when there is nothing learnable (no rows, or a single class
    in the label), so callers fall back to the explicit neutral stance instead of
    inventing zero-weight confidence.
    """
    x = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or x.shape[0] < 30 or x.shape[1] != len(FEATURES):
        return None
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return None
    if weights is None:
        sample_weight = np.ones(x.shape[0])
    else:
        sample_weight = np.asarray(weights, dtype=float)
        if sample_weight.shape[0] != x.shape[0] or float(sample_weight.sum()) <= 0:
            sample_weight = np.ones(x.shape[0])
        else:
            sample_weight = sample_weight / sample_weight.mean()

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    design = np.hstack([np.ones((x.shape[0], 1)), (x - mean) / scale])

    weights_vector = np.zeros(design.shape[1])
    ridge = np.eye(design.shape[1]) * l2
    ridge[0, 0] = 0.0  # never shrink the intercept

    for _ in range(IRLS_ITERATIONS):
        z = np.clip(design @ weights_vector, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        variance = np.maximum(p * (1.0 - p), 1e-6) * sample_weight
        hessian = design.T @ (design * variance[:, None]) + ridge
        gradient = design.T @ ((p - y) * sample_weight) + ridge @ weights_vector
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        weights_vector = weights_vector - step
        if float(np.max(np.abs(step))) < 1e-8:
            break

    return LogisticModel(
        weights=weights_vector,
        mean=mean,
        scale=scale,
        samples=int(x.shape[0]),
        positives=positives,
    )
