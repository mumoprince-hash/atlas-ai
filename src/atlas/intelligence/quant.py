"""Quantitative intelligence engine.

A small, deterministic L2-regularised logistic model trained *only on bars
available at decision time*. Features describe recent momentum, mean
reversion, volatility and trend. Labels are the sign of the forward return
inside the observed history; the latest bar has no label and is what the model
predicts.

This is intentionally transparent and dependency-free. It is not promoted as
a profitable model: the output is shrunk toward 50/50 when history is thin,
and in-sample fit accuracy is reported as a diagnostic only. The ML milestone
will replace this with validated, walk-forward models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..models import Candle
from .base import Prediction, neutral_prediction
from .indicators import atr, ema_aligned, rsi, zscore

FEATURE_NAMES = (
    "momentum_5",
    "momentum_20",
    "rsi_deviation",
    "mean_reversion_z",
    "volatility",
    "trend_gap",
)


@dataclass(frozen=True)
class QuantConfig:
    horizon_bars: int = 1
    lookback: int = 30
    rsi_period: int = 14
    atr_period: int = 14
    min_bars: int = 60
    min_training_samples: int = 40
    max_training_samples: int = 200
    l2: float = 0.02
    learning_rate: float = 0.5
    iterations: int = 120
    direction_edge: float = 0.03
    shrink_samples: int = 200


class QuantEngine:
    name = "quant"

    def __init__(self, config: QuantConfig | None = None) -> None:
        self.config = config or QuantConfig()

    def analyze(self, candles: list[Candle] | tuple[Candle, ...]) -> Prediction:
        config = self.config
        last = candles[-1] if candles else None
        if last is None or len(candles) < config.min_bars:
            return neutral_prediction(
                symbol=last.symbol if last else "unknown",
                timeframe=last.timeframe if last else "unknown",
                engine=self.name,
                rationale=(
                    f"quant engine needs {config.min_bars} bars, "
                    f"received {len(candles)}"
                ),
                as_of=last.timestamp if last else None,
                horizon_bars=config.horizon_bars,
            )

        closes = [float(candle.close) for candle in candles]
        rows = _feature_rows(list(candles), config)
        current = rows[-1]
        if current is None:
            return neutral_prediction(
                symbol=last.symbol,
                timeframe=last.timeframe,
                engine=self.name,
                rationale="feature warm-up incomplete",
                as_of=last.timestamp,
                horizon_bars=config.horizon_bars,
            )

        samples: list[tuple[list[float], float]] = []
        for index in range(len(rows) - 1, -1, -1):
            row = rows[index]
            if row is None:
                continue
            forward = index + config.horizon_bars
            if forward >= len(candles):
                continue
            label = 1.0 if closes[forward] > closes[index] else 0.0
            samples.append((row, label))
            if len(samples) >= config.max_training_samples:
                break
        samples.reverse()

        if len(samples) < config.min_training_samples:
            return neutral_prediction(
                symbol=last.symbol,
                timeframe=last.timeframe,
                engine=self.name,
                rationale=(
                    f"only {len(samples)} labelled samples; "
                    f"need {config.min_training_samples}"
                ),
                as_of=last.timestamp,
                horizon_bars=config.horizon_bars,
            )

        train_x = [row for row, _ in samples]
        train_y = [label for _, label in samples]
        means, deviations = _standardizer(train_x)
        standardized = [
            _standardize(row, means, deviations) for row in train_x
        ]
        weights, intercept = _fit_logistic(
            standardized,
            train_y,
            l2=config.l2,
            learning_rate=config.learning_rate,
            iterations=config.iterations,
        )

        raw_probability = _sigmoid(
            _dot(weights, _standardize(current, means, deviations)) + intercept
        )
        base_rate = sum(train_y) / len(train_y)
        fit_accuracy = _accuracy(standardized, train_y, weights, intercept)

        shrink = min(1.0, len(train_y) / config.shrink_samples)
        shrink = max(0.20, shrink)
        probability = 0.5 + (raw_probability - 0.5) * shrink
        confidence = min(
            1.0, 2.0 * abs(probability - 0.5) * (0.5 + 0.5 * shrink)
        )

        if probability >= 0.5 + config.direction_edge:
            direction = 1
        elif probability <= 0.5 - config.direction_edge:
            direction = -1
        else:
            direction = 0

        rationale = (
            f"logistic model on {len(train_y)} past samples; "
            f"P(up)={probability:.2f} (raw {raw_probability:.2f}, "
            f"base {base_rate:.2f}, in-sample fit {fit_accuracy:.2f})"
        )
        return Prediction(
            symbol=last.symbol,
            timeframe=last.timeframe,
            engine=self.name,
            direction=direction,
            probability=probability,
            confidence=confidence,
            horizon_bars=config.horizon_bars,
            rationale=rationale,
            as_of=last.timestamp,
            diagnostics={
                "train_samples": float(len(train_y)),
                "base_rate": base_rate,
                "fit_accuracy": fit_accuracy,
                "raw_probability": raw_probability,
                "shrink": shrink,
                "weight_momentum_5": weights[0],
                "weight_momentum_20": weights[1],
                "weight_rsi": weights[2],
                "weight_mean_reversion": weights[3],
                "weight_volatility": weights[4],
                "weight_trend": weights[5],
            },
        )


def _feature_rows(
    candles: list[Candle], config: QuantConfig
) -> list[list[float] | None]:
    closes = [float(candle.close) for candle in candles]
    count = len(closes)
    rsi_series = rsi(closes, config.rsi_period)
    atr_series = atr(candles, config.atr_period)
    z_series = zscore(closes, 20)
    fast = ema_aligned(closes, 10)
    slow = ema_aligned(closes, 30)

    rows: list[list[float] | None] = [None] * count
    for index in range(config.lookback, count):
        previous_5 = closes[index - 5]
        previous_20 = closes[index - 20]
        atr_value = atr_series[index]
        fast_value = fast[index]
        slow_value = slow[index]
        rsi_value = rsi_series[index]
        z_value = z_series[index]
        if (
            previous_5 == 0.0
            or previous_20 == 0.0
            or atr_value is None
            or atr_value <= 0.0
            or fast_value is None
            or slow_value is None
            or rsi_value is None
            or z_value is None
        ):
            continue
        rows[index] = [
            closes[index] / previous_5 - 1.0,
            closes[index] / previous_20 - 1.0,
            (rsi_value - 50.0) / 50.0,
            z_value,
            atr_value / closes[index],
            (fast_value - slow_value) / atr_value,
        ]
    return rows


def _standardizer(
    rows: list[list[float]],
) -> tuple[list[float], list[float]]:
    width = len(rows[0])
    means = [sum(row[column] for row in rows) / len(rows) for column in range(width)]
    deviations: list[float] = []
    for column in range(width):
        variance = sum(
            (row[column] - means[column]) ** 2 for row in rows
        ) / len(rows)
        deviations.append(math.sqrt(variance) or 1.0)
    return means, deviations


def _standardize(
    row: list[float], means: list[float], deviations: list[float]
) -> list[float]:
    return [
        (value - mean) / deviation
        for value, mean, deviation in zip(row, means, deviations, strict=True)
    ]


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _fit_logistic(
    rows: list[list[float]],
    labels: list[float],
    *,
    l2: float,
    learning_rate: float,
    iterations: int,
) -> tuple[list[float], float]:
    width = len(rows[0])
    weights = [0.0] * width
    base = sum(labels) / len(labels)
    base = min(max(base, 1e-4), 1.0 - 1e-4)
    intercept = math.log(base / (1.0 - base))
    count = len(rows)

    for _ in range(iterations):
        weight_gradients = [0.0] * width
        intercept_gradient = 0.0
        for row, label in zip(rows, labels, strict=True):
            error = _sigmoid(_dot(weights, row) + intercept) - label
            for index in range(width):
                weight_gradients[index] += error * row[index]
            intercept_gradient += error
        for index in range(width):
            weights[index] -= learning_rate * (
                weight_gradients[index] / count + l2 * weights[index]
            )
        intercept -= learning_rate * intercept_gradient / count
    return weights, intercept


def _accuracy(
    rows: list[list[float]],
    labels: list[float],
    weights: list[float],
    intercept: float,
) -> float:
    correct = 0
    for row, label in zip(rows, labels, strict=True):
        predicted = 1.0 if _sigmoid(_dot(weights, row) + intercept) >= 0.5 else 0.0
        correct += int(predicted == label)
    return correct / len(rows)
