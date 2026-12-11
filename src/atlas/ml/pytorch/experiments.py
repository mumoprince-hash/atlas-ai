"""PyTorch experiment harness for ATLAS ML.

Trains each neural architecture on the same deterministic synthetic data,
features and chronological windows so results are comparable across MLP, LSTM,
GRU, Temporal CNN and Transformer encoder.  Results are reported separately for
classification and regression; no claim of superiority is made.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from atlas.ml.pytorch.config import PyTorchConfig
from atlas.ml.pytorch.datasets import chronological_sequence_split
from atlas.ml.pytorch.evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from atlas.ml.pytorch.models.gru import (
    PyTorchGRUClassifier,
    PyTorchGRURegressor,
)
from atlas.ml.pytorch.models.lstm import (
    PyTorchLSTMClassifier,
    PyTorchLSTMRegressor,
)
from atlas.ml.pytorch.models.mlp import (
    PyTorchDirectionClassifier,
    PyTorchReturnRegressor,
)
from atlas.ml.pytorch.models.temporal_cnn import (
    PyTorchTemporalCNNClassifier,
    PyTorchTemporalCNNRegressor,
)
from atlas.ml.pytorch.models.transformer import (
    PyTorchTransformerClassifier,
    PyTorchTransformerRegressor,
)
from atlas.ml.research import build_research_dataset, make_synthetic_candles


@dataclass(frozen=True)
class ExperimentResult:
    """Outcome of one PyTorch experiment run."""

    architecture: str
    objective: str
    n_parameters: int
    training_time_seconds: float
    classification_metrics: dict[str, Any] | None
    regression_metrics: dict[str, Any] | None
    holdout_used: bool


def _parameter_count(network: Any) -> int:
    """Count trainable parameters in a torch network."""
    total = 0
    for param in network.parameters():
        total += int(param.numel())
    return total


def _train_and_evaluate(
    *,
    classifier_cls: Any,
    regressor_cls: Any,
    architecture: str,
    X: np.ndarray,
    y_direction: np.ndarray,
    y_return: np.ndarray,
    train_end: int,
    val_end: int,
    config: PyTorchConfig,
) -> ExperimentResult:
    """Train classifier + regressor on one architecture and evaluate on holdout."""
    start = time.perf_counter()

    classifier = classifier_cls()
    classifier.fit(
        X[:train_end],
        y_direction[:train_end],
        config,
        X_val=X[train_end:val_end],
        y_val=y_direction[train_end:val_end],
    )

    regressor = regressor_cls()
    regressor.fit(
        X[:train_end],
        y_return[:train_end],
        config,
        X_val=X[train_end:val_end],
        y_val=y_return[train_end:val_end],
    )

    training_time = time.perf_counter() - start

    # Evaluate on the untouched holdout only.
    holdout_X = X[val_end:]
    holdout_dir = y_direction[val_end:]
    holdout_ret = y_return[val_end:]

    dir_predictions = []
    y_proba = []
    for i in range(holdout_X.shape[0]):
        pred = classifier.predict(holdout_X[i : i + 1])
        dir_predictions.append(0 if pred is None else int(pred.direction))
        proba = classifier.predict_proba(holdout_X[i : i + 1])
        y_proba.append(
            np.zeros(3, dtype=float)
            if proba is None
            else np.asarray(proba, dtype=float).reshape(-1)
        )
    classification_metrics = compute_classification_metrics(
        holdout_dir, np.array(dir_predictions), y_proba=np.array(y_proba)
    )

    ret_predictions = []
    for i in range(holdout_X.shape[0]):
        value = regressor.predict_return(holdout_X[i : i + 1])
        ret_predictions.append(value if value is not None else 0.0)
    regression_metrics = compute_regression_metrics(
        holdout_ret, np.array(ret_predictions)
    )

    n_parameters = _parameter_count(classifier._network)

    return ExperimentResult(
        architecture=architecture,
        objective="direction_and_regression",
        n_parameters=n_parameters,
        training_time_seconds=training_time,
        classification_metrics=classification_metrics,
        regression_metrics=regression_metrics,
        holdout_used=False,
    )


def run_mlp_experiment(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    n_epochs: int = 30,
    hidden_dim: int = 32,
    n_hidden_layers: int = 2,
    dropout: float = 0.1,
) -> ExperimentResult:
    """Train and evaluate an MLP on direction and return targets."""
    candles = make_synthetic_candles(n_bars, seed=seed)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    y_direction = dataset.y_direction
    y_return = dataset.y_return

    train_end, val_end = chronological_sequence_split(
        X.shape[0], train_ratio=0.70, val_ratio=0.15
    )

    config = PyTorchConfig(
        n_epochs=n_epochs,
        hidden_dim=hidden_dim,
        n_hidden_layers=n_hidden_layers,
        dropout=dropout,
        random_seed=seed,
    )

    return _train_and_evaluate(
        classifier_cls=PyTorchDirectionClassifier,
        regressor_cls=PyTorchReturnRegressor,
        architecture="mlp",
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        train_end=train_end,
        val_end=val_end,
        config=config,
    )


def run_lstm_experiment(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    n_epochs: int = 30,
    hidden_dim: int = 32,
    rnn_hidden_dim: int = 32,
    rnn_num_layers: int = 1,
    dropout: float = 0.1,
    sequence_length: int = 10,
) -> ExperimentResult:
    """Train and evaluate an LSTM on direction and return targets."""
    candles = make_synthetic_candles(n_bars, seed=seed)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    y_direction = dataset.y_direction
    y_return = dataset.y_return

    train_end, val_end = chronological_sequence_split(
        X.shape[0], train_ratio=0.70, val_ratio=0.15
    )

    config = PyTorchConfig(
        n_epochs=n_epochs,
        hidden_dim=hidden_dim,
        rnn_hidden_dim=rnn_hidden_dim,
        rnn_num_layers=rnn_num_layers,
        dropout=dropout,
        sequence_length=sequence_length,
        random_seed=seed,
    )

    return _train_and_evaluate(
        classifier_cls=PyTorchLSTMClassifier,
        regressor_cls=PyTorchLSTMRegressor,
        architecture="lstm",
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        train_end=train_end,
        val_end=val_end,
        config=config,
    )


def run_gru_experiment(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    n_epochs: int = 30,
    hidden_dim: int = 32,
    rnn_hidden_dim: int = 32,
    rnn_num_layers: int = 1,
    dropout: float = 0.1,
    sequence_length: int = 10,
) -> ExperimentResult:
    """Train and evaluate a GRU on direction and return targets."""
    candles = make_synthetic_candles(n_bars, seed=seed)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    y_direction = dataset.y_direction
    y_return = dataset.y_return

    train_end, val_end = chronological_sequence_split(
        X.shape[0], train_ratio=0.70, val_ratio=0.15
    )

    config = PyTorchConfig(
        n_epochs=n_epochs,
        hidden_dim=hidden_dim,
        rnn_hidden_dim=rnn_hidden_dim,
        rnn_num_layers=rnn_num_layers,
        dropout=dropout,
        sequence_length=sequence_length,
        random_seed=seed,
    )

    return _train_and_evaluate(
        classifier_cls=PyTorchGRUClassifier,
        regressor_cls=PyTorchGRURegressor,
        architecture="gru",
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        train_end=train_end,
        val_end=val_end,
        config=config,
    )


def run_temporal_cnn_experiment(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    n_epochs: int = 30,
    hidden_dim: int = 32,
    cnn_channels: int = 16,
    cnn_kernel_size: int = 3,
    dropout: float = 0.1,
    sequence_length: int = 10,
) -> ExperimentResult:
    """Train and evaluate a Temporal CNN on direction and return targets."""
    candles = make_synthetic_candles(n_bars, seed=seed)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    y_direction = dataset.y_direction
    y_return = dataset.y_return

    train_end, val_end = chronological_sequence_split(
        X.shape[0], train_ratio=0.70, val_ratio=0.15
    )

    config = PyTorchConfig(
        n_epochs=n_epochs,
        hidden_dim=hidden_dim,
        cnn_channels=cnn_channels,
        cnn_kernel_size=cnn_kernel_size,
        dropout=dropout,
        sequence_length=sequence_length,
        random_seed=seed,
    )

    return _train_and_evaluate(
        classifier_cls=PyTorchTemporalCNNClassifier,
        regressor_cls=PyTorchTemporalCNNRegressor,
        architecture="temporal_cnn",
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        train_end=train_end,
        val_end=val_end,
        config=config,
    )


def run_transformer_experiment(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    n_epochs: int = 30,
    hidden_dim: int = 32,
    transformer_heads: int = 4,
    transformer_layers: int = 2,
    dropout: float = 0.1,
    sequence_length: int = 10,
) -> ExperimentResult:
    """Train and evaluate a Transformer encoder on direction and return targets."""
    candles = make_synthetic_candles(n_bars, seed=seed)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    y_direction = dataset.y_direction
    y_return = dataset.y_return

    train_end, val_end = chronological_sequence_split(
        X.shape[0], train_ratio=0.70, val_ratio=0.15
    )

    config = PyTorchConfig(
        n_epochs=n_epochs,
        hidden_dim=hidden_dim,
        transformer_heads=transformer_heads,
        transformer_layers=transformer_layers,
        dropout=dropout,
        sequence_length=sequence_length,
        random_seed=seed,
    )

    return _train_and_evaluate(
        classifier_cls=PyTorchTransformerClassifier,
        regressor_cls=PyTorchTransformerRegressor,
        architecture="transformer",
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        train_end=train_end,
        val_end=val_end,
        config=config,
    )


def run_all_experiments(
    *,
    n_bars: int = 400,
    seed: int = 42,
) -> dict[str, ExperimentResult]:
    """Run every implemented PyTorch architecture experiment.

    All participants share identical data, features, chronological windows and
    transaction costs so results are comparable.
    """
    results: dict[str, ExperimentResult] = {}
    results["mlp"] = run_mlp_experiment(n_bars=n_bars, seed=seed, n_epochs=30)
    results["lstm"] = run_lstm_experiment(n_bars=n_bars, seed=seed, n_epochs=30)
    results["gru"] = run_gru_experiment(n_bars=n_bars, seed=seed, n_epochs=30)
    results["temporal_cnn"] = run_temporal_cnn_experiment(
        n_bars=n_bars, seed=seed, n_epochs=30
    )
    results["transformer"] = run_transformer_experiment(
        n_bars=n_bars, seed=seed, n_epochs=30
    )
    return results
