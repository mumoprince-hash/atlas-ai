"""PyTorch experimental model family for ATLAS ML.

Provides neural-network experiments (MLP, LSTM, GRU, Temporal CNN,
Transformer encoder) that satisfy the ATLAS ModelInterface contract and
integrate with the existing ML pipeline (splitting, registry, artifacts,
provenance, calibration).

PyTorch is an optional dependency.  This package never imports torch at
module load time; every torch usage is deferred to runtime so the rest of
ATLAS keeps working when PyTorch is not installed.

Models are experimental research tools.  They never execute trades,
construct broker orders, or bypass RiskGate.
"""

from __future__ import annotations

from . import (
    config,
    datasets,
    evaluation,
    experiments,
    models,
    predictor,
    serialization,
    trainer,
)

# Public API exports (imported lazily only when torch is available)
PyTorchConfig = config.PyTorchConfig
PyTorchDirectionClassifier = models.mlp.PyTorchDirectionClassifier
PyTorchReturnRegressor = models.mlp.PyTorchReturnRegressor
PyTorchTrainer = trainer.PyTorchTrainer
PyTorchPredictor = predictor.PyTorchPredictor

__all__ = [
    "PyTorchConfig",
    "PyTorchDirectionClassifier",
    "PyTorchPredictor",
    "PyTorchReturnRegressor",
    "PyTorchTrainer",
    "config",
    "datasets",
    "evaluation",
    "experiments",
    "models",
    "predictor",
    "serialization",
    "trainer",
]
