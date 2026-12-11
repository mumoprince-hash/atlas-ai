"""LightGBM model family for ATLAS ML.

Provides classification and regression engines built on LightGBM that satisfy
the existing ATLAS ML pipeline contracts (splitting, registry, artifacts,
provenance, evaluation). LightGBM is an optional dependency and is imported
lazily, so importing this package does not require it to be installed.
"""

from __future__ import annotations

from . import (
    baseline,
    classifier,
    config,
    evaluation,
    predictor,
    regressor,
    serialization,
    trainer,
)

# Public API exports
LightGBMConfig = config.LightGBMConfig
LightGBMTrainingConfig = config.LightGBMTrainingConfig
LightGBMDirectionClassifier = classifier.LightGBMDirectionClassifier
LightGBMReturnRegressor = regressor.LightGBMReturnRegressor
LightGBMTrainer = trainer.LightGBMTrainer
LightGBMPredictor = predictor.LightGBMPredictor

__all__ = [
    "LightGBMConfig",
    "LightGBMDirectionClassifier",
    "LightGBMPredictor",
    "LightGBMReturnRegressor",
    "LightGBMTrainer",
    "LightGBMTrainingConfig",
    "baseline",
    "classifier",
    "config",
    "evaluation",
    "predictor",
    "regressor",
    "serialization",
    "trainer",
]
