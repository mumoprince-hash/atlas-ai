"""XGBoost model family for ATLAS ML.

Provides classification and regression engines built on XGBoost that
satisfy the ModelInterface contract and integrate with the existing
ATLAS ML pipeline (splitting, registry, artifacts, provenance).
"""

from __future__ import annotations

from . import (  # noqa: F401
    classifier,
    config,
    evaluation,
    predictor,
    regressor,
    serialization,
    trainer,
)

# Public API exports
XGBoostConfig = config.XGBoostConfig
XGBoostTrainingConfig = config.XGBoostTrainingConfig
XGBoostDirectionClassifier = classifier.XGBoostDirectionClassifier
XGBoostReturnRegressor = regressor.XGBoostReturnRegressor
XGBoostTrainer = trainer.XGBoostTrainer
XGBoostPredictor = predictor.XGBoostPredictor