"""Structured intelligence engines.

Engines answer "what is the probability of an up move, and why?" They do not
size positions, place orders or bypass risk controls.
"""

from .adaptive_ensemble import AdaptiveEnsemble, AdaptiveEnsembleConfig
from .base import Prediction, neutral_prediction
from .ensemble import (
    EnsembleConfig,
    IntelligenceOrchestrator,
    combine_predictions,
    prediction_to_signal,
)
from .quant import QuantConfig, QuantEngine
from .regime import Regime, RegimeState, detect_regime
from .strategy_intelligence_manager import (
    StrategyIntelligenceManager,
    StrategyPerformanceSummary,
    StrategyPredictionRecord,
)
from .technical import TechnicalConfig, TechnicalEngine

__all__ = [
    "AdaptiveEnsemble",
    "AdaptiveEnsembleConfig",
    "EnsembleConfig",
    "IntelligenceOrchestrator",
    "Prediction",
    "QuantConfig",
    "QuantEngine",
    "Regime",
    "RegimeState",
    "StrategyIntelligenceManager",
    "StrategyPerformanceSummary",
    "StrategyPredictionRecord",
    "TechnicalConfig",
    "TechnicalEngine",
    "combine_predictions",
    "detect_regime",
    "neutral_prediction",
    "prediction_to_signal",
]
