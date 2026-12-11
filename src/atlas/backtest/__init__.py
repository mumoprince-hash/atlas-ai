"""Historical simulation: costs, fills, equity, metrics and calibration."""

from .costs import CostModel
from .engine import BacktestConfig, BacktestDecision, Backtester
from .metrics import calibration_curve, compute_metrics
from .results import (
    BacktestMetrics,
    BacktestResult,
    CalibrationBin,
    CalibrationReport,
    EquityPoint,
    Trade,
)
from .strategy import IntelligenceStrategy, IntelligenceStrategyConfig

__all__ = [
    "BacktestConfig",
    "BacktestDecision",
    "BacktestMetrics",
    "BacktestResult",
    "Backtester",
    "CalibrationBin",
    "CalibrationReport",
    "CostModel",
    "EquityPoint",
    "IntelligenceStrategy",
    "IntelligenceStrategyConfig",
    "Trade",
    "calibration_curve",
    "compute_metrics",
]
