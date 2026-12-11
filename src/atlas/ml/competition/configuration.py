"""Configuration for unified model competition.

All thresholds, windows and assumptions are explicit and recorded so a
reviewer can see exactly which bar each competitor had to clear.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompetitionConfig:
    """Configuration for a unified competition run."""

    # Evaluation
    label_horizon: int = 1
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    purge_bars: int = 0
    embargo_bars: int = 0
    transaction_cost_pct: float = 0.0005
    n_walk_forward_folds: int = 3

    # Sample sufficiency
    min_train_samples: int = 30
    min_val_samples: int = 15
    min_test_samples: int = 15

    # Metric thresholds for "winner" designation (None = no threshold)
    min_accuracy_improvement: float | None = 0.01
    min_brier_improvement: float | None = 0.005
    min_sharpe: float | None = 0.5

    # Robustness
    cost_sensitivity: bool = True
    slippage_sensitivity: bool = True
    missing_data_sensitivity: bool = True

    # Regime consistency
    min_regime_samples: int = 20

    # Scoring weights (must sum to 1.0 across predictive/risk/robustness)
    predictive_weight: float = 0.4
    calibration_weight: float = 0.2
    risk_weight: float = 0.25
    stability_weight: float = 0.15

    def __post_init__(self) -> None:
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be in (0, 1)")
        if not 0 < self.val_ratio < 1 - self.train_ratio:
            raise ValueError("val_ratio leaves no test rows")
        if not 0 < self.test_ratio < 1:
            raise ValueError("test_ratio must be in (0, 1)")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
        if self.purge_bars < 0 or self.embargo_bars < 0:
            raise ValueError("purge_bars and embargo_bars must be >= 0")
        if self.transaction_cost_pct < 0:
            raise ValueError("transaction_cost_pct must be >= 0")
        weight_total = (
            self.predictive_weight
            + self.calibration_weight
            + self.risk_weight
            + self.stability_weight
        )
        if abs(weight_total - 1.0) > 1e-9:
            raise ValueError("scoring weights must sum to 1.0")
