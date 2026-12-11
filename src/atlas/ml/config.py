"""Training configuration for ATLAS ML models.

Provides an immutable configuration object that captures all the
parameters needed to reproduce a training run, verify leakage prevention,
and maintain provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from atlas.ml.interfaces import ModelConfig, ModelFamily  # noqa: F401 - needed for public API / test compatibility

from ..features import FEATURE_SET_VERSION  # noqa: F401 - needed for public API / test compatibility


class LabelType(Enum):
    """Types of target labels for ML training."""
    DIRECTION = "direction"
    RETURNS = "returns"


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable training configuration.

    All fields are frozen after creation.  This ensures reproducibility: the same
    configuration + same seed + same data must produce identical results
    (within documented numerical tolerance).

    Validation invariants enforced by ``__post_init__``:
    - Ratios must sum to 1.0
    - Each ratio must be in (0, 1)
    - Temporal order: train_end < val_end < test_end
    - Minimum bars in each segment
    """

    # Identification
    model_id: str
    """Unique identifier for this training run (e.g. 'xgb_eurusd_1d_v1')."""

    instrument: str
    """Trading instrument (e.g. 'EUR/USD')."""

    timeframe: str
    """Candle timeframe (e.g. '1d', '1h')."""

    label_type: LabelType
    """Type of target label: 'direction' or 'returns'."""

    horizon_bars: int
    """Prediction horizon: how many bars into the future the label refers to."""

    # Ratios
    train_ratio: float
    """Fraction of data allocated to training set (chronological prefix)."""

    val_ratio: float
    """Fraction of data allocated to validation set (before the test set)."""

    test_ratio: float
    """Fraction of data reserved for final holdout test set."""

    # Temporal boundaries
    train_end_idx: int
    """Inclusive index in the candle series where training data ends.

    Candles[0..train_end_idx] are used for training.
    """

    val_end_idx: int
    """Inclusive index in the candle series where validation data ends.

    Candles[train_end_idx + 1 .. val_end_idx] are used for validation.
    """

    test_end_idx: int
    """Inclusive index in the candle series where test data ends.

    Candles[val_end_idx + 1 .. test_end_idx] are the final holdout test set.
    """

    # Reproducibility
    random_seed: int
    """RNG seed for reproducible training results."""

    # Minimum sample requirements
    min_train_bars: int = 30
    """Minimum number of bars required for training."""

    min_val_bars: int = 10
    """Minimum number of bars required for validation."""

    min_test_bars: int = 10
    """Minimum number of bars required for testing."""

    # Risk
    estimated_transaction_cost_pct: float = 0.0
    """Estimated transaction cost percentage."""

    # Regimes
    regimes: tuple[str, ...] = ()
    """Market regimes relevant to this training configuration."""

    additional_params: dict[str, Any] = field(default_factory=dict)
    """Model-specific hyperparameters."""

    def __post_init__(self) -> None:
        """Validate configuration invariants after creation."""

        # Ratios must sum to 1.0
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"Training config ratios must sum to 1.0, got {total}"
            )

        # Each ratio must be in (0, 1)
        if not (0 < self.train_ratio < 1):
            raise ValueError(f"train_ratio must be in (0, 1), got {self.train_ratio}")
        if not (0 < self.val_ratio < 1):
            raise ValueError(f"val_ratio must be in (0, 1), got {self.val_ratio}")
        if not (0 < self.test_ratio < 1):
            raise ValueError(f"test_ratio must be in (0, 1), got {self.test_ratio}")

        # Horizon must be positive
        if self.horizon_bars < 1:
            raise ValueError(f"horizon_bars must >= 1, got {self.horizon_bars}")

        # Test indices must be the largest
        if not (self.train_end_idx < self.val_end_idx < self.test_end_idx):
            raise ValueError(
                f"Temporal boundary order invalid: train_end={self.train_end_idx}, "
                f"val_end={self.val_end_idx}, test_end={self.test_end_idx}"
            )

        # Minimum bars check
        if self.train_end_idx + 1 < self.min_train_bars:
            raise ValueError(
                f"Training set has {self.train_end_idx + 1} bars, minimum is {self.min_train_bars}"
            )
        if self.val_end_idx - self.train_end_idx < self.min_val_bars:
            raise ValueError(
                f"Validation set has {self.val_end_idx - self.train_end_idx} bars, "
                f"minimum is {self.min_val_bars}"
            )
        if self.test_end_idx - self.val_end_idx < self.min_test_bars:
            raise ValueError(
                f"Test set has {self.test_end_idx - self.val_end_idx} bars, "
                f"minimum is {self.min_test_bars}"
            )


@dataclass(frozen=True)
class EvaluationConfig:
    """Immutable evaluation configuration."""

    horizon_bars: int = 1
    """Prediction horizon."""

    label_type: str = "direction"
    """Type of target label."""

    # Evaluation boundaries
    train_end_idx: int = 0
    """Inclusive index where training ends."""

    val_end_idx: int = 0
    """Inclusive index where validation ends."""

    test_end_idx: int = 0
    """Inclusive index where test ends."""