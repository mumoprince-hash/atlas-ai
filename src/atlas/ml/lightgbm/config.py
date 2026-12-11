"""LightGBM configuration with validated hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LightGBMConfig:
    """Validated hyperparameters for LightGBM models.

    Conservative initial defaults preferred. All values should be
    reproducible and documented in model provenance.

    Do not optimize hyperparameters against the final holdout test set.
    """

    # Boosting parameters
    n_estimators: int = 100
    """Maximum number of boosting rounds."""

    num_leaves: int = 31
    """Maximum number of leaves in one tree."""

    max_depth: int = -1
    """Maximum tree depth (-1 means no limit)."""

    learning_rate: float = 0.1
    """Boosting learning rate."""

    subsample: float = 1.0
    """Row sampling ratio per tree (LightGBM ``bagging_fraction``)."""

    colsample_bytree: float = 1.0
    """Column sampling ratio per tree (LightGBM ``feature_fraction``)."""

    min_child_samples: int = 20
    """Minimum number of data points in a leaf."""

    reg_alpha: float = 0.0
    """L1 regularization term on weights."""

    reg_lambda: float = 1.0
    """L2 regularization term on weights."""

    min_split_gain: float = 0.0
    """Minimum loss reduction required to make a further partition."""

    # Objective and metric (overridden by the model class when required)
    objective: str = "regression"
    """LightGBM objective function."""

    metric: str | None = None
    """Evaluation metric for early stopping."""

    # Reproducibility
    random_state: int = 42
    """Random seed for reproducibility."""

    n_jobs: int = -1
    """Number of parallel threads (-1 = all available)."""

    early_stopping_rounds: int | None = 10
    """Rounds without improvement to trigger early stopping."""

    verbosity: int = -1
    """LightGBM log verbosity (-1 silences informational output)."""

    deterministic: bool = True
    """Request deterministic training for reproducible results."""

    def __post_init__(self) -> None:
        if self.n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {self.n_estimators}")
        if self.num_leaves < 2:
            raise ValueError(f"num_leaves must be >= 2, got {self.num_leaves}")
        if self.max_depth == 0 or self.max_depth < -1:
            raise ValueError(f"max_depth must be -1 or >= 1, got {self.max_depth}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if not (0 < self.subsample <= 1):
            raise ValueError(f"subsample must be in (0, 1], got {self.subsample}")
        if not (0 < self.colsample_bytree <= 1):
            raise ValueError(
                f"colsample_bytree must be in (0, 1], got {self.colsample_bytree}"
            )
        if self.min_child_samples < 1:
            raise ValueError(
                f"min_child_samples must be >= 1, got {self.min_child_samples}"
            )
        if self.early_stopping_rounds is not None and self.early_stopping_rounds < 1:
            raise ValueError(
                f"early_stopping_rounds must be >= 1, got {self.early_stopping_rounds}"
            )


@dataclass(frozen=True)
class LightGBMTrainingConfig:
    """Training configuration specifically for LightGBM.

    Separate from LightGBMConfig to isolate training orchestration from
    booster hyperparameters.
    """

    # Training sequence
    n_folds: int = 5
    """Number of walk-forward folds."""

    label_horizon: int = 1
    """Prediction horizon in bars."""

    min_train_bars: int = 30
    """Minimum training samples."""

    min_val_bars: int = 10
    """Minimum validation samples."""

    min_test_bars: int = 10
    """Minimum test samples."""

    purge_bars: int = 0
    """Bars purged from the end of training to avoid label overlap."""

    embargo_bars: int = 0
    """Bars skipped between training and validation."""

    early_stopping: bool = True
    """Whether to use early stopping with validation data."""

    # Validation
    validate_feature_schema: bool = True
    """Whether to validate feature schema compatibility."""

    feature_set_version: str = "6.1.0"
    """Feature schema version used for this training run."""

    # Reproducibility
    random_seed: int = 42
    """Base random seed for the training run."""

    def __post_init__(self) -> None:
        if self.label_horizon < 1:
            raise ValueError(f"label_horizon must be >= 1, got {self.label_horizon}")
        if self.purge_bars < 0:
            raise ValueError(f"purge_bars must be >= 0, got {self.purge_bars}")
        if self.embargo_bars < 0:
            raise ValueError(f"embargo_bars must be >= 0, got {self.embargo_bars}")
