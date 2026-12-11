"""XGBoost configuration with validated hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass

# XGBoost optional import - handled by serialization module
# from xgboost import XGBClassifier, XGBRegressor


@dataclass(frozen=True)
class XGBoostConfig:
    """Validated hyperparameters for XGBoost models.

    Conservative initial defaults preferred. All values should be
    reproducible and documented in model provenance.

    Do not optimize hyperparameters against the final holdout test set.
    """

    # Booster parameters
    n_estimators: int = 100
    """Number of boosted trees (boosting rounds)."""

    max_depth: int = 6
    """Maximum tree depth for base learners."""

    learning_rate: float = 0.3
    """Boosting learning rate (eta)."""

    subsample: float = 1.0
    """Ratio of rows sampled per tree."""

    colsample_bytree: float = 1.0
    """Ratio of columns sampled per tree."""

    min_child_weight: float = 1.0
    """Minimum sum of instance weights needed in a child."""

    reg_alpha: float = 0.0
    """L1 regularization term on weights."""

    reg_lambda: float = 1.0
    """L2 regularization term on weights."""

    gamma: float = 0.0
    """Minimum loss reduction required to make a further partition."""

    # Objective and metric
    objective: str = "binary:logistic"
    """XGBoost objective function."""

    eval_metric: str | None = None
    """Evaluation metric for early stopping."""

    # Reproducibility
    random_state: int = 42
    """Random seed for reproducibility."""

    n_jobs: int = -1
    """Number of parallel threads (-1 = all available)."""

    early_stopping_rounds: int | None = 10
    """Roundes without improvement to trigger early stopping."""

    # Model-specific
    tree_method: str = "auto"
    """XGBoost tree construction algorithm."""

    # Validate config invariants
    def __post_init__(self) -> None:
        if self.n_estimators < 1:
            raise ValueError(f"n_estimators must >= 1, got {self.n_estimators}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must > 0, got {self.learning_rate}")
        if not (0 < self.subsample <= 1):
            raise ValueError(f"subsample must be in (0, 1], got {self.subsample}")
        if not (0 < self.colsample_bytree <= 1):
            raise ValueError(f"colsample_bytree must be in (0, 1], got {self.colsample_bytree}")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must >= 1, got {self.max_depth}")
        if self.early_stopping_rounds is not None and self.early_stopping_rounds < 1:
            raise ValueError(f"early_stopping_rounds must >= 1, got {self.early_stopping_rounds}")


@dataclass(frozen=True)
class XGBoostTrainingConfig:
    """Training configuration specifically for XGBoost.

    Separate from XGBoostConfig to isolate training orchestration
    from booster hyperparameters.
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

    early_stopping: bool = True
    """Whether to use early stopping with validation data."""

    # Validation
    validate_feature_schema: bool = True
    """Whether to validate feature schema compatibility."""

    # Reproducibility
    random_seed: int = 42
    """Base random seed for the training run."""