"""Configuration for controlled retraining.

All thresholds and limits are explicit and recorded so a reviewer can see
exactly which bar a retraining candidate had to clear.  Nothing here
introduces automatic promotion or live trading.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrainingConfig:
    """Configuration for the controlled retraining workflow."""

    # Candidate selection
    min_candidate_improvement: float = 0.01
    """Minimum relative improvement required over the registered model."""
    min_candidate_samples: int = 60
    """Minimum evaluation samples required for a candidate."""
    require_holdout_isolation: bool = True
    """Whether the final holdout must remain untouched during retraining."""
    require_calibration_separation: bool = True
    """Whether calibration must use a separate segment from early stopping."""

    # Scheduling
    max_concurrent_jobs: int = 1
    """Maximum concurrent retraining jobs (kept at 1 to avoid uncontrolled training)."""
    job_timeout_seconds: float = 3600.0
    """Maximum wall-clock time for a single retraining job."""
    failed_job_recovery: bool = True
    """Whether failed jobs may be retried."""

    # Training
    purge_bars: int = 0
    """Extra bars purged between training and validation windows."""
    label_horizon: int = 1
    """Prediction horizon used to generate labels."""
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    random_seed: int = 42

    # Comparison
    require_same_instrument: bool = True
    require_same_timeframe: bool = True
    require_same_horizon: bool = True
    require_same_evaluation_window: bool = True
    require_comparable_information: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be in (0, 1)")
        if not 0 < self.val_ratio < 1 - self.train_ratio:
            raise ValueError("val_ratio leaves no holdout rows")
        if self.max_concurrent_jobs < 1:
            raise ValueError("max_concurrent_jobs must be >= 1")
        if self.job_timeout_seconds <= 0:
            raise ValueError("job_timeout_seconds must be > 0")
