"""Model interface for ATLAS ML algorithms.

Defines the common contract that all ML models must satisfy to integrate
with ATLAS's training, evaluation, and registry infrastructure.

Models must never execute trades, construct broker orders or bypass RiskGate.
Predictions must be compatible with ATLAS's existing structured Prediction format.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ModelFamily(Enum):
    """Families of ML models for categorisation and diagnostics."""
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    PYTORCH = "pytorch"
    SKLEARN = "sklearn"
    CUSTOM = "custom"


class ModelStatus(Enum):
    """Lifecycle states for a model in the registry."""
    CREATED = "created"
    TRAINED = "trained"
    VALIDATED = "validated"
    REGISTERED = "registered"
    REJECTED = "rejected"
    RETIRED = "retired"


@dataclass(frozen=True)
class ModelConfig:
    """Immutable model training configuration.

    Holds all settings needed to train, reproduce, and validate a model.
    Instances should be considered frozen/immutable after creation.
    """

    model_family: ModelFamily
    """The ML family this model belongs to."""

    feature_set_version: str = "6.1.0"
    """The feature schema version used for training."""

    horizon_bars: int = 1
    """Prediction horizon: how many bars into the future the label refers to."""

    label_type: str = "direction"
    """Type of target label: 'direction' or 'returns'."""

    train_ratio: float = 0.7
    """Fraction of data allocated to training (chronological split)."""

    val_ratio: float = 0.15
    """Fraction of data allocated to validation (chronological split)."""

    test_ratio: float = 0.15
    """Fraction of data allocated to final holdout test set."""

    random_seed: int = 42
    """Random seed for reproducibility."""

    n_bags: int = 1
    """Number of bags/boosting rounds (model-specific)."""

    additional_params: dict[str, Any] = field(default_factory=dict)
    """Model-specific hyperparameters."""


@dataclass(frozen=True)
class ModelArtifact:
    """Metadata describing a trained model artifact.

    Stores provenance and metadata separately from the model binary
    (which would be stored on disk or in object storage).
    """

    model_id: str
    """Unique identifier for this model (e.g. 'xgb_eurusd_1d_v1')."""

    model_family: ModelFamily
    """The ML family this model belongs to."""

    version: str
    """Model version string (e.g. '1.0.0')."""

    feature_set_version: str
    """The feature schema version used during training."""

    horizon_bars: int
    """Prediction horizon used during training."""

    label_type: str
    """Target label type used during training."""

    train_start: int
    """Inclusive start index of training period in the original candle series."""

    train_end: int
    """Inclusive end index of training period."""

    val_start: int
    """Inclusive start index of validation period."""

    val_end: int
    """Inclusive end index of validation period."""

    test_start: int
    """Inclusive start index of test period."""

    test_end: int
    """Inclusive end index of test period."""

    training_timestamp: float
    """Unix timestamp when training completed."""

    random_seed: int
    """Random seed used for reproducibility."""

    status: ModelStatus
    """Current lifecycle status."""

    metrics: dict[str, float] = field(default_factory=dict)
    """Evaluation metrics (validated only)."""

    extra_metadata: dict[str, Any] = field(default_factory=dict)
    """Arbitrary extra metadata."""


@dataclass(frozen=True)
class ModelPrediction:
    """A prediction produced by an ML model.

    This is the contract that all ML models must satisfy.  The fields
    mirror ATLAS's existing ``Prediction`` format so the adaptive ensemble
    and intelligence manager can consume the output without modification.
    """

    symbol: str
    """Instrument the prediction applies to."""

    timeframe: str
    """Timeframe (e.g. '1d', '1h')."""

    engine: str
    """Identifier of the model that produced this prediction (e.g. 'xgb_eurusd_1d_v1')."""

    direction: int
    """1 = long, -1 = short, 0 = neutral."""

    probability: float
    """Probability assigned to the predicted direction (0 to 1)."""

    confidence: float
    """Model's internal confidence score (may differ from probability)."""

    horizon_bars: int
    """Prediction horizon in bars."""

    rationale: str
    """Human-readable explanation of the prediction."""

    as_of: datetime
    """When the prediction was computed (UTC)."""

    regime: str = "unknown"
    """Market regime at the time of the prediction."""

    diagnostics: dict[str, float] = field(default_factory=dict)
    """Additional diagnostic information from the model."""

    calibration_status: str = "uncalibrated"
    """Explicit probability-calibration status: 'uncalibrated', 'calibrated',
    'unavailable' or 'insufficient_evidence'.  Regressors always report
    'uncalibrated' because they emit no probability."""


class ModelInterface:
    """Abstract base class for ATLAS ML models.

    Concrete ML model implementations (XGBoost, LightGBM, PyTorch) must
    subclass this and implement the required methods.  The interface
    ensures compatibility with the rest of the ATLAS system.

    Notes
    -----
    - Models must never execute trades or construct broker orders.
    - Models must only use data available at the decision bar (no look-ahead).
    - Models should return ``Prediction | None``, returning ``None`` when
      evidence is insufficient (the system should abstain).
    """

    #: Human-readable model name
    name: str = "unnamed_ml_model"

    #: Model family identifier
    family: ModelFamily = ModelFamily.CUSTOM

    #: Feature set version this model was trained with
    feature_set_version: str = "6.1.0"

    def train(
        self,
        X: Any,
        y: Any,
        config: ModelConfig,
        X_val: Any | None = None,
        y_val: Any | None = None,
    ) -> ModelArtifact:
        """Train the model on provided features and labels.

        Parameters
        ----------
        X : array-like or dataframe
            Training features.  Must only contain bars up to the decision
            point (point-in-time integrity).
        y : array-like
            Training labels (direction or returns).
        config : ModelConfig
            Training configuration.
        X_val : array-like, optional
            Validation features.  May be None if no validation data.
        y_val : array-like, optional
            Validation labels.  May be None if no validation data.

        Returns
        -------
        ModelArtifact
            Metadata describing the trained model.  Must include the
            train/val/test boundaries and evaluation metrics.
        """
        raise NotImplementedError

    def predict(
        self,
        X: Any,
        as_of: datetime,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a prediction for the given features.

        Parameters
        ----------
        X : array-like or dataframe
            Features at the decision bar.  Must only use bars[0..bar_index].
        as_of : datetime
            When the prediction is being made (UTC).
        **kwargs : dict
            Additional model-specific parameters.

        Returns
        -------
        Optional[ModelPrediction]
            The prediction, or ``None`` if evidence is insufficient (system
            should abstain).
        """
        raise NotImplementedError

    def get_config(self) -> ModelConfig:
        """Return the configuration used for this model's training."""
        raise NotImplementedError

    def get_artifact(self) -> ModelArtifact:
        """Return the artifact metadata for this trained model."""
        raise NotImplementedError

    def is_valid_for_research(self) -> bool:
        """Return True if the model is in a state eligible for research use.

        Only models status ``VALIDATED`` or ``REGISTERED`` should be
        eligible.  ``REJECTED`` and ``RETIRED`` models are not.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} family={self.family}>"
