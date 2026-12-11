"""XGBoost classifier for market direction prediction.

Predicts direction: 1 = upward, -1 = downward, 0 = neutral.

Uses existing M6.1 direction labels and integrates with M6.2 splitting,
walk-forward validation, artifact persistence, and provenance tracking.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.calibration.interfaces import CalibrationMixin, CalibrationStatus
from atlas.ml.interfaces import ModelPrediction
from atlas.ml.xgboost.config import XGBoostConfig
from atlas.ml.xgboost.serialization import (
    load_classifier_binary,
    save_classifier_binary,
)

# XGBoost import handled at runtime
# from xgboost import XGBClassifier


# Label mapping: M6.1 uses 1/(-1)/0 for direction
# XGBoost internally uses 0/1/2 for multi:softprob
# We map: -1 (down) -> 0, 0 (neutral) -> 1, 1 (up) -> 2

_DOWN_IDX = 0
_NEUTRAL_IDX = 1
_UP_IDX = 2

_DOWN_VALUE = -1
_NEUTRAL_VALUE = 0
_UP_VALUE = 1

# Reverse mapping: XGBoost class -> ATLAS label
_REVERSE_MAP = {
    _DOWN_IDX: _DOWN_VALUE,
    _NEUTRAL_IDX: _NEUTRAL_VALUE,
    _UP_IDX: _UP_VALUE,
}

#: ATLAS direction label -> position in an aligned [-1, 0, 1] probability row.
_LABEL_POSITION = {_DOWN_VALUE: 0, _NEUTRAL_VALUE: 1, _UP_VALUE: 2}


def _map_xgboost_to_atlas(class_idx: int) -> int:
    """Map XGBoost class index to ATLAS direction label."""
    return _REVERSE_MAP.get(class_idx, _NEUTRAL_VALUE)


def _map_atlas_to_xgboost(label: int) -> int:
    """Map ATLAS direction label to XGBoost class index."""
    for idx, val in _REVERSE_MAP.items():
        if val == label:
            return idx
    return _NEUTRAL_IDX  # default to neutral


class XGBoostDirectionClassifier(CalibrationMixin):
    """XGBoost-based market direction classifier.

    Predicts directional movement using existing M6.1 direction labels.
    Raw probabilities remain available; an attached calibrator (M6.5) can
    provide calibrated probabilities when the evidence supports it.
    """

    #: This model emits class probabilities, so calibration applies.
    probability_applicable: bool = True

    #: Human-readable model name
    model_family: str = "xgboost"

    #: Model family identifier
    family: str = "xgboost"

    #: Feature set version this model was trained with
    feature_set_version: str = "6.1.0"

    #: Prediction horizon in bars
    horizon_bars: int = 1

    #: Label type
    label_type: str = "direction"

    #: Raw XGBoost probabilities are NOT calibrated confidence values.
    #: Probability calibration is deferred to M6.5.
    probability_calibrated: bool = False

    #: Human-readable calibration status reported with every prediction.
    calibration_status: str = "uncalibrated"

    #: Ordered feature names used during training (preserved on reload).
    feature_names: list[str] | None = None

    #: XGBoost class positions seen during training.
    classification_classes: list[int] | None = None

    #: XGBoost contiguous class position -> ATLAS direction label.
    class_index_to_label: dict[int, int] | None = None

    #: Extra provenance metadata persisted with the model binary.
    extra_metadata: dict[str, Any] | None = None

    #: Whether the model is fitted
    _fitted: bool = False

    #: Trained XGBoost model (lazy-loaded)
    _model: Any = None

    #: Number of features seen during training
    _n_features: int | None = None

    #: Trained configuration
    _config: XGBoostConfig | None = None

    #: Training provenance
    _provenance: dict[str, Any] | None = None

    def is_fitted(self) -> bool:
        """Return True if the model has been trained."""
        return self._fitted

    def set_config(self, config: XGBoostConfig) -> None:
        """Set the configuration for this model."""
        self._config = config

    def set_provenance(self, provenance: dict[str, Any]) -> None:
        """Set the training provenance."""
        self._provenance = provenance

    def set_feature_names(self, feature_names: list[str]) -> None:
        """Declare the ordered feature schema used for training."""
        if self._n_features is not None and len(feature_names) != self._n_features:
            raise ValueError(
                f"Feature schema has {len(feature_names)} names, "
                f"model expects {self._n_features}"
            )
        self.feature_names = list(feature_names)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        config: XGBoostConfig,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        **kwargs: Any,
    ) -> XGBoostDirectionClassifier:
        """Train the XGBoost direction classifier.

        Parameters
        ----------
        X : np.ndarray
            Training features. Must only contain bars up to the decision
            point (point-in-time integrity).
        y : np.ndarray
            Training labels (direction: 1=up, -1=down, 0=neutral).
        config : XGBoostConfig
            Validated hyperparameter configuration.
        X_val : np.ndarray, optional
            Validation features for early stopping.
        y_val : np.ndarray, optional
            Validation labels for early stopping.

        Returns
        -------
        XGBoostDirectionClassifier
            Self, for method chaining.

        Raises
        ------
        ValueError
            If training data is invalid or insufficient.
        """
        # Input validation
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples: X={X.shape[0]}, y={y.shape[0]}"
            )

        # Check for single-class dataset
        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Training data must contain at least 2 classes, "
                f"got {len(unique_labels)} unique label(s): {unique_labels}"
            )

        # XGBoost requires contiguous class indices starting at 0, so build an
        # explicit encoding for the labels actually present in the training
        # set and persist it with the model.
        present_labels = sorted(int(label) for label in unique_labels)
        encoding = {idx: label for idx, label in enumerate(present_labels)}
        label_to_position = {label: idx for idx, label in encoding.items()}
        y_xgb = np.array([label_to_position[int(label)] for label in y])

        # Handle missing/invalid values
        if np.any(np.isnan(X)) or np.any(np.isinf(X)):
            raise ValueError("Training features contain NaN or Inf values")

        # Lazy import XGBoost
        try:
            from xgboost import XGBClassifier as _XGBClassifier
        except ImportError:
            raise ImportError(
                "XGBoost is not installed. "
                "Install with: pip install xgboost"
            ) from None

        # The objective must follow the number of classes present. The
        # configured objective is only honoured when it matches the task;
        # otherwise the correct objective is derived from the label encoding.
        n_classes = len(present_labels)
        if n_classes > 2:
            objective = "multi:softprob"
            eval_metric = "mlogloss"
        else:
            objective = "binary:logistic"
            eval_metric = "logloss"

        # Configure the booster
        booster_kwargs: dict[str, Any] = {
            "n_estimators": config.n_estimators,
            "max_depth": config.max_depth,
            "learning_rate": config.learning_rate,
            "subsample": config.subsample,
            "colsample_bytree": config.colsample_bytree,
            "min_child_weight": config.min_child_weight,
            "reg_alpha": config.reg_alpha,
            "reg_lambda": config.reg_lambda,
            "gamma": config.gamma,
            "objective": objective,
            "random_state": config.random_state,
            "n_jobs": config.n_jobs if config.n_jobs > 0 else 1,
            "tree_method": config.tree_method,
        }
        if n_classes > 2:
            booster_kwargs["num_class"] = n_classes

        # Add early stopping if validation data provided
        if config.early_stopping_rounds is not None and X_val is not None and y_val is not None:
            val_y_xgb = np.array([label_to_position.get(int(label), _NEUTRAL_IDX) for label in y_val])
            booster_kwargs["early_stopping_rounds"] = config.early_stopping_rounds
            booster_kwargs["eval_metric"] = eval_metric

            self._model = _XGBClassifier(**booster_kwargs)
            self._model.fit(
                X, y_xgb,
                eval_set=[(X_val, val_y_xgb)],
                verbose=False,
            )
            # Best iteration recorded by early stopping
            self._model_best_iter = self._model.best_iteration
        else:
            self._model = _XGBClassifier(**booster_kwargs)
            self._model.fit(X, y_xgb, verbose=False)

        self._fitted = True
        self._config = config
        self._n_features = X.shape[1]
        self.class_index_to_label = encoding
        self.classification_classes = [int(c) for c in self._model.classes_]
        if not self.feature_names:
            self.feature_names = [f"f{i}" for i in range(self._n_features)]
        self._provenance = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_train": X.shape[0],
            "unique_labels": len(unique_labels),
            "objective": objective,
            "train_test_boundary": kwargs.get("train_test_boundary", None),
            "feature_schema_version": self.feature_set_version,
        }

        return self

    def predict(
        self,
        X: np.ndarray,
        as_of: Any = None,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a directional prediction for the given features.

        Parameters
        ----------
        X : np.ndarray
            Features at the decision bar. Must only use bars[0..bar_index].
        as_of : datetime, optional
            When the prediction is being made (UTC).

        Returns
        -------
        Optional[ModelPrediction]
            The prediction, or None if evidence is insufficient (system should
            abstain).
        """
        if not self._fitted:
            return None

        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")

        # Input validation (schema mismatch is a hard error, not abstention)
        if X.shape[1] != self._n_features:
            raise ValueError(
                f"X must have {self._n_features} features, got {X.shape[1]}"
            )

        if not np.all(np.isfinite(X)):
            return None  # abstain on invalid features

        # XGBoost returns uncalibrated class probabilities, one column per
        # class seen during training.
        try:
            raw_proba = self._model.predict_proba(X[:1])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None

        if raw_proba is None or len(raw_proba) == 0:
            return None

        aligned = self._align_probabilities(raw_proba[0])
        if aligned is None:
            return None

        calibrated_row, status = self.calibrate_probability_row(aligned)
        use_calibrated = (
            status is CalibrationStatus.CALIBRATED and calibrated_row is not None
        )
        row = calibrated_row if use_calibrated else aligned
        raw_probability = float(aligned[int(np.argmax(aligned))])
        calibrated_probability = (
            float(calibrated_row[int(np.argmax(calibrated_row))])
            if calibrated_row is not None
            else 0.0
        )
        position = int(np.argmax(row))
        label = _REVERSE_MAP[position]
        probability = float(row[position])

        if use_calibrated:
            rationale = (
                "XGBoost direction classification; reported probability is "
                "calibrated on strictly out-of-sample evidence "
                f"({self.calibration_status})"
            )
        elif status is CalibrationStatus.INSUFFICIENT_EVIDENCE:
            rationale = (
                "XGBoost direction classification; a calibrator exists but "
                "has insufficient evidence, so the raw probability is reported"
            )
        else:
            rationale = (
                "XGBoost direction classification; reported probability is "
                "the raw uncalibrated class probability"
            )

        prediction = ModelPrediction(
            symbol="",  # set by caller
            timeframe="",  # set by caller
            engine="xgboost_direction",
            direction=label,
            probability=probability if use_calibrated else raw_probability,
            confidence=probability if use_calibrated else raw_probability,
            horizon_bars=self.horizon_bars,
            rationale=rationale,
            as_of=as_of or __import__("datetime").datetime.now(__import__("datetime").UTC),
            regime="unknown",
            diagnostics={
                "xgboost_class": float(position),
                "xgboost_probability": raw_probability,
                "raw_probability": raw_probability,
                "calibrated_probability": calibrated_probability,
                "probability_calibrated": 1.0 if use_calibrated else 0.0,
                "abstained": 0.0,
                "is_fitted": 1.0,
            },
            calibration_status=(
                CalibrationStatus.UNCALIBRATED.value
                if self.calibrator is None
                else status.value
            ),
        )

        return prediction

    def predict_calibrated_proba(
        self,
        X: np.ndarray,
    ) -> tuple[np.ndarray | None, CalibrationStatus]:
        """Return ``(calibrated_row, status)`` for one decision bar.

        Raw probabilities stay available through :meth:`predict_proba`.
        A calibrator with insufficient evidence is not used: the status says
        so and no calibrated row is returned.
        """
        raw_row = self.predict_proba(X)
        if raw_row is None:
            return None, CalibrationStatus.UNAVAILABLE
        calibrated_row, status = self.calibrate_probability_row(raw_row)
        if status is not CalibrationStatus.CALIBRATED:
            return None, status
        return calibrated_row, status

    def _align_probabilities(self, row: np.ndarray) -> np.ndarray | None:
        """Align a predict_proba row to ATLAS order [-1, 0, 1].

        Classes absent from training receive probability 0.
        """
        encoding = self.class_index_to_label or dict(_REVERSE_MAP)
        if len(encoding) != len(row):
            return None

        aligned = np.zeros(3, dtype=float)
        for position, column in enumerate(row):
            label = encoding.get(position)
            if label is None:
                return None
            aligned[_LABEL_POSITION[int(label)]] = float(column)
        if not np.all(np.isfinite(aligned)):
            return None
        return aligned

    def predict_proba(
        self,
        X: np.ndarray,
    ) -> np.ndarray | None:
        """Return class probabilities for the given features.

        Returns probabilities mapped to ATLAS label order:
        [-1 (down), 0 (neutral), 1 (up)].
        """
        if not self._fitted:
            return None

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self._n_features:
            raise ValueError(
                f"X must have {self._n_features} features, got shape {X.shape}"
            )

        try:
            proba = self._model.predict_proba(X[:1])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None

        if proba is None or len(proba) == 0:
            return None

        aligned = self._align_probabilities(proba[0])
        if aligned is None:
            return None
        return aligned  # ordered [down, neutral, up]

    def feature_importance(
        self,
        importance_type: str = "gain",
    ) -> dict[str, float] | None:
        """Return feature importance scores.

        Parameters
        ----------
        importance_type : str
            One of 'gain', 'weight', 'cover'.

        Returns
        -------
        Optional[dict[str, float]]
            Mapping of feature index -> importance score, or None if not fitted.
        """
        if not self._fitted:
            return None

        try:
            booster = self._model.get_booster()
            if importance_type == "gain":
                imp = booster.get_score(importance_type="gain")
            elif importance_type == "weight":
                imp = booster.get_score(importance_type="weight")
            elif importance_type == "cover":
                imp = booster.get_score(importance_type="cover")
            else:
                raise ValueError(f"Unknown importance_type: {importance_type}")

            # Convert to dict with string keys and normalize
            if imp:
                total = sum(imp.values())
                return {k: v / total for k, v in imp.items()} if total > 0 else imp
            return {}
        except Exception:  # noqa: BLE001 - Exception preserved via return None
            return None

    def save(self, artifact: ArtifactRecord) -> ArtifactRecord:
        """Save model state to artifact record.

        Parameters
        ----------
        artifact : ArtifactRecord
            The artifact record to populate with model state.

        Returns
        -------
        ArtifactRecord
            Populated artifact record.
        """
        if not self._fitted:
            raise ValueError("Cannot save unfitted model")

        # Metadata-only save. This does NOT persist the model binary; use
        # ``save_binary`` for real model persistence.
        extra = dict(artifact.extra_metadata)
        extra["model_family"] = self.model_family
        extra["probability_calibrated"] = self.probability_calibrated

        return replace(
            artifact,
            feature_set_version=self.feature_set_version,
            horizon_bars=self.horizon_bars,
            label_type=self.label_type,
            metrics=self._provenance or {},
            status="TRAINED" if self._fitted else "CREATED",
            extra_metadata=extra,
        )

    def save_binary(
        self,
        artifact: ArtifactRecord,
        artifact_manager: ArtifactManager,
    ) -> ArtifactRecord:
        """Save the actual trained XGBoost model binary to disk.

        Parameters
        ----------
        artifact : ArtifactRecord
            The artifact record to populate.
        artifact_manager : ArtifactManager
            ArtifactManager instance for persistence.

        Returns
        -------
        ArtifactRecord
            Populated artifact record with model binary path and checksum.
        """
        return save_classifier_binary(self, artifact, artifact_manager)

    @classmethod
    def load(
        cls,
        artifact: ArtifactRecord,
        *,
        expected_feature_set_version: str | None = None,
    ) -> XGBoostDirectionClassifier | None:
        """Load a model from an artifact record.

        Parameters
        ----------
        artifact : ArtifactRecord
            The artifact record containing model state.

        Returns
        -------
        Optional[XGBoostDirectionClassifier]
            Loaded model or None if artifact is invalid.
        """
        return load_classifier_binary(
            artifact, expected_feature_set_version=expected_feature_set_version
        )