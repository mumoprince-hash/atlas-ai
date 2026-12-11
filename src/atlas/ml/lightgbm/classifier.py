"""LightGBM classifier for market direction prediction.

Predicts direction: 1 = upward, -1 = downward, 0 = neutral.

Uses the existing M6.1 direction labels and integrates with M6.2 splitting,
walk-forward validation, artifact persistence and provenance tracking.

LightGBM is an optional dependency. This module imports it lazily so the
rest of ATLAS keeps working when it is not installed.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.calibration.interfaces import CalibrationMixin, CalibrationStatus
from atlas.ml.interfaces import ModelPrediction
from atlas.ml.lightgbm.config import LightGBMConfig
from atlas.ml.lightgbm.serialization import (
    load_classifier_binary,
    save_classifier_binary,
)

#: ATLAS direction label -> position in an aligned [-1, 0, 1] probability row.
_LABEL_POSITION = {-1: 0, 0: 1, 1: 2}

#: Aligned probability position -> ATLAS direction label.
_POSITION_LABEL = {position: label for label, position in _LABEL_POSITION.items()}

LIGHTGBM_INSTALL_HINT = (
    "LightGBM is not installed. Install the optional ML dependency with: "
    "pip install atlas-ai-trader[ml]  (or: pip install lightgbm)"
)


def _import_lightgbm() -> Any:
    """Import LightGBM lazily, raising a clear installation message."""
    try:
        import lightgbm
    except ImportError:
        raise ImportError(LIGHTGBM_INSTALL_HINT) from None
    return lightgbm


def build_booster_params(
    config: LightGBMConfig,
    *,
    objective: str,
    n_classes: int,
    metric: str | None,
) -> dict[str, Any]:
    """Translate a validated config into LightGBM booster parameters."""
    params: dict[str, Any] = {
        "objective": objective,
        "num_leaves": config.num_leaves,
        "learning_rate": config.learning_rate,
        "min_data_in_leaf": config.min_child_samples,
        "lambda_l1": config.reg_alpha,
        "lambda_l2": config.reg_lambda,
        "min_gain_to_split": config.min_split_gain,
        "bagging_fraction": config.subsample,
        "feature_fraction": config.colsample_bytree,
        "seed": config.random_state,
        "num_threads": max(0, config.n_jobs),
        "verbosity": config.verbosity,
        "deterministic": config.deterministic,
    }
    if config.max_depth > 0:
        params["max_depth"] = config.max_depth
    if config.subsample < 1.0:
        params["bagging_freq"] = 1
    if objective == "multiclass":
        params["num_class"] = n_classes
    if metric is not None:
        params["metric"] = metric
    return params


def _feature_names_for(n_features: int, provided: list[str] | None) -> list[str]:
    if provided:
        if len(provided) != n_features:
            raise ValueError(
                f"Feature schema has {len(provided)} names, data has {n_features} features"
            )
        return list(provided)
    return [f"f{i}" for i in range(n_features)]


class LightGBMDirectionClassifier(CalibrationMixin):
    """LightGBM-based market direction classifier."""

    #: This model emits class probabilities, so calibration applies.
    probability_applicable: bool = True

    #: Human-readable model name
    model_family: str = "lightgbm"

    #: Model family identifier
    family: str = "lightgbm"

    #: Feature set version this model was trained with
    feature_set_version: str = "6.1.0"

    #: Prediction horizon in bars
    horizon_bars: int = 1

    #: Label type
    label_type: str = "direction"

    #: Raw LightGBM probabilities are NOT calibrated confidence values.
    #: Probability calibration is deferred to M6.5.
    probability_calibrated: bool = False

    #: Human-readable calibration status reported with every prediction.
    calibration_status: str = "uncalibrated"

    #: Ordered feature names used during training (preserved on reload).
    feature_names: list[str] | None = None

    #: ATLAS direction labels seen during training.
    classification_classes: list[int] | None = None

    #: LightGBM class position -> ATLAS direction label.
    class_index_to_label: dict[int, int] | None = None

    #: Extra provenance metadata persisted with the model binary.
    extra_metadata: dict[str, Any] | None = None

    #: Whether the model is fitted
    _fitted: bool = False

    #: Trained LightGBM booster (lazy-loaded)
    _model: Any = None

    #: Number of features seen during training
    _n_features: int | None = None

    #: Number of classes seen during training
    _n_classes: int | None = None

    #: Best boosting iteration selected by validation early stopping.
    _best_iteration: int | None = None

    #: Trained configuration
    _config: LightGBMConfig | None = None

    #: Training provenance
    _provenance: dict[str, Any] | None = None

    def is_fitted(self) -> bool:
        """Return True if the model has been trained."""
        return self._fitted

    def set_config(self, config: LightGBMConfig) -> None:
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
        config: LightGBMConfig,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        **kwargs: Any,
    ) -> LightGBMDirectionClassifier:
        """Train the LightGBM direction classifier.

        Parameters
        ----------
        X : np.ndarray
            Training features, point-in-time only.
        y : np.ndarray
            Training labels (direction: 1=up, -1=down, 0=neutral).
        config : LightGBMConfig
            Validated hyperparameter configuration.
        X_val : np.ndarray, optional
            Validation features for early stopping.
        y_val : np.ndarray, optional
            Validation labels for early stopping.

        Returns
        -------
        LightGBMDirectionClassifier
            Self, for method chaining.
        """
        lgb = _import_lightgbm()

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples: X={X.shape[0]}, y={y.shape[0]}"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Training features contain NaN or Inf values")
        if not np.all(np.isfinite(y)):
            raise ValueError("Training labels contain NaN or Inf values")

        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Training data must contain at least 2 classes, "
                f"got {len(unique_labels)} unique label(s): {unique_labels}"
            )

        bad_labels = sorted({int(label) for label in unique_labels} - {-1, 0, 1})
        if bad_labels:
            raise ValueError(
                f"Direction labels must be -1, 0 or 1; got unsupported values {bad_labels}"
            )

        # Explicit encoding: LightGBM requires contiguous class indices from 0.
        present_labels = sorted(int(label) for label in unique_labels)
        encoding = {idx: label for idx, label in enumerate(present_labels)}
        label_to_position = {label: idx for idx, label in encoding.items()}
        y_encoded = np.array([label_to_position[int(label)] for label in y], dtype=int)

        n_classes = len(present_labels)
        objective = "multiclass" if n_classes > 2 else "binary"
        metric = "multi_logloss" if n_classes > 2 else "binary_logloss"
        params = build_booster_params(
            config, objective=objective, n_classes=n_classes, metric=metric
        )

        feature_names = _feature_names_for(X.shape[1], self.feature_names)
        train_set = lgb.Dataset(
            X, label=y_encoded, feature_name=feature_names, free_raw_data=False
        )

        valid_sets = []
        callbacks = []
        if X_val is not None and y_val is not None:
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val)
            if X_val.ndim != 2 or X_val.shape[1] != X.shape[1]:
                raise ValueError("Validation features must match the training schema")
            if not np.all(np.isfinite(X_val)):
                raise ValueError("Validation features contain NaN or Inf values")
            unknown = sorted(
                {int(label) for label in np.unique(y_val)} - set(present_labels)
            )
            if unknown:
                raise ValueError(
                    f"Validation labels {unknown} were not present in training; "
                    "the class encoding cannot represent them"
                )
            y_val_encoded = np.array(
                [label_to_position[int(label)] for label in y_val], dtype=int
            )
            valid_sets.append(
                lgb.Dataset(
                    X_val,
                    label=y_val_encoded,
                    reference=train_set,
                    feature_name=feature_names,
                    free_raw_data=False,
                )
            )
            if config.early_stopping_rounds is not None:
                callbacks.append(
                    lgb.early_stopping(config.early_stopping_rounds, verbose=False)
                )

        booster = lgb.train(
            params,
            train_set,
            num_boost_round=config.n_estimators,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )

        self._model = booster
        self._fitted = True
        # Persist the *effective* objective, not the caller's placeholder.
        self._config = replace(config, objective=objective, metric=metric)
        self._n_features = X.shape[1]
        self._n_classes = n_classes
        self._best_iteration = (
            int(booster.best_iteration) if callbacks and booster.best_iteration > 0 else None
        )
        self.class_index_to_label = encoding
        self.classification_classes = present_labels
        self.feature_names = feature_names
        self._provenance = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_train": X.shape[0],
            "n_classes": n_classes,
            "unique_labels": n_classes,
            "objective": objective,
            "best_iteration": self._best_iteration,
            "validation_used_for_early_stopping": bool(callbacks),
            "train_test_boundary": kwargs.get("train_test_boundary", None),
            "feature_schema_version": self.feature_set_version,
        }

        return self

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        """Validate a prediction feature matrix or raise."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
        if self._n_features is not None and X.shape[1] != self._n_features:
            raise ValueError(
                f"X must have {self._n_features} features, got {X.shape[1]}"
            )
        return X

    def _predict_proba_rows(self, X: np.ndarray) -> np.ndarray:
        """Return raw class probabilities in ATLAS ``[-1, 0, 1]`` order."""
        raw = np.asarray(self._model.predict(X), dtype=float)
        if raw.ndim == 1:
            # Binary objective: P(class 1) only.
            binary = np.column_stack([1.0 - raw, raw])
        elif raw.ndim == 2:
            binary = raw
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unexpected LightGBM prediction shape: {raw.shape}")

        encoding = self.class_index_to_label or {}
        if binary.shape[1] != len(encoding):
            raise ValueError(
                f"LightGBM returned {binary.shape[1]} probability column(s) "
                f"for {len(encoding)} encoded class(es)"
            )
        aligned = np.zeros((binary.shape[0], 3), dtype=float)
        for position in range(binary.shape[1]):
            label = encoding.get(position)
            if label is None:
                raise ValueError(f"Missing class encoding for position {position}")
            aligned[:, _LABEL_POSITION[int(label)]] = binary[:, position]
        return aligned

    def predict(
        self,
        X: np.ndarray,
        as_of: Any = None,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a directional prediction for the given features."""
        if not self._fitted:
            return None

        X = self._validate_input(X)
        if not np.all(np.isfinite(X)):
            return None  # abstain on invalid features

        try:
            aligned = self._predict_proba_rows(X[:1])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None
        if aligned.size == 0 or not np.all(np.isfinite(aligned)):
            return None

        raw_row = aligned[0]
        calibrated_row, status = self.calibrate_probability_row(raw_row)
        use_calibrated = (
            status is CalibrationStatus.CALIBRATED and calibrated_row is not None
        )
        row = calibrated_row if use_calibrated else raw_row
        raw_probability = float(raw_row[int(np.argmax(raw_row))])
        calibrated_probability = (
            float(calibrated_row[int(np.argmax(calibrated_row))])
            if calibrated_row is not None
            else 0.0
        )
        position = int(np.argmax(row))
        label = _POSITION_LABEL[position]
        probability = float(row[position])

        if use_calibrated:
            rationale = (
                "LightGBM direction classification; reported probability is "
                "calibrated on strictly out-of-sample evidence "
                f"({self.calibration_status})"
            )
        elif status is CalibrationStatus.INSUFFICIENT_EVIDENCE:
            rationale = (
                "LightGBM direction classification; a calibrator exists but "
                "has insufficient evidence, so the raw probability is reported"
            )
        else:
            rationale = (
                "LightGBM direction classification; reported probability is "
                "the raw uncalibrated class probability"
            )

        return ModelPrediction(
            symbol="",  # set by caller
            timeframe="",  # set by caller
            engine="lightgbm_direction",
            direction=label,
            probability=probability if use_calibrated else raw_probability,
            confidence=probability if use_calibrated else raw_probability,
            horizon_bars=self.horizon_bars,
            rationale=rationale,
            as_of=as_of or datetime.now(UTC),
            regime="unknown",
            diagnostics={
                "lightgbm_class": float(position),
                "lightgbm_probability": raw_probability,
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

    def predict_calibrated_proba(
        self,
        X: np.ndarray,
    ) -> tuple[np.ndarray | None, CalibrationStatus]:
        """Return ``(calibrated_row, status)`` for one decision bar."""
        raw_row = self.predict_proba(X)
        if raw_row is None:
            return None, CalibrationStatus.UNAVAILABLE
        calibrated_row, status = self.calibrate_probability_row(raw_row)
        if status is not CalibrationStatus.CALIBRATED:
            return None, status
        return calibrated_row, status

    def predict_proba(self, X: np.ndarray) -> np.ndarray | None:
        """Return class probabilities in ATLAS label order [-1, 0, 1]."""
        if not self._fitted:
            return None

        X = self._validate_input(X)
        if not np.all(np.isfinite(X)):
            return None

        try:
            aligned = self._predict_proba_rows(X[:1])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None
        if aligned.size == 0 or not np.all(np.isfinite(aligned)):
            return None
        return aligned[0]

    def feature_importance(self, importance_type: str = "gain") -> dict[str, float] | None:
        """Return normalized feature importance scores."""
        if not self._fitted:
            return None

        mapping = {"gain": "gain", "weight": "split", "cover": "cover"}
        if importance_type not in mapping:
            raise ValueError(f"Unknown importance_type: {importance_type}")

        try:
            raw = self._model.feature_importance(importance_type=mapping[importance_type])
        except Exception:  # noqa: BLE001 - reported as unavailable
            return None

        names = self.feature_names or []
        if not names:
            return None
        values = {names[i]: float(value) for i, value in enumerate(raw)}
        total = sum(values.values())
        if total > 0:
            values = {key: value / total for key, value in values.items()}
        return values

    def save(self, artifact: ArtifactRecord) -> ArtifactRecord:
        """Save model metadata to an artifact record (not the binary)."""
        if not self._fitted:
            raise ValueError("Cannot save unfitted model")

        extra = dict(artifact.extra_metadata)
        extra["model_family"] = self.model_family
        extra["probability_calibrated"] = self.probability_calibrated

        return replace(
            artifact,
            feature_set_version=self.feature_set_version,
            horizon_bars=self.horizon_bars,
            label_type=self.label_type,
            metrics=self._provenance or {},
            status="TRAINED",
            extra_metadata=extra,
        )

    def save_binary(
        self,
        artifact: ArtifactRecord,
        artifact_manager: ArtifactManager,
    ) -> ArtifactRecord:
        """Save the trained LightGBM model using native persistence."""
        return save_classifier_binary(self, artifact, artifact_manager)

    @classmethod
    def load(
        cls,
        artifact: ArtifactRecord,
        *,
        expected_feature_set_version: str | None = None,
    ) -> LightGBMDirectionClassifier | None:
        """Load a model from an artifact record."""
        return load_classifier_binary(
            artifact, expected_feature_set_version=expected_feature_set_version
        )
