"""LightGBM regressor for forward-return prediction.

Predicts the configured forward-return target using existing M6.1 return
labels. Does NOT mix direction labels and return labels.

The predicted return is a research estimate, not a guaranteed return or
expected profit. Do not automatically translate a positive predicted return
into an executable trade.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.interfaces import ModelPrediction
from atlas.ml.lightgbm.classifier import (
    _feature_names_for,
    _import_lightgbm,
    build_booster_params,
)
from atlas.ml.lightgbm.serialization import (
    load_regressor_binary,
    save_regressor_binary,
)

#: Regression objectives that produce a point estimate we can interpret as a
#: forward return. Classification-style objectives are rejected here.
SUPPORTED_REGRESSION_OBJECTIVES: tuple[str, ...] = (
    "regression",
    "regression_l1",
    "huber",
    "fair",
    "quantile",
    "mape",
    "poisson",
    "gamma",
    "tweedie",
)

#: Objectives whose loss is only defined on non-negative targets.
NON_NEGATIVE_TARGET_OBJECTIVES: tuple[str, ...] = ("poisson", "tweedie")

#: Objectives whose loss is only defined on strictly positive targets.
POSITIVE_TARGET_OBJECTIVES: tuple[str, ...] = ("gamma",)

#: Metrics that divide by the true value.
ZERO_SENSITIVE_METRICS: tuple[str, ...] = ("mape", "mape_root")


def _metric_names(metric: Any) -> tuple[str, ...]:
    """Normalise a LightGBM metric specification to a tuple of names."""
    if metric is None:
        return ()
    if isinstance(metric, str):
        return tuple(part.strip() for part in metric.split(",") if part.strip())
    if isinstance(metric, (list, tuple)):
        return tuple(str(part) for part in metric)
    return (str(metric),)


def validate_regression_targets(
    y: np.ndarray,
    objective: str,
    metric: Any = None,
    *,
    split_name: str = "training",
) -> None:
    """Reject targets that the configured objective/metric cannot evaluate.

    Poisson/tweedie require non-negative targets, gamma requires strictly
    positive targets, and MAPE cannot be computed when any target is zero.
    Failing early gives a clear ATLAS error instead of an opaque LightGBM
    failure mid-training.
    """
    values = np.asarray(y, dtype=float)
    if values.size == 0:
        raise ValueError(f"{split_name} targets are empty")

    if objective in NON_NEGATIVE_TARGET_OBJECTIVES:
        negative = int(np.count_nonzero(values < 0))
        if negative:
            raise ValueError(
                f"Objective {objective!r} requires non-negative targets, but the "
                f"{split_name} set contains {negative} negative value(s)"
            )
    if objective in POSITIVE_TARGET_OBJECTIVES:
        non_positive = int(np.count_nonzero(values <= 0))
        if non_positive:
            raise ValueError(
                f"Objective {objective!r} requires strictly positive targets, "
                f"but the {split_name} set contains {non_positive} non-positive "
                "value(s)"
            )

    metric_names = _metric_names(metric)
    if objective == "mape" or any(name in ZERO_SENSITIVE_METRICS for name in metric_names):
        zeros = int(np.count_nonzero(values == 0))
        if zeros:
            raise ValueError(
                "MAPE-based objectives/metrics divide by the target, but the "
                f"{split_name} set contains {zeros} zero value(s)"
            )


class LightGBMReturnRegressor:
    """LightGBM-based return prediction regressor."""

    #: Human-readable model name
    model_family: str = "lightgbm"

    #: Model family identifier
    family: str = "lightgbm"

    #: Feature set version this model was trained with
    feature_set_version: str = "6.1.0"

    #: Prediction horizon in bars
    horizon_bars: int = 1

    #: Regression does not produce class probabilities at all.
    probability_applicable: bool = False

    #: Ordered feature names used during training (preserved on reload).
    feature_names: list[str] | None = None

    #: Regression objective recorded with the trained model.
    objective: str = "regression"

    #: Extra provenance metadata persisted with the model binary.
    extra_metadata: dict[str, Any] | None = None

    #: Whether the model is fitted
    _fitted: bool = False

    #: Trained LightGBM booster (lazy-loaded)
    _model: Any = None

    #: Number of features seen during training
    _n_features: int | None = None

    #: Best boosting iteration selected by validation early stopping.
    _best_iteration: int | None = None

    #: Trained configuration
    _config: Any = None

    #: Training provenance
    _provenance: dict[str, Any] | None = None

    def is_fitted(self) -> bool:
        """Return True if the model has been trained."""
        return self._fitted

    def set_config(self, config: Any) -> None:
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
        config: Any,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        **kwargs: Any,
    ) -> LightGBMReturnRegressor:
        """Train the LightGBM return regressor."""
        lgb = _import_lightgbm()

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples: X={X.shape[0]}, y={y.shape[0]}"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Training features contain NaN or Inf values")
        if not np.all(np.isfinite(y)):
            raise ValueError("Training targets contain NaN or Inf values")

        unique_targets = np.unique(y)
        if len(unique_targets) < 2:
            raise ValueError(
                f"Training data must contain varied return targets, "
                f"got {len(unique_targets)} unique value(s): {unique_targets}"
            )

        objective = getattr(config, "objective", "regression")
        if objective not in SUPPORTED_REGRESSION_OBJECTIVES:
            raise ValueError(
                f"Unsupported regression objective {objective!r}; expected one of "
                f"{SUPPORTED_REGRESSION_OBJECTIVES}"
            )

        metric = getattr(config, "metric", None) or "rmse"
        # Objective- and metric-specific target requirements are validated
        # before any booster work so failures name the actual constraint.
        validate_regression_targets(y, objective, metric, split_name="training")
        params = build_booster_params(
            config, objective=objective, n_classes=1, metric=metric
        )

        feature_names = _feature_names_for(X.shape[1], self.feature_names)
        train_set = lgb.Dataset(
            X, label=y, feature_name=feature_names, free_raw_data=False
        )

        valid_sets = []
        callbacks = []
        if X_val is not None and y_val is not None:
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float)
            if X_val.ndim != 2 or X_val.shape[1] != X.shape[1]:
                raise ValueError("Validation features must match the training schema")
            if not np.all(np.isfinite(X_val)) or not np.all(np.isfinite(y_val)):
                raise ValueError("Validation data contains NaN or Inf values")
            validate_regression_targets(y_val, objective, metric, split_name="validation")
            valid_sets.append(
                lgb.Dataset(
                    X_val,
                    label=y_val,
                    reference=train_set,
                    feature_name=feature_names,
                    free_raw_data=False,
                )
            )
            if getattr(config, "early_stopping_rounds", None) is not None:
                callbacks.append(
                    lgb.early_stopping(config.early_stopping_rounds, verbose=False)
                )

        booster = lgb.train(
            params,
            train_set,
            num_boost_round=getattr(config, "n_estimators", 100),
            valid_sets=valid_sets,
            callbacks=callbacks,
        )

        self._model = booster
        self._fitted = True
        self._config = config
        self._n_features = X.shape[1]
        self.objective = objective
        self._best_iteration = (
            int(booster.best_iteration) if callbacks and booster.best_iteration > 0 else None
        )
        self.feature_names = feature_names
        self.horizon_bars = getattr(config, "horizon_bars", self.horizon_bars)
        self._provenance = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_train": X.shape[0],
            "unique_target_values": len(unique_targets),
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

    def predict(
        self,
        X: np.ndarray,
        as_of: Any = None,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a return prediction for the given features."""
        if not self._fitted:
            return None

        X = self._validate_input(X)
        if not np.all(np.isfinite(X)):
            return None  # abstain on invalid features

        try:
            pred = float(np.asarray(self._model.predict(X[:1]), dtype=float)[0])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None
        if not np.isfinite(pred):
            return None

        # Regression has no class probability. ``probability``/``confidence``
        # are 0.0 as an explicit "not applicable" sentinel.
        return ModelPrediction(
            symbol="",
            timeframe="",
            engine="lightgbm_return",
            direction=0,  # not applicable for regression
            probability=0.0,  # not applicable for regression
            confidence=0.0,  # not applicable for regression
            horizon_bars=self.horizon_bars,
            rationale=(
                "LightGBM forward-return regression estimate; not a probability, "
                "not a guaranteed return and not an executable trade signal"
            ),
            as_of=as_of or datetime.now(UTC),
            regime="unknown",
            diagnostics={
                "lightgbm_predicted_return": pred,
                "probability_applicable": 0.0,
                "abstained": 0.0,
                "n_features": float(X.shape[1]),
            },
        )

    def predict_return(self, X: np.ndarray) -> float | None:
        """Return the predicted return value directly."""
        if not self._fitted:
            return None

        X = self._validate_input(X)
        if not np.all(np.isfinite(X)):
            return None

        try:
            pred = float(np.asarray(self._model.predict(X[:1]), dtype=float)[0])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None
        return pred if np.isfinite(pred) else None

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
        extra["probability_applicable"] = self.probability_applicable

        return replace(
            artifact,
            feature_set_version=self.feature_set_version,
            horizon_bars=self.horizon_bars,
            label_type="returns",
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
        return save_regressor_binary(self, artifact, artifact_manager)

    @classmethod
    def load(
        cls,
        artifact: ArtifactRecord,
        *,
        expected_feature_set_version: str | None = None,
    ) -> LightGBMReturnRegressor | None:
        """Load a model from an artifact record."""
        return load_regressor_binary(
            artifact, expected_feature_set_version=expected_feature_set_version
        )
