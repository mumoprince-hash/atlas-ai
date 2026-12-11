"""XGBoost regressor for forward-return prediction.

Predicts the configured forward-return target using existing M6.1 return
labels. Does NOT mix direction labels and return labels.

The predicted return is a research estimate, not a guaranteed return or
expected profit. Do not automatically translate a positive predicted return
into an executable trade.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.interfaces import ModelPrediction
from atlas.ml.xgboost.serialization import (
    load_regressor_binary,
    save_regressor_binary,
)

# XGBoost import handled at runtime
# from xgboost import XGBRegressor


class XGBoostReturnRegressor:
    """XGBoost-based return prediction regressor.

    Predicts the configured forward-return target using existing M6.1
    return labels. Preserves the exact target definition and does not mix
    direction labels and return labels.
    """

    #: Human-readable model name
    model_family: str = "xgboost"

    #: Model family identifier
    family: str = "xgboost"

    #: Feature set version this model was trained with
    feature_set_version: str = "6.1.0"

    #: Prediction horizon in bars
    horizon_bars: int = 1

    #: Regression does not produce class probabilities at all.
    probability_applicable: bool = False

    #: Ordered feature names used during training (preserved on reload).
    feature_names: list[str] | None = None

    #: Extra provenance metadata persisted with the model binary.
    extra_metadata: dict[str, Any] | None = None

    #: Whether the model is fitted
    _fitted: bool = False

    #: Trained XGBoost model (lazy-loaded)
    _model: Any = None

    #: Number of features seen during training
    _n_features: int | None = None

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
    ) -> XGBoostReturnRegressor:
        """Train the XGBoost return regressor.

        Parameters
        ----------
        X : np.ndarray
            Training features.
        y : np.ndarray
            Training return targets (forward-return as configured).
        config : Any
            Training configuration including hyperparameters.
        X_val : np.ndarray, optional
            Validation features for early stopping.
        y_val : np.ndarray, optional
            Validation targets for early stopping.

        Returns
        -------
        XGBoostReturnRegressor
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

        # Check for single-class dataset (all returns same sign or zero)
        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Training data must contain varied return targets, "
                f"got {len(unique_labels)} unique value(s): {unique_labels}"
            )

        # Handle missing/invalid values
        if np.any(np.isnan(X)) or np.any(np.isinf(X)):
            raise ValueError("Training features contain NaN or Inf values")
        if np.any(np.isnan(y)) or np.any(np.isinf(y)):
            raise ValueError("Training targets contain NaN or Inf values")

        # Lazy import XGBoost
        try:
            from xgboost import XGBRegressor as _XGBRegressor
        except ImportError:
            raise ImportError(
                "XGBoost is not installed. "
                "Install with: pip install xgboost"
            ) from None

        # Configure the booster
        booster_kwargs: dict[str, Any] = {
            "n_estimators": config.n_estimators if hasattr(config, "n_estimators") else 100,
            "max_depth": config.max_depth if hasattr(config, "max_depth") else 6,
            "learning_rate": config.learning_rate if hasattr(config, "learning_rate") else 0.3,
            "subsample": config.subsample if hasattr(config, "subsample") else 1.0,
            "colsample_bytree": config.colsample_bytree if hasattr(config, "colsample_bytree") else 1.0,
            "min_child_weight": config.min_child_weight if hasattr(config, "min_child_weight") else 1.0,
            "reg_alpha": config.reg_alpha if hasattr(config, "reg_alpha") else 0.0,
            "reg_lambda": config.reg_lambda if hasattr(config, "reg_lambda") else 1.0,
            "gamma": config.gamma if hasattr(config, "gamma") else 0.0,
            "objective": "reg:squarederror",
            "random_state": config.random_state if hasattr(config, "random_state") else 42,
            "n_jobs": config.n_jobs if hasattr(config, "n_jobs") and config.n_jobs > 0 else 1,
            "tree_method": "auto",
        }

        # Add early stopping if validation data provided
        if config.early_stopping_rounds is not None and X_val is not None and y_val is not None:
            booster_kwargs["early_stopping_rounds"] = config.early_stopping_rounds
            booster_kwargs["eval_metric"] = "rmse"

            self._model = _XGBRegressor(**booster_kwargs)
            self._model.fit(
                X, y,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            self._model_best_iter = self._model.best_iteration
        else:
            self._model = _XGBRegressor(**booster_kwargs)
            self._model.fit(X, y, verbose=False)

        self._fitted = True
        self._config = config
        self._n_features = X.shape[1]
        self.horizon_bars = getattr(config, "horizon_bars", 1)
        if not self.feature_names:
            self.feature_names = [f"f{i}" for i in range(self._n_features)]
        self._provenance = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_train": X.shape[0],
            "unique_target_values": len(unique_labels),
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
        """Produce a return prediction for the given features.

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

        # XGBoost predict: returns raw prediction (float for regression)
        try:
            pred = float(self._model.predict(X[:1])[0])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None

        if not np.isfinite(pred):
            return None

        # Regression has no class probability. ``probability``/``confidence``
        # are set to 0.0 as an explicit "not applicable" sentinel — never as a
        # meaningful confidence value.
        prediction = ModelPrediction(
            symbol="",
            timeframe="",
            engine="xgboost_return",
            direction=0,  # not applicable for regression
            probability=0.0,  # not applicable for regression
            confidence=0.0,  # not applicable for regression
            horizon_bars=self.horizon_bars,
            rationale=(
                "XGBoost forward-return regression estimate; not a probability, "
                "not a guaranteed return and not an executable trade signal"
            ),
            as_of=as_of or __import__("datetime").datetime.now(__import__("datetime").UTC),
            regime="unknown",
            diagnostics={
                "xgboost_predicted_return": pred,
                "probability_applicable": 0.0,
                "abstained": 0.0,
                "n_features": float(X.shape[1]),
            },
        )

        return prediction

    def predict_return(self, X: np.ndarray) -> float | None:
        """Return the predicted return value directly.

        Parameters
        ----------
        X : np.ndarray
            Features at the decision bar.

        Returns
        -------
        Optional[float]
            Predicted return, or None if model not fitted or prediction fails.
        """
        if not self._fitted:
            return None

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self._n_features:
            raise ValueError(
                f"X must have {self._n_features} features, got shape {X.shape}"
            )
        if not np.all(np.isfinite(X)):
            return None

        try:
            pred = float(self._model.predict(X[:1])[0])
        except Exception:  # noqa: BLE001 - prediction failure => abstain
            return None

        return pred if np.isfinite(pred) else None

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
        extra["probability_applicable"] = self.probability_applicable

        return replace(
            artifact,
            feature_set_version=self.feature_set_version,
            horizon_bars=self.horizon_bars,
            label_type="returns",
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
        return save_regressor_binary(self, artifact, artifact_manager)

    @classmethod
    def load(
        cls,
        artifact: ArtifactRecord,
        *,
        expected_feature_set_version: str | None = None,
    ) -> XGBoostReturnRegressor | None:
        """Load a model from an artifact record.

        Parameters
        ----------
        artifact : ArtifactRecord
            The artifact record containing model state.

        Returns
        -------
        Optional[XGBoostReturnRegressor]
            Loaded model or None if artifact is invalid.
        """
        return load_regressor_binary(
            artifact, expected_feature_set_version=expected_feature_set_version
        )