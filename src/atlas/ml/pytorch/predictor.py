"""Structured prediction helpers for PyTorch models.

Wraps a trained neural model so it produces ATLAS ModelPrediction objects
consistent with the XGBoost/LightGBM classifiers and regressors.
"""

from __future__ import annotations

from typing import Any

from atlas.ml.pytorch.models.mlp import (
    PyTorchReturnRegressor,
)


class PyTorchPredictor:
    """Produces structured predictions from a trained PyTorch model."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(
        self,
        X: Any,
        as_of: Any = None,
        **kwargs: Any,
    ):
        """Return a ModelPrediction, or None when the model abstains."""
        if not getattr(self.model, "is_fitted", lambda: False)():
            return None
        return self.model.predict(X, as_of=as_of, **kwargs)

    def predict_proba(self, X: Any):
        """Return aligned class probabilities or None."""
        if not getattr(self.model, "is_fitted", lambda: False)():
            return None
        if not getattr(self.model, "probability_applicable", False):
            return None
        return self.model.predict_proba(X)

    def predict_return(self, X: Any):
        """Return the predicted forward return or None."""
        if isinstance(self.model, PyTorchReturnRegressor):
            return self.model.predict_return(X)
        if hasattr(self.model, "predict_return"):
            return self.model.predict_return(X)
        return None

    @property
    def is_fitted(self) -> bool:
        return bool(getattr(self.model, "is_fitted", lambda: False)())

    @property
    def calibration_status(self) -> str:
        return str(getattr(self.model, "calibration_status", "uncalibrated"))

    @property
    def probability_applicable(self) -> bool:
        return bool(getattr(self.model, "probability_applicable", False))
