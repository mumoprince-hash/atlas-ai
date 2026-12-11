"""LightGBM prediction engine for ATLAS ML.

Produces ATLAS-compatible structured predictions from trained LightGBM
models. Supports both direction classification and return regression and
abstains when the model is not fitted or the features are invalid. Models at
this layer never execute trades or touch RiskGate.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.interfaces import ModelPrediction


class LightGBMPredictor:
    """Prediction engine wrapping trained LightGBM models."""

    #: Current direction classifier
    classifier: Any = None

    #: Current return regressor
    regressor: Any = None

    #: Feature set version
    feature_set_version: str = "6.1.0"

    #: Prediction horizon in bars
    horizon_bars: int = 1

    #: Whether to apply a RiskGate check (always False at this layer)
    apply_riskgate: bool = False

    def set_classifier(self, classifier: Any) -> None:
        """Set the trained direction classifier."""
        self.classifier = classifier

    def set_regressor(self, regressor: Any) -> None:
        """Set the trained return regressor."""
        self.regressor = regressor

    def predict_direction(
        self,
        X: np.ndarray,
        as_of: Any = None,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a directional prediction, or abstain."""
        if self.classifier is None or not self.classifier.is_fitted():
            return None

        prediction = self.classifier.predict(X, as_of=as_of, **kwargs)
        if prediction is None:
            return None

        prediction.symbol = kwargs.get("symbol", "")
        prediction.timeframe = kwargs.get("timeframe", "")
        return prediction

    def predict_return(
        self,
        X: np.ndarray,
        as_of: Any = None,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a return prediction, or abstain."""
        if self.regressor is None or not self.regressor.is_fitted():
            return None

        prediction = self.regressor.predict(X, as_of=as_of, **kwargs)
        if prediction is None:
            return None

        prediction.symbol = kwargs.get("symbol", "")
        prediction.timeframe = kwargs.get("timeframe", "")
        return prediction

    def predict(
        self,
        X: np.ndarray,
        as_of: Any = None,
        symbol: str = "",
        timeframe: str = "",
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce both direction and return predictions where available."""
        direction_pred = self.predict_direction(
            X, as_of=as_of, symbol=symbol, timeframe=timeframe
        )
        return_pred = self.predict_return(
            X, as_of=as_of, symbol=symbol, timeframe=timeframe
        )

        if direction_pred is None and return_pred is None:
            return None  # full abstention

        if direction_pred is not None and return_pred is not None:
            predicted_return = return_pred.diagnostics.get(
                "lightgbm_predicted_return", 0.0
            )
            direction_pred.diagnostics["lightgbm_predicted_return"] = float(
                predicted_return
            )
            return direction_pred
        return direction_pred if direction_pred is not None else return_pred

    def should_abstain(
        self,
        X: np.ndarray,
        model_fitted_check: bool = True,
        feature_check: bool = True,
    ) -> bool:
        """Return True when the system should abstain from predicting."""
        if model_fitted_check:
            if self.classifier is not None and not self.classifier.is_fitted():
                return True
            if self.regressor is not None and not self.regressor.is_fitted():
                return True

        return bool(
            feature_check and (np.any(np.isnan(X)) or np.any(np.isinf(X)))
        )
