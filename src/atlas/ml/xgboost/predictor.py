"""XGBoost prediction engine for ATLAS ML.

Produces ATLAS-compatible structured predictions from trained XGBoost
models. Supports both direction classification and return regression.
Handles abstention when model is not fitted, features are invalid, or
prediction fails.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.interfaces import ModelPrediction


class XGBoostPredictor:
    """XGBoost prediction engine for ATLAS ML.

    Produces structured ATLAS-compatible predictions from trained
    XGBoost direction classifier and return regressor. Supports
    intelligent abstention when conditions are not met.
    """

    #: Current direction classifier
    classifier: Any = None

    #: Current return regressor
    regressor: Any = None

    #: Feature set version
    feature_set_version: str = "6.1.0"

    #: Prediction horizon in bars
    horizon_bars: int = 1

    #: Whether to apply RiskGate check (always False at this layer)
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
        """Produce a directional prediction.

        Parameters
        ----------
        X : np.ndarray
            Features at the decision bar.
        as_of : datetime, optional
            When the prediction is being made (UTC).

        Returns
        -------
        Optional[ModelPrediction]
            Directional prediction or None if abstention required.
        """
        if self.classifier is None:
            return None

        if not self.classifier.is_fitted():
            return None

        prediction = self.classifier.predict(X, as_of=as_of, **kwargs)
        if prediction is None:
            return None  # abstention

        # Ensure prediction has required fields
        prediction.symbol = kwargs.get("symbol", "")
        prediction.timeframe = kwargs.get("timeframe", "")

        return prediction

    def predict_return(
        self,
        X: np.ndarray,
        as_of: Any = None,
        **kwargs: Any,
    ) -> ModelPrediction | None:
        """Produce a return prediction.

        Parameters
        ----------
        X : np.ndarray
            Features at the decision bar.
        as_of : datetime, optional
            When the prediction is being made (UTC).

        Returns
        -------
        Optional[ModelPrediction]
            Return prediction or None if abstention required.
        """
        if self.regressor is None:
            return None

        if not self.regressor.is_fitted():
            return None

        prediction = self.regressor.predict(X, as_of=as_of, **kwargs)
        if prediction is None:
            return None  # abstention

        # Ensure prediction has required fields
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
        """Produce both direction and return predictions.

        Parameters
        ----------
        X : np.ndarray
            Features at the decision bar.
        as_of : datetime, optional
            When the prediction is being made (UTC).
        symbol : str, optional
            Trading instrument.
        timeframe : str, optional
            Candle timeframe.

        Returns
        -------
        Optional[ModelPrediction]
            Prediction with symbol and timeframe filled in, or None if abstention.
        """
        direction_pred = self.predict_direction(X, as_of=as_of, symbol=symbol, timeframe=timeframe)
        return_pred = self.predict_return(X, as_of=as_of, symbol=symbol, timeframe=timeframe)

        if direction_pred is None and return_pred is None:
            return None  # full abstention

        # Merge predictions - take direction if available, return if available
        if direction_pred is not None and return_pred is not None:
            # Use direction prediction as primary, add return info in diagnostics
            direction_pred.diagnostics["xgboost_predicted_return"] = return_pred.predict_return if hasattr(return_pred, 'predict_return') else 0.0
            return direction_pred
        elif direction_pred is not None:
            return direction_pred
        else:
            return return_pred

    def should_abstain(
        self,
        X: np.ndarray,
        model_fitted_check: bool = True,
        feature_check: bool = True,
    ) -> bool:
        """Determine whether the system should abstain from producing a prediction.

        Parameters
        ----------
        X : np.ndarray
            Features at the decision bar.
        model_fitted_check : bool
            Whether to check if models are fitted.
        feature_check : bool
            Whether to check for invalid features.

        Returns
        -------
        bool
            True if the system should abstain.
        """
        if model_fitted_check:
            if self.classifier is not None and not self.classifier.is_fitted():
                return True
            if self.regressor is not None and not self.regressor.is_fitted():
                return True

        return bool(feature_check and (np.any(np.isnan(X)) or np.any(np.isinf(X))))