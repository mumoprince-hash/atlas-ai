"""Candidate trainer for controlled retraining.

Trains a candidate model on historical data under chronological constraints:
training window only, validation window only for early stopping, and the
final holdout left untouched.  Reproducible seeds and full provenance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.pytorch.config import PyTorchConfig, PyTorchTrainingConfig
from atlas.ml.pytorch.models.gru import (
    PyTorchGRUClassifier,
    PyTorchGRURegressor,
)
from atlas.ml.pytorch.models.lstm import (
    PyTorchLSTMClassifier,
    PyTorchLSTMRegressor,
)
from atlas.ml.pytorch.models.mlp import (
    PyTorchDirectionClassifier,
    PyTorchReturnRegressor,
)
from atlas.ml.pytorch.models.temporal_cnn import (
    PyTorchTemporalCNNClassifier,
    PyTorchTemporalCNNRegressor,
)
from atlas.ml.pytorch.models.transformer import (
    PyTorchTransformerClassifier,
    PyTorchTransformerRegressor,
)

CLASSIFIER_MAP = {
    "mlp": PyTorchDirectionClassifier,
    "lstm": PyTorchLSTMClassifier,
    "gru": PyTorchGRUClassifier,
    "temporal_cnn": PyTorchTemporalCNNClassifier,
    "transformer": PyTorchTransformerClassifier,
}

REGRESSOR_MAP = {
    "mlp": PyTorchReturnRegressor,
    "lstm": PyTorchLSTMRegressor,
    "gru": PyTorchGRURegressor,
    "temporal_cnn": PyTorchTemporalCNNRegressor,
    "transformer": PyTorchTransformerRegressor,
}


class CandidateTrainer:
    """Trains a retraining candidate under chronological constraints."""

    def __init__(
        self,
        storage_dir: str,
        *,
        config: PyTorchTrainingConfig | None = None,
    ) -> None:
        self.storage_dir = storage_dir
        self.config = config or PyTorchTrainingConfig()

    def train_candidate(
        self,
        *,
        architecture: str,
        model_type: str,
        X: np.ndarray,
        y_direction: np.ndarray,
        y_return: np.ndarray,
        train_end_row: int,
        val_end_row: int,
        purge_bars: int = 0,
        label_horizon: int = 1,
        random_seed: int = 42,
        n_epochs: int = 30,
        hidden_dim: int = 32,
    ) -> dict[str, Any]:
        """Train a candidate model on the training window only.

        Validation rows are used only for early stopping.  The final holdout
        (rows >= val_end_row) is never touched.  Returns a result dict with
        the fitted model, provenance, and window metadata.
        """
        if X.shape[0] != len(y_direction) or X.shape[0] != len(y_return):
            raise ValueError("X, y_direction and y_return must be aligned")

        # Apply purge at the end of training/validation for label-horizon safety.
        purge = max(purge_bars, label_horizon)
        train_end_row = max(1, train_end_row - purge)
        val_end_row = max(train_end_row + 1, val_end_row - purge)

        if not (0 < train_end_row < val_end_row < X.shape[0]):
            raise ValueError(
                "Not enough feature rows for a purged chronological split: "
                f"train_end_row={train_end_row}, val_end_row={val_end_row}, "
                f"n_rows={X.shape[0]}"
            )

        X_train = X[:train_end_row]
        y_dir_train = y_direction[:train_end_row]
        y_ret_train = y_return[:train_end_row]
        X_val = X[train_end_row:val_end_row]
        y_dir_val = y_direction[train_end_row:val_end_row]
        y_ret_val = y_return[train_end_row:val_end_row]

        import torch

        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

        pconfig = PyTorchConfig(
            n_epochs=n_epochs,
            hidden_dim=hidden_dim,
            random_seed=random_seed,
            use_batch_norm=False,
        )

        if model_type == "classifier":
            model_cls = CLASSIFIER_MAP[architecture]
            model = model_cls()
            model.set_config(pconfig)
            model.fit(
                X_train,
                y_dir_train,
                pconfig,
                X_val=X_val,
                y_val=y_dir_val,
            )
        else:
            model_cls = REGRESSOR_MAP[architecture]
            model = model_cls()
            model.set_config(pconfig)
            model.fit(
                X_train,
                y_ret_train,
                pconfig,
                X_val=X_val,
                y_val=y_ret_val,
            )

        if not model.is_fitted():
            raise RuntimeError("Candidate training failed: model not fitted")

        return {
            "model": model,
            "model_type": model_type,
            "architecture": architecture,
            "train_end_row": int(train_end_row),
            "val_end_row": int(val_end_row),
            "holdout_start_row": int(val_end_row),
            "holdout_end_row": int(X.shape[0] - 1),
            "config": pconfig,
            "provenance": dict(model._provenance or {}),
        }
