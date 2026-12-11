"""PyTorch training orchestration for ATLAS ML.

Reuses the existing ATLAS training infrastructure: chronological splitting,
purging/embargo, leakage validation and provenance. Training uses the
training window only, early stopping uses the validation window only, and the
final holdout is never touched.  No model is promoted automatically.

Torch is imported lazily at runtime.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.artifacts import ArtifactManager
from atlas.ml.pytorch.config import PyTorchConfig, PyTorchTrainingConfig
from atlas.ml.registry import ModelRegistry
from atlas.ml.splitting import compute_split_boundaries


class PyTorchTrainer:
    """Orchestrates PyTorch neural training within the ATLAS ML pipeline.

    Responsibilities:
    - use the M6.1 feature datasets supplied by the caller;
    - generate chronological partitions using M6.2 splitting;
    - apply purging where configured;
    - train both models on the training window only;
    - use the validation window only for early stopping;
    - keep the final holdout isolated;
    - record full training/split/feature provenance;
    - never promote a model automatically.
    """

    def __init__(
        self,
        artifact_manager: ArtifactManager,
        model_registry: ModelRegistry,
        training_config: PyTorchTrainingConfig | None = None,
        model_config: PyTorchConfig | None = None,
    ) -> None:
        self.artifact_manager = artifact_manager
        self.model_registry = model_registry
        self.training_config = training_config or PyTorchTrainingConfig()
        self.model_config = model_config or PyTorchConfig(
            random_seed=self.training_config.random_seed
        )
        from atlas.ml.pytorch.models.mlp import (
            PyTorchDirectionClassifier,
            PyTorchReturnRegressor,
        )

        self.classifier = PyTorchDirectionClassifier()
        self.regressor = PyTorchReturnRegressor()

    def set_training_config(self, config: PyTorchTrainingConfig) -> None:
        """Set the training configuration."""
        self.training_config = config

    def set_model_config(self, config: PyTorchConfig) -> None:
        """Set the network hyperparameters."""
        self.model_config = config

    def train(
        self,
        X: np.ndarray,
        y_direction: np.ndarray,
        y_return: np.ndarray,
        config: PyTorchTrainingConfig | None = None,
    ) -> dict[str, Any]:
        """Execute the PyTorch training sequence.

        Only rows inside the (possibly purged) training window are fitted.
        Validation rows are passed only as early-stopping input.  The final
        holdout rows are never used here.
        """
        import torch

        config = config or self.training_config

        if X.shape[0] != len(y_direction) or X.shape[0] != len(y_return):
            raise ValueError("X, y_direction and y_return must be aligned")

        # Chronological split (M6.2).  Boundaries are inclusive end indices;
        # translate to exclusive row boundaries for slicing.
        split = compute_split_boundaries(
            X.shape[0],
            min_train_bars=config.min_train_bars,
            min_val_bars=config.min_val_bars,
            min_test_bars=config.min_test_bars,
        )

        purge = max(0, getattr(config, "purge_bars", 0))
        train_end = min(split.train_end + 1, X.shape[0])
        val_end = min(split.val_end + 1, X.shape[0])

        if not (0 < train_end < val_end < X.shape[0]):
            raise ValueError(
                "Not enough feature rows for a chronological split: "
                f"n_rows={X.shape[0]}, train_end={train_end}, val_end={val_end}"
            )

        # A label at row i depends on row i + horizon; purge at least the
        # horizon at the end of training/validation.
        purge = max(purge, config.label_horizon)
        train_end_row = train_end - purge
        val_end_row = val_end - purge

        if not (0 < train_end_row < val_end_row):
            raise ValueError(
                "Not enough feature rows for a purged chronological split: "
                f"train_end_row={train_end_row}, val_end_row={val_end_row}"
            )

        X_train = X[:train_end_row]
        y_dir_train = y_direction[:train_end_row]
        y_ret_train = y_return[:train_end_row]
        X_val = X[train_end_row:val_end_row]
        y_dir_val = y_direction[train_end_row:val_end_row]
        y_ret_val = y_return[train_end_row:val_end_row]

        torch.manual_seed(config.random_seed)
        np.random.seed(config.random_seed)

        self.classifier.set_config(self.model_config)
        self.classifier.fit(
            X_train,
            y_dir_train,
            self.model_config,
            X_val=X_val if config.early_stopping else None,
            y_val=y_dir_val if config.early_stopping else None,
        )
        self.regressor.set_config(self.model_config)
        self.regressor.fit(
            X_train,
            y_ret_train,
            self.model_config,
            X_val=X_val if config.early_stopping else None,
            y_val=y_ret_val if config.early_stopping else None,
        )

        # The holdout slice is recorded but deliberately not evaluated here.
        holdout_rows = (val_end, X.shape[0] - 1)

        training_provenance = {
            "run_id": f"pt_{np.random.randint(0, 10 ** 8):08d}",
            "split": {
                "train_end": int(split.train_end),
                "val_end": int(split.val_end),
                "test_end": int(split.test_end),
                "n_train": int(split.n_train),
                "n_val": int(split.n_val),
                "n_test": int(split.n_test),
            },
            "train_end_row": train_end_row,
            "val_end_row": val_end_row,
            "holdout_rows": [int(holdout_rows[0]), int(holdout_rows[1])],
            "config": {
                "n_epochs": self.model_config.n_epochs,
                "batch_size": self.model_config.batch_size,
                "learning_rate": self.model_config.learning_rate,
                "label_horizon": config.label_horizon,
                "min_train_bars": config.min_train_bars,
                "early_stopping": config.early_stopping,
                "random_seed": config.random_seed,
            },
            "holdout_used_for_training": False,
            "holdout_used_for_selection": False,
        }

        return {
            "model_family": "pytorch",
            "split": {
                "train_end": int(split.train_end),
                "val_end": int(split.val_end),
                "test_end": int(split.test_end),
                "n_train": int(split.n_train),
                "n_val": int(split.n_val),
                "n_test": int(split.n_test),
                "train_end_row": int(train_end_row),
                "val_end_row": int(val_end_row),
                "holdout_rows": [int(holdout_rows[0]), int(holdout_rows[1])],
            },
            "classifier": {
                "fitted": self.classifier.is_fitted(),
                "n_classes": len(self.classifier.class_position_to_label),
                "feature_set_version": self.classifier.feature_set_version,
                "horizon_bars": self.classifier.horizon_bars,
            },
            "regressor": {
                "fitted": self.regressor.is_fitted(),
                "objective": self.regressor._config.objective
                if self.regressor._config is not None
                else None,
                "feature_set_version": self.regressor.feature_set_version,
                "horizon_bars": self.regressor.horizon_bars,
            },
            "provenance": training_provenance,
            "training_config": {
                "label_horizon": config.label_horizon,
                "min_train_bars": config.min_train_bars,
                "early_stopping": config.early_stopping,
                "random_seed": config.random_seed,
            },
            "holdout_used_for_training": False,
            "holdout_used_for_selection": False,
            "status": "completed",
        }
