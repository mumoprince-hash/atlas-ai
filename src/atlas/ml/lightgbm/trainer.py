"""LightGBM training orchestration for ATLAS ML.

Reuses the existing ATLAS training infrastructure: chronological splitting,
purging/embargo, leakage validation and provenance. Training uses the
training window only, early stopping uses the validation window only, and the
final holdout is never touched. No model is promoted automatically.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from atlas.ml.artifacts import ArtifactManager
from atlas.ml.config import EvaluationConfig
from atlas.ml.lightgbm.classifier import LightGBMDirectionClassifier
from atlas.ml.lightgbm.config import LightGBMConfig, LightGBMTrainingConfig
from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor
from atlas.ml.provenance import (
    build_feature_provenance,
    build_split_provenance,
    build_training_provenance,
    compute_candle_series_hash,
)
from atlas.ml.registry import ModelRegistry
from atlas.ml.splitting import compute_split_boundaries


class LightGBMTrainer:
    """Orchestrates LightGBM training within the ATLAS ML pipeline.

    Responsibilities:
    - use the M6.1 feature datasets supplied by the caller;
    - generate chronological partitions using M6.2 splitting;
    - apply purging and embargo where configured;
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
        training_config: LightGBMTrainingConfig | None = None,
        model_config: LightGBMConfig | None = None,
    ) -> None:
        self.artifact_manager = artifact_manager
        self.model_registry = model_registry
        self.training_config = training_config or LightGBMTrainingConfig()
        self.model_config = model_config or LightGBMConfig(
            random_state=self.training_config.random_seed
        )
        self.classifier = LightGBMDirectionClassifier()
        self.regressor = LightGBMReturnRegressor()

    def set_training_config(self, config: LightGBMTrainingConfig) -> None:
        """Set the training configuration."""
        self.training_config = config

    def set_model_config(self, config: LightGBMConfig) -> None:
        """Set the booster hyperparameters."""
        self.model_config = config

    def train(
        self,
        candles: list,
        X: np.ndarray,
        y_direction: np.ndarray,
        y_return: np.ndarray,
        config: LightGBMTrainingConfig | None = None,
    ) -> dict[str, Any]:
        """Execute the LightGBM training sequence.

        Only rows inside the (possibly purged/embargoed) training window are
        fitted. Validation rows are passed only as early-stopping input. The
        final holdout rows are never used here.
        """
        config = config or self.training_config

        if len(candles) < config.min_train_bars + config.min_val_bars + config.min_test_bars:
            raise ValueError(
                "Candle series is too short for the configured split minima: "
                f"{len(candles)} bars"
            )
        if X.shape[0] != len(candles) and X.shape[0] > len(candles):
            raise ValueError("X cannot contain more rows than candles")
        if not (len(y_direction) == len(y_return) == X.shape[0]):
            raise ValueError("X, y_direction and y_return must be aligned")

        # Feature provenance (M6.1 schema, recorded for audit).
        feature_provenance = build_feature_provenance(
            candles, feature_set_version=config.feature_set_version
        )

        # Chronological split (M6.2).
        split = compute_split_boundaries(
            len(candles),
            min_train_bars=config.min_train_bars,
            min_val_bars=config.min_val_bars,
            min_test_bars=config.min_test_bars,
        )

        n_rows = X.shape[0]

        # Row counts are smaller than candle counts when features need a
        # lookback; ``offset`` maps each feature row back to its decision bar.
        last_row_candle = len(candles) - 1 - config.label_horizon
        offset = last_row_candle - (n_rows - 1)
        if offset < 0:
            raise ValueError(
                "Feature rows cannot be aligned to the candle series for this "
                f"label horizon: n_rows={n_rows}, candles={len(candles)}"
            )

        # The split was computed from the candle count, so scale by that.
        scale = n_rows / len(candles) if candles else 0.0
        train_end_base = max(1, int(split.train_end * scale))
        val_end_base = max(train_end_base + 1, int(split.val_end * scale))

        # A label at bar i depends on bar i + horizon. Purge at least the
        # horizon at the end of training/validation, then apply any explicit
        # purge/embargo requested by the caller.
        purge = max(config.purge_bars, config.label_horizon)
        train_end_row = train_end_base - purge
        val_start_row = train_end_base + config.embargo_bars
        val_end_row = val_end_base - purge

        if not (
            0 < train_end_row < val_start_row < val_end_row < val_end_base <= n_rows
        ):
            raise ValueError(
                "Not enough feature rows for a purged chronological split: "
                f"n_rows={n_rows}, train_end={train_end_row}, "
                f"val_start={val_start_row}, val_end={val_end_row}"
            )

        # Explicit leakage check on real decision-bar indices.
        last_train_label_bar = (train_end_row - 1) + offset + config.label_horizon
        first_val_bar = val_start_row + offset
        last_val_label_bar = (val_end_row - 1) + offset + config.label_horizon
        first_test_bar = val_end_base + offset
        if last_train_label_bar >= first_val_bar:
            raise ValueError(
                "Split integrity violation: training labels extend into the "
                f"validation window (bar {last_train_label_bar} >= {first_val_bar})"
            )
        if last_val_label_bar >= first_test_bar:
            raise ValueError(
                "Split integrity violation: validation labels extend into the "
                f"holdout window (bar {last_val_label_bar} >= {first_test_bar})"
            )

        X_train = X[:train_end_row]
        y_dir_train = y_direction[:train_end_row]
        y_ret_train = y_return[:train_end_row]
        X_val = X[val_start_row:val_end_row]
        y_dir_val = y_direction[val_start_row:val_end_row]
        y_ret_val = y_return[val_start_row:val_end_row]

        self.classifier.fit(
            X_train,
            y_dir_train,
            self.model_config,
            X_val=X_val if config.early_stopping else None,
            y_val=y_dir_val if config.early_stopping else None,
        )
        self.regressor.fit(
            X_train,
            y_ret_train,
            self.model_config,
            X_val=X_val if config.early_stopping else None,
            y_val=y_ret_val if config.early_stopping else None,
        )

        # The holdout slice is recorded but deliberately not evaluated here.
        holdout_rows = (val_end_base, n_rows - 1)

        run_id = f"lgb_{uuid.uuid4().hex[:8]}"
        model_id = f"lgb_dir_{uuid.uuid4().hex[:6]}"
        split_provenance = build_split_provenance(
            split, n_total=len(candles), label_horizon=config.label_horizon
        )
        training_provenance = build_training_provenance(
            run_id=run_id,
            model_id=model_id,
            candles=candles,
            split=split,
            feature_provenance=feature_provenance,
            config=self.model_config,
            evaluation_config=EvaluationConfig(),
            metrics={},
            random_seed=config.random_seed,
            training_start=candles[0].timestamp if candles else 0.0,
            training_end=candles[-1].timestamp if candles else 0.0,
            artifact_record=None,
        )

        return {
            "model_family": "lightgbm",
            "split": {
                "train_end": int(split.train_end),
                "val_end": int(split.val_end),
                "test_end": int(split.test_end),
                "n_train": int(split.n_train),
                "n_val": int(split.n_val),
                "n_test": int(split.n_test),
                "train_end_row": train_end_row,
                "val_start_row": val_start_row,
                "val_end_row": val_end_row,
                "holdout_rows": [holdout_rows[0], holdout_rows[1]],
            },
            "classifier": {
                "fitted": self.classifier.is_fitted(),
                "n_classes": self.classifier._n_classes,
                "class_index_to_label": self.classifier.class_index_to_label,
                "feature_set_version": self.classifier.feature_set_version,
                "horizon_bars": self.classifier.horizon_bars,
                "best_iteration": self.classifier._best_iteration,
            },
            "regressor": {
                "fitted": self.regressor.is_fitted(),
                "objective": self.regressor.objective,
                "feature_set_version": self.regressor.feature_set_version,
                "horizon_bars": self.regressor.horizon_bars,
                "best_iteration": self.regressor._best_iteration,
            },
            "provenance": {
                "candle_series_hash": compute_candle_series_hash(candles),
                "feature_provenance": feature_provenance,
                "split_provenance": split_provenance,
                "training_provenance": training_provenance,
            },
            "training_config": {
                "n_folds": config.n_folds,
                "label_horizon": config.label_horizon,
                "min_train_bars": config.min_train_bars,
                "early_stopping": config.early_stopping,
                "purge_bars": config.purge_bars,
                "embargo_bars": config.embargo_bars,
                "random_seed": config.random_seed,
            },
            "holdout_used_for_training": False,
            "holdout_used_for_selection": False,
            "status": "completed",
        }
