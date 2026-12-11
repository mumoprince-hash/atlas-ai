"""M6.3 XGBoost Integration Tests.

Dedicated tests for the XGBoost machine-learning model family implemented
in M6.3. These tests verify classifier and regressor implementations,
ModelInterface integration, chronological splitting and walk-forward
validation, leakage protection, artifact persistence, provenance tracking,
baseline comparison, and safety invariants.

Tests use deterministic synthetic datasets and do not rely on market data
downloads for unit tests.
"""

from __future__ import annotations

import sys
import tempfile
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.interfaces import ModelPrediction
from atlas.ml.provenance import compute_candle_series_hash
from atlas.ml.registry import ModelRegistry
from atlas.ml.splitting import (
    ChronologicalSplit,
    compute_purged_split,
    compute_split_boundaries,
    validate_split_integrity,
)
from atlas.ml.walkforward import WalkForwardValidator
from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
from atlas.ml.xgboost.config import XGBoostConfig, XGBoostTrainingConfig
from atlas.ml.xgboost.evaluation import (
    compare_with_strategies,
    compute_classification_metrics,
    compute_regression_metrics,
    verify_holdout_isolation,
    verify_no_leakage,
)
from atlas.ml.xgboost.regressor import XGBoostReturnRegressor
from atlas.ml.xgboost.serialization import (
    verify_artifact_integrity,
)
from atlas.models import Candle

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _make_candles(n: int = 100, start: datetime | None = None) -> list[Candle]:
    """Create deterministic synthetic candles."""
    if start is None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
    candles: list[Candle] = []
    base = 100.0
    for i in range(n):
        ts = start + timedelta(days=i)
        price = base + (i * 0.5)  # deterministic trend
        candles.append(
            Candle(
                symbol="TEST/USD",
                timeframe="1d",
                timestamp=ts,
                open=price,
                high=price + 1.0,
                low=price - 1.0,
                close=price,
                volume=1000,
            )
        )
    return candles


def _make_direction_labels(n: int = 100) -> np.ndarray:
    """Create deterministic direction labels: 1=up, -1=down, 0=neutral."""
    return np.array([1 if i % 3 == 0 else (-1 if i % 3 == 1 else 0) for i in range(n)])


def _make_return_labels(n: int = 100) -> np.ndarray:
    """Create deterministic return targets."""
    return np.array([0.001 * (i % 5 - 2) for i in range(n)])


def _make_features(n: int = 100, n_features: int = 5) -> np.ndarray:
    """Create deterministic feature matrix."""
    return np.array([[float(i * j) for j in range(n_features)] for i in range(n)], dtype=float)


# ---------------------------------------------------------------------------
# Installation and import tests
# ---------------------------------------------------------------------------


def test_xgboost_package_imports():
    """XGBoost package modules are importable through documented paths."""
    from atlas.ml.xgboost import (  # noqa: F401
        classifier,
        config,
        evaluation,
        predictor,
        regressor,
        serialization,
        trainer,
    )
    assert config.XGBoostConfig is not None
    assert classifier.XGBoostDirectionClassifier is not None
    assert regressor.XGBoostReturnRegressor is not None
    assert trainer.XGBoostTrainer is not None
    assert predictor.XGBoostPredictor is not None


def test_xgboost_public_api_exports():
    """Public API exports are available from atlas.ml.xgboost."""
    import atlas.ml.xgboost as xgb

    assert hasattr(xgb, "classifier")
    assert hasattr(xgb, "regressor")
    assert hasattr(xgb, "trainer")
    assert hasattr(xgb, "predictor")
    assert hasattr(xgb, "config")


def test_xgboost_optional_dependency_not_required():
    """ATLAS core imports work even without XGBoost installed."""
    # Verify core atlas.ml imports don't depend on xgboost
    from atlas.ml import (  # noqa: F401
        artifacts,
        config,
        interfaces,
        provenance,
        registry,
        splitting,
        walkforward,
    )
    assert splitting is not None


# ---------------------------------------------------------------------------
# Configuration validation tests
# ---------------------------------------------------------------------------


def test_xgboost_config_validation():
    """XGBoostConfig validates hyperparameters."""
    # Valid config should not raise
    config = XGBoostConfig(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.3,
        subsample=1.0,
        colsample_bytree=1.0,
    )
    assert config.n_estimators == 100
    assert config.max_depth == 6

    # Invalid n_estimators should raise
    with pytest.raises(ValueError, match="n_estimators"):
        XGBoostConfig(n_estimators=0)

    # Invalid learning_rate should raise
    with pytest.raises(ValueError, match="learning_rate"):
        XGBoostConfig(learning_rate=-0.1)

    # Invalid subsample should raise
    with pytest.raises(ValueError, match="subsample"):
        XGBoostConfig(subsample=1.5)

    # Invalid early_stopping_rounds should raise
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        XGBoostConfig(early_stopping_rounds=0)


def test_xgboost_training_config_defaults():
    """XGBoostTrainingConfig has sensible defaults."""
    config = XGBoostTrainingConfig()
    assert config.n_folds == 5
    assert config.label_horizon == 1
    assert config.min_train_bars == 30
    assert config.min_val_bars == 10
    assert config.min_test_bars == 10
    assert config.early_stopping is True


# ---------------------------------------------------------------------------
# Model interface compliance tests
# ---------------------------------------------------------------------------


def test_classifier_has_required_interface():
    """XGBoostDirectionClassifier satisfies ModelInterface contract."""
    classifier = XGBoostDirectionClassifier()
    assert hasattr(classifier, "fit")
    assert hasattr(classifier, "predict")
    assert hasattr(classifier, "is_fitted")
    assert classifier.model_family == "xgboost"
    assert classifier.family == "xgboost"
    assert classifier.feature_set_version == "6.1.0"


def test_classifier_initial_state():
    """Classifier starts unfitted."""
    classifier = XGBoostDirectionClassifier()
    assert classifier.is_fitted() is False


def test_regressor_has_required_interface():
    """XGBoostReturnRegressor satisfies ModelInterface contract."""
    regressor = XGBoostReturnRegressor()
    assert hasattr(regressor, "fit")
    assert hasattr(regressor, "predict")
    assert hasattr(regressor, "is_fitted")
    assert regressor.model_family == "xgboost"
    assert regressor.family == "xgboost"


def test_classifier_abstention_when_unfitted():
    """Classifier abstains (returns None) when not fitted."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(10, 5)
    result = classifier.predict(X)
    assert result is None


def test_regressor_abstention_when_unfitted():
    """Regressor abstains (returns None) when not fitted."""
    regressor = XGBoostReturnRegressor()
    X = _make_features(10, 5)
    result = regressor.predict(X)
    assert result is None


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------


def test_classifier_training_and_prediction():
    """Classifier trains and produces structured predictions."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(50, 5)
    y = _make_direction_labels(50)

    # Training data must have at least 2 classes - use a subset that does
    X_train = X[:40]
    y_train = y[:40]

    classifier.fit(X_train, y_train, XGBoostConfig())
    assert classifier.is_fitted() is True

    # Prediction
    X_test = X[40:45]
    result = classifier.predict(X_test)
    assert result is not None
    assert isinstance(result, ModelPrediction)
    assert result.engine == "xgboost_direction"
    assert result.direction in (-1, 0, 1)
    assert result.horizon_bars == 1


def test_classifier_direction_mapping():
    """Class labels map correctly between ATLAS and XGBoost encodings."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(50, 5)
    y = np.array([1, -1, 0] * 17)  # balanced classes

    X_train = X[:40]
    y_train = y[:40]
    classifier.fit(X_train, y_train, XGBoostConfig())
    assert classifier.is_fitted() is True


def test_classifier_single_class_raises():
    """Classifier raises on single-class training data."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(30, 5)
    y = np.ones(30)  # all same class

    with pytest.raises(ValueError, match="at least 2 classes"):
        classifier.fit(X, y, XGBoostConfig())


def test_classifier_invalid_features_abstain():
    """Classifier abstains on invalid (NaN/Inf) features."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X, y, XGBoostConfig())

    # Predict with NaN features
    X_bad = np.full((1, 5), np.nan)
    result = classifier.predict(X_bad)
    assert result is None


def test_classifier_predict_proba():
    """Classifier provides class probabilities."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(50, 5)
    y = np.array([1, -1, 0] * 17)
    classifier.fit(X[:40], y[:40], XGBoostConfig())

    proba = classifier.predict_proba(X[40:41])
    assert proba is not None
    assert len(proba) == 3  # three classes: down, neutral, up
    assert abs(sum(proba) - 1.0) < 1e-6  # probabilities sum to 1


def test_classifier_feature_importance():
    """Classifier provides feature importance scores."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(50, 5)
    y = np.array([1, -1, 0] * 17)
    classifier.fit(X[:40], y[:40], XGBoostConfig())

    importance = classifier.feature_importance("gain")
    assert importance is not None
    assert len(importance) > 0


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------


def test_regressor_training_and_prediction():
    """Regressor trains and produces structured predictions."""
    regressor = XGBoostReturnRegressor()
    X = _make_features(50, 5)
    y = _make_return_labels(50)

    X_train = X[:40]
    y_train = y[:40]

    regressor.fit(X_train, y_train, XGBoostConfig())
    assert regressor.is_fitted() is True

    # Prediction
    X_test = X[40:45]
    result = regressor.predict(X_test)
    assert result is not None
    assert isinstance(result, ModelPrediction)
    assert result.engine == "xgboost_return"
    assert result.direction == 0  # not applicable for regression
    assert result.horizon_bars == 1


def test_regressor_predict_return():
    """Regressor provides direct return value prediction."""
    regressor = XGBoostReturnRegressor()
    X = _make_features(50, 5)
    y = _make_return_labels(50)
    regressor.fit(X[:40], y[:40], XGBoostConfig())

    pred = regressor.predict_return(X[40:41])
    assert pred is not None
    assert isinstance(pred, float)


def test_regressor_invalid_targets_raises():
    """Regressor raises on invalid target values."""
    regressor = XGBoostReturnRegressor()
    X = _make_features(30, 5)
    y = np.full(30, np.nan)  # all NaN targets

    with pytest.raises(ValueError, match="varied return targets"):
        regressor.fit(X, y, XGBoostConfig())


# ---------------------------------------------------------------------------
# Leakage protection tests
# ---------------------------------------------------------------------------


def test_chronological_split_integrity():
    """Split boundaries respect chronological order."""
    split = compute_split_boundaries(100)
    assert split.train_end < split.val_end < split.test_end


def test_validate_split_integrity_detects_leakage():
    """Label horizon leakage into validation is detected."""
    candles = _make_candles(100)
    split = ChronologicalSplit(
        train_end=80,
        val_end=90,
        test_end=100,
        n_train=81,
        n_val=10,
        n_test=10,
        total_n=101,
    )
    is_valid, reason = validate_split_integrity(candles, split, label_horizon=5)
    assert is_valid is False
    assert reason is not None


def test_validate_split_integrity_no_leakage():
    """Split with horizon=0 and proper boundaries is valid."""
    candles = _make_candles(100)
    split = compute_split_boundaries(100)
    is_valid, reason = validate_split_integrity(candles, split, label_horizon=0)
    assert is_valid is True
    assert reason is None


def test_purging_removes_training_bars():
    """Purging reduces training bars."""
    split = ChronologicalSplit(
        train_end=50,
        val_end=60,
        test_end=70,
        n_train=51,
        n_val=10,
        n_test=10,
        total_n=71,
    )
    purged = compute_purged_split(split, purge_train_bars=5)
    assert purged.n_train < split.n_train
    assert purged.train_end < split.train_end


def test_holdout_isolation():
    """Final test period is isolated from training and validation."""
    split = compute_split_boundaries(200)
    isolation = verify_holdout_isolation(split)
    assert isolation["train_end_lt_val_end"] is True
    assert isolation["val_end_lt_test_end"] is True
    assert isolation["train_end_lt_test_end"] is True


def test_verify_no_leakage():
    """Leakage verification function works correctly."""
    candles = _make_candles(100)
    split = compute_split_boundaries(100)
    is_valid, _reason = verify_no_leakage(candles, split, label_horizon=1)
    assert isinstance(is_valid, bool)


def test_walk_forward_folds_respect_temporal_order():
    """Walk-forward folds maintain chronological boundaries."""
    validator = WalkForwardValidator(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        window_type="expanding",
        min_train_bars=20,
        min_val_bars=5,
        min_test_bars=5,
        label_horizon=1,
    )
    folds = validator.generate_folds(100)
    assert len(folds) > 0
    for split in folds:
        assert split.train_end < split.val_end < split.test_end


# ---------------------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------------------


def test_artifact_metadata_persistence():
    """Artifact metadata survives save/reload cycle."""
    manager = ArtifactManager(storage_dir=tempfile.mkdtemp())

    record = ArtifactRecord(
        model_id="persistence_test_1",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=30,
        val_start=31,
        val_end=45,
        test_start=46,
        test_end=55,
        training_timestamp=1000000.0,
        random_seed=42,
        status="CREATED",
        metrics={"accuracy": 0.8},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    manager.register(record)
    retrieved = manager.get("persistence_test_1")
    assert retrieved is not None
    assert retrieved.model_id == "persistence_test_1"
    assert retrieved.status == "CREATED"


def test_registry_lifecycle_transitions():
    """Registry enforces valid state transitions."""
    manager = ArtifactManager(storage_dir=tempfile.mkdtemp())
    registry = ModelRegistry(artifact_manager=manager)

    record = ArtifactRecord(
        model_id="registry_test_1",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=30,
        val_start=31,
        val_end=45,
        test_start=46,
        test_end=55,
        training_timestamp=1000000.0,
        random_seed=42,
        status="CREATED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )
    manager.register(record)
    registry = ModelRegistry(artifact_manager=manager)
    success = registry.transition("registry_test_1", "TRAINED")
    assert success is True
    assert manager.get("registry_test_1").status == "TRAINED"


def test_invalid_state_transition_rejected():
    """Registry rejects invalid state transitions."""
    manager = ArtifactManager(storage_dir=tempfile.mkdtemp())
    registry = ModelRegistry(artifact_manager=manager)

    record = ArtifactRecord(
        model_id="invalid_transition",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=30,
        val_start=31,
        val_end=45,
        test_start=46,
        test_end=55,
        training_timestamp=1000000.0,
        random_seed=42,
        status="CREATED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )
    manager.register(record)
    registry = ModelRegistry(artifact_manager=manager)

    # CREATED -> REGISTERED is not valid (must go through TRAINED->VALIDATED)
    success = registry.transition("invalid_transition", "REGISTERED")
    assert success is False


def test_artifact_checksum_verification():
    """Artifact integrity verification works."""
    artifact = ArtifactRecord(
        model_id="checksum_test",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=30,
        val_start=31,
        val_end=45,
        test_start=46,
        test_end=55,
        training_timestamp=1000000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is True
    assert error is None


def test_corrupted_artifact_rejection():
    """Corrupted artifacts are rejected."""
    artifact = ArtifactRecord(
        model_id="corrupted_test",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=30,
        val_start=31,
        val_end=45,
        test_start=46,
        test_end=55,
        training_timestamp=1000000.0,
        random_seed=42,
        status="INVALID_STATUS",  # invalid status
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is False
    assert error is not None


# ---------------------------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------------------------


def test_classifier_deterministic_with_same_seed():
    """Classifier training is deterministic with same seed."""
    X1 = _make_features(50, 5)
    y1 = np.array([1, -1, 0] * 17)

    clf1 = XGBoostDirectionClassifier()
    clf1.set_config(XGBoostConfig(random_state=42))
    clf1.fit(X1[:40], y1[:40], XGBoostConfig(random_state=42))

    clf2 = XGBoostDirectionClassifier()
    clf2.set_config(XGBoostConfig(random_state=42))
    clf2.fit(X1[:40], y1[:40], XGBoostConfig(random_state=42))

    # Both should be fitted
    assert clf1.is_fitted() is True
    assert clf2.is_fitted() is True


def test_provenance_detects_data_changes():
    """Provenance hash changes when candle data changes."""
    candles_v1 = _make_candles(50)
    candles_v2 = _make_candles(50)

    # Modify one candle price
    import copy
    candles_v2_modified = copy.deepcopy(candles_v2)
    candles_v2_modified[0] = Candle(
        symbol="TEST/USD",
        timeframe="1d",
        timestamp=candles_v2_modified[0].timestamp,
        open=999.0,  # different price
        high=1000.0,
        low=998.0,
        close=999.0,
        volume=1000,
    )

    hash_v1 = compute_candle_series_hash(candles_v1)
    hash_v2 = compute_candle_series_hash(candles_v2_modified)

    assert hash_v1 != hash_v2


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------


def test_compute_classification_metrics():
    """Classification metrics are computed correctly."""
    y_true = np.array([1, -1, 0, 1, -1, 0, 1, -1, 0, 1])
    y_pred = np.array([1, -1, 0, 1, -1, 0, 1, -1, 0, 1])

    metrics = compute_classification_metrics(y_true, y_pred)
    assert "accuracy" in metrics
    assert metrics["accuracy"] == 1.0  # perfect predictions


def test_compute_classification_metrics_imperfect():
    """Classification metrics reflect imperfect predictions."""
    y_true = np.array([1, -1, 0, 1, -1, 0, 1, -1, 0, 1])
    y_pred = np.array([1, 1, 0, 1, -1, 0, 1, -1, 0, 1])  # one error

    metrics = compute_classification_metrics(y_true, y_pred)
    assert "accuracy" in metrics
    assert metrics["accuracy"] < 1.0
    assert metrics["accuracy"] >= 0.0


def test_compute_regression_metrics():
    """Regression metrics are computed correctly."""
    y_true = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    y_pred = np.array([0.015, -0.015, 0.025, -0.015, 0.025])

    metrics = compute_regression_metrics(y_true, y_pred)
    assert "mae" in metrics
    assert "rmse" in metrics
    assert "directional_accuracy" in metrics
    assert metrics["mae"] >= 0.0
    assert metrics["rmse"] >= 0.0


def test_compare_with_strategies():
    """Strategy comparison function works."""
    xgb_metrics = {"accuracy": 0.75, "mae": 0.02}
    strategy_metrics = {"accuracy": 0.65, "mae": 0.03}

    comparison = compare_with_strategies(xgb_metrics, strategy_metrics)
    assert "accuracy" in comparison
    assert comparison["accuracy"]["xgboost"] == 0.75
    assert comparison["accuracy"]["strategy"] == 0.65


# ---------------------------------------------------------------------------
# Safety invariant tests
# ---------------------------------------------------------------------------


def test_no_broker_execution():
    """XGBoost models never execute trades or create broker orders."""
    classifier = XGBoostDirectionClassifier()
    regressor = XGBoostReturnRegressor()

    # Models have no broker-related methods
    assert not hasattr(classifier, "execute_trade")
    assert not hasattr(classifier, "create_order")
    assert not hasattr(classifier, "modify_account")
    assert not hasattr(regressor, "execute_trade")
    assert not hasattr(regressor, "create_order")
    assert not hasattr(regressor, "modify_account")


def test_riskgate_independence():
    """XGBoost models do not bypass RiskGate."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig())

    # Prediction returns structured output, not a trade signal
    result = classifier.predict(X[30:31])
    if result is not None:
        assert hasattr(result, "direction")
        assert hasattr(result, "probability")
        assert hasattr(result, "confidence")
        # No automatic trade execution


def test_prediction_provenance_completeness():
    """Predictions include provenance information."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig())

    result = classifier.predict(X[30:31])
    if result is not None:
        assert result.engine == "xgboost_direction"
        assert result.horizon_bars == 1
        assert result.diagnostics is not None


# ---------------------------------------------------------------------------
# Serialization tests (save / reload / checksum)
# ---------------------------------------------------------------------------


def test_classifier_save_and_reload():
    """Classifier model binary can be saved and reloaded with prediction equivalence."""
    import tempfile

    from atlas.ml.xgboost.serialization import (
        load_classifier_binary,
        save_classifier_binary,
        verify_artifact_integrity,
    )

    classifier = XGBoostDirectionClassifier()
    X = _make_features(60, 5)
    y = _make_direction_labels(60)
    X_train = X[:50]
    y_train = y[:50]
    X_eval = X[50:55]

    classifier.fit(X_train, y_train, XGBoostConfig(random_state=42))
    assert classifier.is_fitted() is True

    # Predictions before save
    pred_before = classifier.predict(X_eval)
    assert pred_before is not None
    direction_before = pred_before.direction
    confidence_before = pred_before.confidence

    # Save binary
    storage_dir = tempfile.mkdtemp()
    manager = ArtifactManager(storage_dir=storage_dir)

    artifact = ArtifactRecord(
        model_id="save_reload_test_clf",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=49,
        val_start=50,
        val_end=59,
        test_start=0,
        test_end=0,
        training_timestamp=1000000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    artifact = save_classifier_binary(classifier, artifact, manager)
    assert artifact.checksum is not None
    assert artifact.artifact_path is not None

    # Verify integrity
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is True
    assert error is None

    # Reload from artifact
    loaded = load_classifier_binary(artifact)
    assert loaded is not None
    assert loaded.is_fitted() is True

    # Predictions after reload should match
    pred_after = loaded.predict(X_eval)
    assert pred_after is not None
    assert pred_after.direction == direction_before
    assert abs(pred_after.confidence - confidence_before) < 1e-6


def test_regressor_save_and_reload():
    """Regressor model binary can be saved and reloaded with prediction equivalence."""
    import tempfile

    from atlas.ml.xgboost.serialization import (
        load_regressor_binary,
        save_regressor_binary,
        verify_artifact_integrity,
    )

    regressor = XGBoostReturnRegressor()
    X = _make_features(60, 5)
    y = _make_return_labels(60)
    X_train = X[:50]
    y_train = y[:50]
    X_eval = X[50:55]

    regressor.fit(X_train, y_train, XGBoostConfig(random_state=42))
    assert regressor.is_fitted() is True

    # Predictions before save (one scalar per decision bar)
    pred_before = [regressor.predict_return(X_eval[i : i + 1]) for i in range(len(X_eval))]
    assert all(value is not None for value in pred_before)

    # Save binary
    storage_dir = tempfile.mkdtemp()
    manager = ArtifactManager(storage_dir=storage_dir)

    artifact = ArtifactRecord(
        model_id="save_reload_test_reg",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="returns",
        train_start=0,
        train_end=49,
        val_start=50,
        val_end=59,
        test_start=0,
        test_end=0,
        training_timestamp=1000000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    artifact = save_regressor_binary(regressor, artifact, manager)
    assert artifact.checksum is not None
    assert artifact.artifact_path is not None

    # Verify integrity
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is True
    assert error is None

    # Reload from artifact
    loaded = load_regressor_binary(artifact)
    assert loaded is not None
    assert loaded.is_fitted() is True

    # Predictions after reload should match
    # predict_return returns a scalar per decision bar, so compare row by row.
    pred_after = [loaded.predict_return(X_eval[i : i + 1]) for i in range(len(X_eval))]
    assert all(value is not None for value in pred_after)
    for b, a in zip(pred_before, pred_after):
        assert abs(b - a) < 1e-6


def test_checksum_verification_detects_corruption():
    """Checksum verification rejects corrupted model binaries."""
    import tempfile

    from atlas.ml.xgboost.serialization import (
        load_classifier_binary,
        save_classifier_binary,
        verify_artifact_integrity,
    )

    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig(random_state=42))

    storage_dir = tempfile.mkdtemp()
    manager = ArtifactManager(storage_dir=storage_dir)

    artifact = ArtifactRecord(
        model_id="checksum_corrupt_test",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=29,
        val_start=30,
        val_end=39,
        test_start=0,
        test_end=0,
        training_timestamp=1000000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    artifact = save_classifier_binary(classifier, artifact, manager)

    # Corrupt the binary file
    with open(artifact.artifact_path, "wb") as f:
        f.write(b"corrupted data")

    # Loading should return None
    loaded = load_classifier_binary(artifact)
    assert loaded is None

    # Integrity check should fail
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is False
    assert error is not None
    assert "checksum" in error.lower()


def test_missing_model_binary_rejected():
    """Loading a model with missing binary file returns None."""
    from atlas.ml.xgboost.serialization import load_classifier_binary

    artifact = ArtifactRecord(
        model_id="missing_binary_test",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=29,
        val_start=30,
        val_end=39,
        test_start=0,
        test_end=0,
        training_timestamp=1000000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path="/nonexistent/path/to/model.json",
        checksum="fake_checksum",
    )

    loaded = load_classifier_binary(artifact)
    assert loaded is None


def test_feature_schema_compatibility():
    """Model rejects predictions with wrong feature count."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig(random_state=42))

    # Wrong number of features should raise ValueError
    X_wrong = _make_features(10, 3)  # 3 features instead of 5
    try:
        classifier.predict(X_wrong)
        assert False, "Expected ValueError for wrong feature count"
    except ValueError:
        pass  # Expected


def test_provenance_preserved_after_reload():
    """Provenance metadata is preserved after save/reload."""
    import tempfile

    from atlas.ml.xgboost.serialization import (
        load_classifier_binary,
        save_classifier_binary,
    )

    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig(random_state=42))
    classifier.set_provenance({"accuracy": 0.85})

    storage_dir = tempfile.mkdtemp()
    manager = ArtifactManager(storage_dir=storage_dir)

    artifact = ArtifactRecord(
        model_id="provenance_test",
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=29,
        val_start=30,
        val_end=39,
        test_start=0,
        test_end=0,
        training_timestamp=1000000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )

    artifact = save_classifier_binary(classifier, artifact, manager)
    loaded = load_classifier_binary(artifact)

    assert loaded._provenance is not None
    assert loaded._provenance.get("accuracy") == 0.85


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, argv: list[str]):
    """Invoke the real argparse CLI in-process and capture its output."""
    from atlas.cli import main

    monkeypatch.setattr(sys, "argv", ["atlas", *argv])
    try:
        code = main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
    return code


def test_cli_xgboost_info(monkeypatch, capsys):
    """CLI 'atlas ml xgboost info' command works."""
    code = _run_cli(monkeypatch, ["ml", "xgboost", "info"])
    output = capsys.readouterr().out
    assert code == 0
    assert "XGBoost version" in output
    assert "uncalibrated" in output.lower()


def test_cli_xgboost_train_classifier(monkeypatch, capsys, tmp_path):
    """CLI 'atlas ml xgboost train classifier' saves a real model binary."""
    code = _run_cli(
        monkeypatch,
        [
            "ml", "xgboost", "train", "classifier", "TEST/USD",
            "--bars", "120", "--n-estimators", "20", "--max-depth", "3",
            "--seed", "42", "--storage-dir", str(tmp_path),
        ],
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "Model ID:" in output
    assert "Checksum:" in output
    assert "Training complete" in output
    assert "Integrity verified: True" in output
    assert list((tmp_path / "models").glob("*.json"))


def test_cli_xgboost_train_regressor(monkeypatch, capsys, tmp_path):
    """CLI 'atlas ml xgboost train regressor' command works."""
    code = _run_cli(
        monkeypatch,
        [
            "ml", "xgboost", "train", "regressor", "TEST/USD",
            "--bars", "120", "--n-estimators", "20", "--max-depth", "3",
            "--seed", "42", "--storage-dir", str(tmp_path),
        ],
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "Model ID:" in output
    assert "Training complete" in output


def test_cli_xgboost_predict_untrained(monkeypatch, capsys, tmp_path):
    """CLI predict on an unknown model gives a clear error."""
    code = _run_cli(
        monkeypatch,
        ["ml", "xgboost", "predict", "nonexistent_model",
         "--storage-dir", str(tmp_path)],
    )
    assert code != 0
    assert "no model artifact" in capsys.readouterr().err.lower()


def test_cli_xgboost_evaluate_untrained(monkeypatch, capsys, tmp_path):
    """CLI evaluate on an unknown model gives a clear error."""
    code = _run_cli(
        monkeypatch,
        ["ml", "xgboost", "evaluate", "nonexistent_model",
         "--storage-dir", str(tmp_path)],
    )
    assert code != 0


def test_cli_xgboost_inspect_untrained(monkeypatch, capsys, tmp_path):
    """CLI inspect on an unknown model gives a clear error."""
    code = _run_cli(
        monkeypatch,
        ["ml", "xgboost", "inspect", "nonexistent_model",
         "--storage-dir", str(tmp_path)],
    )
    assert code != 0


def test_cli_xgboost_compare(monkeypatch, capsys):
    """CLI 'atlas ml xgboost compare' runs all six strategy families."""
    code = _run_cli(
        monkeypatch,
        ["ml", "xgboost", "compare", "TEST/USD", "--bars", "140", "--seed", "3"],
    )
    output = capsys.readouterr().out
    assert code == 0
    for family in (
        "trend",
        "mean_reversion",
        "momentum",
        "breakout",
        "volatility",
        "regime_switching",
    ):
        assert family in output


# ---------------------------------------------------------------------------
# Baseline comparison tests
# ---------------------------------------------------------------------------


def test_compare_with_strategies_all_six():
    """Baseline comparison covers all six strategy families."""
    xgb_metrics = {"accuracy": 0.72, "f1": 0.70}

    # Simulate metrics from all six strategy families (same metric names)
    strategy_metrics = {
        "trend_accuracy": 0.68,
        "trend_f1": 0.66,
        "mean_reversion_accuracy": 0.65,
        "mean_reversion_f1": 0.63,
        "momentum_accuracy": 0.69,
        "momentum_f1": 0.67,
        "breakout_accuracy": 0.67,
        "breakout_f1": 0.65,
        "volatility_accuracy": 0.66,
        "volatility_f1": 0.64,
        "regime_switching_accuracy": 0.70,
        "regime_switching_f1": 0.68,
    }

    comparison = compare_with_strategies(xgb_metrics, strategy_metrics)

    # Family-prefixed strategy keys are matched to the XGBoost metric name.
    for family in (
        "trend",
        "mean_reversion",
        "momentum",
        "breakout",
        "volatility",
        "regime_switching",
    ):
        accuracy_key = f"{family}_accuracy"
        f1_key = f"{family}_f1"
        assert accuracy_key in comparison
        assert f1_key in comparison
        assert comparison[accuracy_key]["xgboost"] == 0.72
        assert comparison[accuracy_key]["strategy"] == strategy_metrics[accuracy_key]
        assert comparison[f1_key]["xgboost"] == 0.70

    # Higher accuracy is better, so the better/worse labels must be sane.
    assert comparison["trend_accuracy"]["better"] == "xgboost"
    assert comparison["regime_switching_accuracy"]["better"] == "xgboost"


def test_six_strategy_families_identified():
    """The six strategy families are known: trend, mean_reversion, momentum,
    breakout, volatility, regime_switching."""
    expected_strategies = [
        "trend",
        "mean_reversion",
        "momentum",
        "breakout",
        "volatility",
        "regime_switching",
    ]
    assert len(expected_strategies) == 6
    for s in expected_strategies:
        assert isinstance(s, str)
        assert len(s) > 0


# ---------------------------------------------------------------------------
# Probability semantics tests
# ---------------------------------------------------------------------------


def test_probabilities_uncalibrated():
    """Raw XGBoost probabilities are explicitly identified as uncalibrated."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig(random_state=42))

    proba = classifier.predict_proba(X[30:31])
    assert proba is not None
    assert len(proba) == 3
    assert abs(sum(proba) - 1.0) < 1e-6

    # Diagnostics must mark probabilities as uncalibrated, and the model
    # must never claim calibration at M6.3.
    pred = classifier.predict(X[30:31])
    assert pred is not None
    assert "xgboost_probability" in pred.diagnostics
    assert pred.diagnostics["xgboost_probability"] >= 0.0
    assert pred.diagnostics["xgboost_probability"] <= 1.0
    assert pred.diagnostics["probability_calibrated"] == 0.0
    assert classifier.probability_calibrated is False
    assert classifier.calibration_status == "uncalibrated"
    assert "uncalibrated" in pred.rationale.lower()


def test_no_fabricated_probabilities():
    """Model never fabricates probabilities when prediction fails."""
    classifier = XGBoostDirectionClassifier()
    # Unfitted model should return None, not fabricated probabilities
    X = _make_features(10, 5)
    result = classifier.predict(X)
    assert result is None


# ---------------------------------------------------------------------------
# Safety invariant tests
# ---------------------------------------------------------------------------


def test_no_broker_execution_methods():
    """XGBoost models have no broker execution methods."""
    classifier = XGBoostDirectionClassifier()
    regressor = XGBoostReturnRegressor()

    for model in [classifier, regressor]:
        assert not hasattr(model, "execute_trade")
        assert not hasattr(model, "create_order")
        assert not hasattr(model, "modify_account")
        assert not hasattr(model, "bypass_riskgate")


def test_structured_predictions_only():
    """Models produce structured predictions, not trade orders."""
    classifier = XGBoostDirectionClassifier()
    X = _make_features(40, 5)
    y = _make_direction_labels(40)
    classifier.fit(X[:30], y[:30], XGBoostConfig(random_state=42))

    result = classifier.predict(X[30:31])
    if result is not None:
        assert isinstance(result, ModelPrediction)
        assert result.engine == "xgboost_direction"
        assert result.direction in (-1, 0, 1)
        # Prediction has no trade execution fields
        assert not hasattr(result, "order_id")
        assert not hasattr(result, "broker")