"""M6.6 PyTorch experimental model family tests.

Dedicated tests for the PyTorch milestone:

* MLP, LSTM, GRU, Temporal CNN and Transformer training (direction and return).
* Sequence boundary correctness and causal information constraints.
* Chronological splits and holdout isolation.
* Reproducibility, early stopping and gradient clipping.
* Classification and regression metrics.
* Feature-schema validation.
* Safe (weights-only) serialization.
* Fresh-instance restoration and prediction equivalence.
* Calibration status (uncalibrated unless explicitly calibrated).
* Optional-dependency behaviour (core imports without torch).
* Paper-only safety invariants (no trade or promotion surface).

All data is deterministic synthetic data; no market downloads are required.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.pytorch.config import PyTorchConfig, PyTorchTrainingConfig
from atlas.ml.pytorch.datasets import (
    build_sequence_dataset,
    chronological_sequence_split,
)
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
from atlas.ml.pytorch.serialization import (
    load_network_weights_for_artifact,
    save_classifier_binary,
    verify_artifact_integrity,
)
from atlas.ml.pytorch.trainer import PyTorchTrainer
from atlas.ml.research import build_research_dataset, make_synthetic_candles

ARCHITECTURES = [
    ("mlp", PyTorchDirectionClassifier, PyTorchReturnRegressor),
    ("lstm", PyTorchLSTMClassifier, PyTorchLSTMRegressor),
    ("gru", PyTorchGRUClassifier, PyTorchGRURegressor),
    ("temporal_cnn", PyTorchTemporalCNNClassifier, PyTorchTemporalCNNRegressor),
    ("transformer", PyTorchTransformerClassifier, PyTorchTransformerRegressor),
]

FAST_CONFIG = PyTorchConfig(
    n_epochs=5,
    hidden_dim=8,
    n_hidden_layers=1,
    rnn_hidden_dim=8,
    rnn_num_layers=1,
    cnn_channels=4,
    cnn_kernel_size=2,
    transformer_heads=2,
    transformer_layers=1,
    dropout=0.0,
    sequence_length=4,
    use_batch_norm=False,
    random_seed=42,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dataset(n_bars: int = 120):
    candles = make_synthetic_candles(n_bars, seed=11)
    return candles, build_research_dataset(candles, lookback=5, horizon=1)


def _two_class_labels(n: int) -> np.ndarray:
    return np.where(np.arange(n) % 2 == 0, -1, 1).astype(int)


def _three_class_labels(n: int) -> np.ndarray:
    pattern = np.array([-1, 0, 1])
    return pattern[np.arange(n) % 3].astype(int)


def _artifact(model_id: str, label_type: str = "direction") -> ArtifactRecord:
    return ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type=label_type,
        train_start=0,
        train_end=100,
        val_start=101,
        val_end=130,
        test_start=131,
        test_end=150,
        training_timestamp=1_000_000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )


def _fit_classifier(
    clf, dataset, split, labels=None, config=FAST_CONFIG, val=True
):
    X, y = dataset.X, dataset.y_direction
    y = _two_class_labels(len(X)) if labels is None else labels(len(X))
    kwargs = {"config": config}
    if val:
        kwargs.update(X_val=X[split: split + 20], y_val=y[split: split + 20])
    clf.set_feature_names(list(dataset.feature_names))
    clf.fit(X[:split], y[:split], **kwargs)
    return clf, X, y


# ---------------------------------------------------------------------------
# MLP training
# ---------------------------------------------------------------------------


def test_mlp_classifier_training():
    """MLP direction classifier trains and predicts on synthetic data."""
    _candles, dataset = _dataset(120)
    split = int(len(dataset.X) * 0.7)
    clf, X, _y = _fit_classifier(PyTorchDirectionClassifier(), dataset, split)
    assert clf.is_fitted()
    prediction = clf.predict(X[split : split + 1])
    assert prediction is not None
    assert prediction.direction in (-1, 0, 1)
    proba = clf.predict_proba(X[split : split + 1])
    assert proba is not None and proba.shape[-1] == 3
    assert np.allclose(proba.sum(axis=-1), 1.0, atol=1e-6)


def test_mlp_regressor_training():
    """MLP return regressor trains and predicts a finite forward return."""
    _candles, dataset = _dataset(120)
    split = int(len(dataset.X) * 0.7)
    reg, X, _y = _fit_classifier(
        PyTorchReturnRegressor(), dataset, split, labels=lambda n: dataset.y_return
    )
    assert reg.is_fitted()
    value = reg.predict_return(X[split : split + 1])
    assert value is not None and np.isfinite(value)
    prediction = reg.predict(X[split : split + 1])
    assert prediction is not None and prediction.probability == 0.0


# ---------------------------------------------------------------------------
# LSTM / GRU / Temporal CNN / Transformer training
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,classifier_cls,regressor_cls", ARCHITECTURES[1:]
)
def test_sequence_architecture_classifier_training(
    name, classifier_cls, regressor_cls
):
    """Every sequence architecture trains a direction classifier."""
    _candles, dataset = _dataset(120)
    split = int(len(dataset.X) * 0.7)
    clf = classifier_cls()
    clf.set_feature_names(list(dataset.feature_names))
    y = _two_class_labels(len(dataset.X))
    clf.fit(
        dataset.X[:split],
        y[:split],
        FAST_CONFIG,
        X_val=dataset.X[split : split + 20],
        y_val=y[split : split + 20],
    )
    assert clf.is_fitted()
    prediction = clf.predict(dataset.X[split : split + 1])
    assert prediction is not None
    assert prediction.direction in (-1, 0, 1)
    proba = clf.predict_proba(dataset.X[split : split + 1])
    assert proba is not None and proba.shape[-1] == 3
    assert np.allclose(proba.sum(axis=-1), 1.0, atol=1e-6)


@pytest.mark.parametrize(
    "name,classifier_cls,regressor_cls", ARCHITECTURES[1:]
)
def test_sequence_architecture_regressor_training(
    name, classifier_cls, regressor_cls
):
    """Every sequence architecture trains a return regressor."""
    _candles, dataset = _dataset(120)
    split = int(len(dataset.X) * 0.7)
    reg = regressor_cls()
    reg.set_feature_names(list(dataset.feature_names))
    reg.fit(
        dataset.X[:split],
        dataset.y_return[:split],
        FAST_CONFIG,
        X_val=dataset.X[split : split + 20],
        y_val=dataset.y_return[split : split + 20],
    )
    assert reg.is_fitted()
    value = reg.predict_return(dataset.X[split : split + 1])
    assert value is not None and np.isfinite(value)


# ---------------------------------------------------------------------------
# Sequence boundaries and causal information constraints
# ---------------------------------------------------------------------------


def test_sequence_dataset_preserves_indices_and_causality():
    """Sequences preserve decision/outcome bar indices and are causal."""
    candles, dataset = _dataset(80)
    seq = build_sequence_dataset(
        candles, lookback=5, horizon=1, sequence_length=6, instrument="TEST/USD",
        timeframe="1d",
    )
    assert seq.X.ndim == 3
    assert seq.X.shape[1] == 6
    assert seq.X.shape[2] == len(dataset.feature_names)
    assert len(seq.y_direction) == len(seq.decision_bars) == len(seq.outcome_bars)
    assert seq.instrument == "TEST/USD"
    assert seq.timeframe == "1d"
    assert seq.feature_set_version == "6.1.0"
    assert seq.horizon == 1

    # Every outcome bar equals its decision bar plus the horizon.
    assert np.all(seq.outcome_bars == seq.decision_bars + seq.horizon)

    # Features for a sequence ending at row k use only rows <= k (causal):
    # the last feature row of each sequence corresponds to the decision bar.
    row_for_decision = {
        int(d): i for i, d in enumerate(dataset.indices)
    }
    for position, decision_bar in enumerate(seq.decision_bars):
        # The final time step of the sequence is the decision bar's row.
        last_row_features = seq.X[position, -1]
        decision_row = row_for_decision[int(decision_bar)]
        assert np.allclose(last_row_features, dataset.X[decision_row])


def test_sequence_dataset_rejects_too_short():
    """Building sequences with too few rows raises ValueError."""
    _candles, _ = _dataset(100)
    with pytest.raises(ValueError, match="Not enough feature rows"):
        build_sequence_dataset(
            _candles, lookback=5, horizon=1, sequence_length=500
        )


def test_chronological_sequence_split_is_ordered():
    """Sequence split is chronological: train < val < holdout."""
    train_end, val_end = chronological_sequence_split(100)
    assert 0 < train_end < val_end < 100


def test_trainer_holdout_isolation(tmp_path):
    """The trainer records the holdout but never trains or selects on it."""
    _candles, dataset = _dataset(120)
    trainer = PyTorchTrainer(
        ArtifactManager(storage_dir=str(tmp_path)),
        None,
        PyTorchTrainingConfig(),
        FAST_CONFIG,
    )
    summary = trainer.train(
        dataset.X, dataset.y_direction, dataset.y_return
    )
    assert summary["holdout_used_for_training"] is False
    assert summary["holdout_used_for_selection"] is False
    assert summary["split"]["train_end_row"] < summary["split"]["val_end_row"]
    assert summary["split"]["holdout_rows"][1] >= summary["split"]["val_end_row"]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_training_is_reproducible():
    """Two runs with the same seed produce identical models/predictions."""
    import torch

    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)

    def _train():
        torch.manual_seed(42)
        np.random.seed(42)
        clf = PyTorchDirectionClassifier()
        clf.set_feature_names(list(dataset.feature_names))
        clf.fit(
            dataset.X[:split],
            dataset.y_direction[:split],
            FAST_CONFIG,
            X_val=dataset.X[split : split + 15],
            y_val=dataset.y_direction[split : split + 15],
        )
        return clf

    first = _train()
    second = _train()
    for i in range(split, min(split + 10, len(dataset.X))):
        p1 = first.predict(dataset.X[i : i + 1])
        p2 = second.predict(dataset.X[i : i + 1])
        assert p1 is not None and p2 is not None
        assert p1.direction == p2.direction
        assert abs(p1.probability - p2.probability) < 1e-5


# ---------------------------------------------------------------------------
# Early stopping and gradient clipping
# ---------------------------------------------------------------------------


def test_early_stopping_stops_before_max_epochs():
    """Early stopping halts training when validation stops improving."""
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    clf = PyTorchDirectionClassifier()
    clf.set_feature_names(list(dataset.feature_names))
    config = PyTorchConfig(
        n_epochs=100,
        hidden_dim=8,
        early_stopping_patience=2,
        use_batch_norm=False,
        random_seed=42,
        sequence_length=4,
    )
    clf.fit(
        dataset.X[:split],
        dataset.y_direction[:split],
        config,
        X_val=dataset.X[split : split + 15],
        y_val=dataset.y_direction[split : split + 15],
    )
    assert clf.is_fitted()
    assert clf._provenance["epochs_run"] < config.n_epochs


def test_gradient_clipping_trains_without_error():
    """Gradient clipping is accepted and training completes."""
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    clf = PyTorchDirectionClassifier()
    clf.set_feature_names(list(dataset.feature_names))
    config = PyTorchConfig(
        n_epochs=5,
        hidden_dim=8,
        gradient_clip_norm=0.5,
        use_batch_norm=False,
        random_seed=42,
        sequence_length=4,
    )
    clf.fit(dataset.X[:split], dataset.y_direction[:split], config)
    assert clf.is_fitted()


# ---------------------------------------------------------------------------
# Calibration status
# ---------------------------------------------------------------------------


def test_classifier_defaults_to_uncalibrated():
    """A fresh trained classifier reports uncalibrated status."""
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    clf = PyTorchDirectionClassifier()
    clf.set_feature_names(list(dataset.feature_names))
    clf.fit(dataset.X[:split], dataset.y_direction[:split], FAST_CONFIG)
    assert clf.calibration_status == "uncalibrated"
    assert clf.probability_calibrated is False


def test_regressor_has_no_calibration():
    """Regressors are not calibrable and report no probability."""
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    reg = PyTorchReturnRegressor()
    reg.set_feature_names(list(dataset.feature_names))
    reg.fit(dataset.X[:split], dataset.y_return[:split], FAST_CONFIG)
    assert reg.probability_applicable is False
    assert reg.predict_proba(X=dataset.X[split : split + 1]) is None


# ---------------------------------------------------------------------------
# Safe serialization
# ---------------------------------------------------------------------------


def test_serialization_roundtrip_and_equivalence(tmp_path):
    """Saved weights restore in a fresh instance with identical predictions."""
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    clf = PyTorchDirectionClassifier()
    clf.set_feature_names(list(dataset.feature_names))
    clf.fit(
        dataset.X[:split],
        dataset.y_direction[:split],
        FAST_CONFIG,
        X_val=dataset.X[split : split + 15],
        y_val=dataset.y_direction[split : split + 15],
    )

    artifact = _artifact("pt_mlp_clf", label_type="direction")
    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_classifier_binary(clf, artifact, manager)
    assert artifact.artifact_path.endswith(".pt")
    assert artifact.checksum

    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is True and error is None

    # Fresh instance: rebuild the network and load state_dict.

    from atlas.ml.pytorch.models.mlp import _MLPNetwork

    n_outputs = len(clf.class_position_to_label)
    network = _MLPNetwork(
        FAST_CONFIG, dataset.X.shape[1], n_outputs=n_outputs
    )
    state, error = load_network_weights_for_artifact(
        artifact, model_type="classifier"
    )
    assert error is None
    network.load_state_dict(state)
    restored = PyTorchDirectionClassifier.load(
        artifact, network=network
    )
    assert restored is not None and restored.is_fitted()

    for i in range(split, min(split + 8, len(dataset.X))):
        before = clf.predict(dataset.X[i : i + 1])
        after = restored.predict(dataset.X[i : i + 1])
        assert before is not None and after is not None
        assert before.direction == after.direction
        assert abs(before.probability - after.probability) < 1e-5


def test_no_pickle_or_joblib_weights_path(tmp_path):
    """Pickle/joblib weight paths are refused."""
    artifact = _artifact("pt_bad", label_type="direction")
    artifact = replace(artifact, artifact_path=str(tmp_path / "model.pkl"))
    with pytest.raises(ValueError, match="unsafe suffix"):
        load_network_weights_for_artifact(artifact, model_type="classifier")


# ---------------------------------------------------------------------------
# Feature-schema validation
# ---------------------------------------------------------------------------


def test_feature_schema_validation():
    """Wrong feature count and 1-D input are rejected."""
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    clf = PyTorchDirectionClassifier()
    clf.set_feature_names(list(dataset.feature_names))
    clf.fit(dataset.X[:split], dataset.y_direction[:split], FAST_CONFIG)

    with pytest.raises(ValueError, match="features"):
        clf.predict(dataset.X[:1, :-1])
    single_dim = np.zeros(dataset.X.shape[1])
    with pytest.raises(ValueError, match="2-dimensional"):
        clf.predict(single_dim)


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------


def test_pytorch_imports_without_torch():
    """The PyTorch package imports without torch installed."""
    script = (
        "import sys; sys.modules['torch'] = None; "
        "import atlas.ml.pytorch; import atlas.ml.pytorch.models.mlp; "
        "import atlas.ml.pytorch.serialization, atlas.ml.pytorch.trainer; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


# ---------------------------------------------------------------------------
# Safety invariants
# ---------------------------------------------------------------------------


def test_pytorch_models_have_no_execution_surface():
    """Neural models expose no trade, order or promotion surface."""
    for model in (PyTorchDirectionClassifier(), PyTorchReturnRegressor()):
        for name in (
            "execute_trade",
            "create_order",
            "place_order",
            "modify_account",
            "set_live_mode",
            "bypass_riskgate",
            "promote",
        ):
            assert not hasattr(model, name)

    trainer = PyTorchTrainer(None, None)
    for name in ("execute_trade", "create_order", "place_order", "promote"):
        assert not hasattr(trainer, name)


def test_predictions_respect_chronology():
    """Features for a decision bar depend only on candles up to that bar.

    Rebuilding from a prefix of the series must not alter features for the
    overlapping decision bars.
    """
    _candles, dataset = _dataset(100)
    split = int(len(dataset.X) * 0.7)
    clf = PyTorchDirectionClassifier()
    clf.set_feature_names(list(dataset.feature_names))
    clf.fit(dataset.X[:split], dataset.y_direction[:split], FAST_CONFIG)

    prefix_dataset = build_research_dataset(
        _candles[:60], lookback=5, horizon=1
    )
    full_by_index = {
        int(idx): row for idx, row in zip(dataset.indices, dataset.X)
    }
    for idx, row in zip(prefix_dataset.indices, prefix_dataset.X):
        assert np.allclose(row, full_by_index[int(idx)])
