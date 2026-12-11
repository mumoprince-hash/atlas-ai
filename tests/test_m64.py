"""M6.4 LightGBM integration tests.

Dedicated tests for the LightGBM milestone:

* binary, three-class and missing-neutral direction classification,
* regression and feature-schema validation,
* chronological splitting, leakage prevention, validation-only early stopping
  and holdout isolation,
* native LightGBM persistence, fresh-instance reload and prediction
  equivalence,
* checksum/corruption/schema/format rejection,
* registry and CLI integration,
* optional-dependency behaviour,
* comparison fairness and probability semantics,
* paper-only safety invariants.

All data is deterministic synthetic data; no market downloads are required.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.lightgbm.baseline import (
    STRATEGY_FAMILIES,
    build_research_dataset,
    chronological_split,
    cost_aware_metrics,
    make_synthetic_candles,
    run_comparison,
)
from atlas.ml.lightgbm.classifier import LightGBMDirectionClassifier
from atlas.ml.lightgbm.config import LightGBMConfig, LightGBMTrainingConfig
from atlas.ml.lightgbm.evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor
from atlas.ml.lightgbm.serialization import (
    MODEL_FORMAT_VERSION,
    load_classifier_binary,
    load_regressor_binary,
    save_classifier_binary,
    save_regressor_binary,
    verify_artifact_integrity,
)
from atlas.ml.lightgbm.trainer import LightGBMTrainer
from atlas.ml.registry import ModelRegistry

FAST_CONFIG = LightGBMConfig(n_estimators=15, num_leaves=7, max_depth=3, random_state=42)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dataset(n_bars: int = 160):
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


def _trained_classifier(tmp_path, labels=None, model_id: str = "lgb_clf"):
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    y = _two_class_labels(len(dataset.X)) if labels is None else labels(len(dataset.X))
    classifier = LightGBMDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(dataset.X[:split], y[:split], FAST_CONFIG)
    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_classifier_binary(classifier, _artifact(model_id), manager)
    return classifier, artifact, manager, dataset


def _trained_regressor(tmp_path, model_id: str = "lgb_reg"):
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    regressor = LightGBMReturnRegressor()
    regressor.set_feature_names(list(dataset.feature_names))
    regressor.fit(dataset.X[:split], dataset.y_return[:split], FAST_CONFIG)
    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_regressor_binary(
        regressor, _artifact(model_id, label_type="returns"), manager
    )
    return regressor, artifact, manager, dataset


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_binary_classification():
    """Two present classes train with the binary objective."""
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    y = _two_class_labels(len(dataset.X))
    classifier = LightGBMDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(dataset.X[:split], y[:split], FAST_CONFIG)

    assert classifier.is_fitted()
    assert classifier._n_classes == 2
    assert classifier.class_index_to_label == {0: -1, 1: 1}
    assert "binary" in classifier._provenance["objective"]

    prediction = classifier.predict(dataset.X[split : split + 1])
    assert prediction is not None
    assert prediction.direction in (-1, 0, 1)
    proba = classifier.predict_proba(dataset.X[split : split + 1])
    assert proba is not None
    assert proba.shape == (3,)
    assert proba.sum() == pytest.approx(1.0, abs=1e-9)
    # Neutral was absent from training, so its probability is exactly zero.
    assert proba[1] == 0.0


def test_three_class_classification():
    """Three present classes train with the multiclass objective."""
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    y = _three_class_labels(len(dataset.X))
    classifier = LightGBMDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(dataset.X[:split], y[:split], FAST_CONFIG)

    assert classifier._n_classes == 3
    assert classifier.class_index_to_label == {0: -1, 1: 0, 2: 1}
    assert classifier._provenance["objective"] == "multiclass"
    proba = classifier.predict_proba(dataset.X[split : split + 1])
    assert proba is not None
    assert proba.shape == (3,)
    assert np.all(proba >= 0.0)
    assert proba.sum() == pytest.approx(1.0, abs=1e-9)


def test_missing_neutral_class_is_encoded_and_restored(tmp_path):
    """A dataset without neutral survives reload with the same encoding."""
    classifier, artifact, _manager, dataset = _trained_classifier(tmp_path)
    assert 0 not in classifier.classification_classes
    assert classifier.class_index_to_label == {0: -1, 1: 1}

    loaded = load_classifier_binary(artifact)
    assert loaded is not None
    assert loaded.class_index_to_label == classifier.class_index_to_label
    assert loaded.classification_classes == classifier.classification_classes
    before = classifier.predict_proba(dataset.X[:1])
    after = loaded.predict_proba(dataset.X[:1])
    assert np.allclose(before, after, atol=1e-12)
    assert after[1] == 0.0


def test_feature_schema_validation():
    """Wrong feature count and wrong feature-name count are rejected."""
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    y = _two_class_labels(len(dataset.X))
    classifier = LightGBMDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(dataset.X[:split], y[:split], FAST_CONFIG)

    with pytest.raises(ValueError, match="features"):
        classifier.predict(dataset.X[:1, :-1])
    with pytest.raises(ValueError, match="Feature schema"):
        classifier.set_feature_names(["only-one"])

    single_dim = np.zeros(dataset.X.shape[1])
    with pytest.raises(ValueError, match="2-dimensional"):
        classifier.predict(single_dim)


def test_unsupported_labels_rejected():
    """Direction labels outside -1/0/1 are rejected."""
    _candles, dataset = _dataset()
    y = np.full(len(dataset.X), 2)
    y[0] = 1
    classifier = LightGBMDirectionClassifier()
    with pytest.raises(ValueError, match="unsupported"):
        classifier.fit(dataset.X, y, FAST_CONFIG)


def test_single_class_training_rejected():
    """Training requires at least two classes."""
    _candles, dataset = _dataset()
    classifier = LightGBMDirectionClassifier()
    with pytest.raises(ValueError, match="at least 2 classes"):
        classifier.fit(dataset.X, np.ones(len(dataset.X), dtype=int), FAST_CONFIG)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_regression(tmp_path):
    """Regression trains and predicts a finite forward-return estimate."""
    regressor, _artifact_record, _manager, dataset = _trained_regressor(tmp_path)
    split = int(len(dataset.X) * 0.7)
    assert regressor.is_fitted()
    assert regressor.objective == "regression"
    prediction = regressor.predict(dataset.X[split : split + 1])
    assert prediction is not None
    assert np.isfinite(prediction.diagnostics["lightgbm_predicted_return"])
    value = regressor.predict_return(dataset.X[split : split + 1])
    assert value is not None and np.isfinite(value)
    assert prediction.probability == 0.0


def test_regression_rejects_single_target_value():
    """Regression rejects targets with no variation."""
    _candles, dataset = _dataset()
    regressor = LightGBMReturnRegressor()
    with pytest.raises(ValueError, match="varied return targets"):
        regressor.fit(dataset.X, np.zeros(len(dataset.X)), FAST_CONFIG)


# ---------------------------------------------------------------------------
# Splitting, leakage and holdout
# ---------------------------------------------------------------------------


def test_chronological_split_boundaries():
    """Train rows always precede validation rows, which precede the holdout."""
    train_end, val_end = chronological_split(200)
    assert 0 < train_end < val_end < 200
    assert train_end == int(200 * 0.70)
    assert val_end == train_end + int(200 * 0.15)

    with pytest.raises(ValueError):
        chronological_split(20)


def test_research_features_use_no_future_bars():
    """Features for a row are unchanged when future bars are removed."""
    candles, dataset = _dataset(150)
    truncated = candles[:-3]
    truncated_dataset = build_research_dataset(truncated, lookback=5, horizon=1)
    common = min(len(dataset.indices), len(truncated_dataset.indices))
    for i in range(common):
        assert dataset.indices[i] == truncated_dataset.indices[i]
        assert np.allclose(dataset.X[i], truncated_dataset.X[i], atol=1e-12)


def test_validation_only_early_stopping():
    """Early stopping uses validation data and never the final holdout."""
    _candles, dataset = _dataset()
    train_end, val_end = chronological_split(len(dataset.X))
    y = _two_class_labels(len(dataset.X))
    classifier = LightGBMDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        dataset.X[:train_end],
        y[:train_end],
        LightGBMConfig(n_estimators=40, num_leaves=7, max_depth=3, random_state=1),
        X_val=dataset.X[train_end:val_end],
        y_val=y[train_end:val_end],
    )
    assert classifier._provenance["validation_used_for_early_stopping"] is True


def test_training_rejects_unknown_validation_labels():
    """Validation labels outside the training encoding are rejected."""
    _candles, dataset = _dataset()
    train_end, val_end = chronological_split(len(dataset.X))
    y = _two_class_labels(len(dataset.X))
    bad_val = y[train_end:val_end].copy()
    bad_val[:3] = 0
    classifier = LightGBMDirectionClassifier()
    with pytest.raises(ValueError, match="not present in training"):
        classifier.fit(
            dataset.X[:train_end],
            y[:train_end],
            FAST_CONFIG,
            X_val=dataset.X[train_end:val_end],
            y_val=bad_val,
        )


def test_trainer_uses_training_window_and_isolates_holdout(tmp_path):
    """The trainer fits on training rows only and never touches the holdout."""
    candles, dataset = _dataset(200)
    y = _two_class_labels(len(dataset.X))
    manager = ArtifactManager(storage_dir=str(tmp_path))
    registry = ModelRegistry(artifact_manager=manager)
    trainer = LightGBMTrainer(
        manager,
        registry,
        LightGBMTrainingConfig(label_horizon=1, random_seed=7),
        LightGBMConfig(n_estimators=15, num_leaves=7, max_depth=3, random_state=7),
    )
    summary = trainer.train(candles, dataset.X, y, dataset.y_return)

    assert summary["model_family"] == "lightgbm"
    assert summary["holdout_used_for_training"] is False
    assert summary["holdout_used_for_selection"] is False
    assert summary["split"]["train_end_row"] < summary["split"]["val_end_row"]
    assert summary["split"]["holdout_rows"][0] >= summary["split"]["val_end_row"]
    assert summary["classifier"]["fitted"] is True
    assert summary["regressor"]["fitted"] is True
    assert summary["provenance"]["candle_series_hash"]
    assert summary["provenance"]["training_provenance"] is not None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_native_lightgbm_file_not_pickle(tmp_path):
    """The saved model is a native LightGBM text model, not a pickle."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    assert artifact.artifact_path is not None
    assert artifact.artifact_path.endswith(".txt")
    with open(artifact.artifact_path, "rb") as handle:
        head = handle.read(400)
    assert b"tree" in head or b"version" in head
    assert not head.startswith(b"\x80")  # not a pickle stream


def test_metadata_sidecar_written_separately(tmp_path):
    """Metadata is stored separately from the model binary."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    sidecar = tmp_path / "models" / "lgb_clf.metadata.json"
    assert sidecar.exists()
    assert artifact.artifact_path.endswith("lgb_clf.txt")
    assert str(sidecar) != artifact.artifact_path


def test_classifier_reload_prediction_equivalence(tmp_path):
    """A fresh manager and genuinely new model instance reproduce predictions."""
    classifier, artifact, _manager, dataset = _trained_classifier(tmp_path)
    split = int(len(dataset.X) * 0.7)
    rows = range(split, len(dataset.X))
    before = [classifier.predict(dataset.X[i : i + 1]) for i in rows]
    before_proba = [classifier.predict_proba(dataset.X[i : i + 1]) for i in rows]
    del classifier

    fresh_manager = ArtifactManager(storage_dir=str(tmp_path))
    reloaded_artifact = fresh_manager.get("lgb_clf")
    assert reloaded_artifact is not None
    assert reloaded_artifact.checksum == artifact.checksum

    loaded = load_classifier_binary(reloaded_artifact)
    assert loaded is not None and loaded.is_fitted()
    after = [loaded.predict(dataset.X[i : i + 1]) for i in rows]
    after_proba = [loaded.predict_proba(dataset.X[i : i + 1]) for i in rows]

    for old, new in zip(before, after, strict=True):
        assert old is not None and new is not None
        assert old.direction == new.direction
        assert abs(old.probability - new.probability) < 1e-12
    for old, new in zip(before_proba, after_proba, strict=True):
        assert np.allclose(old, new, atol=1e-12)


def test_regressor_reload_prediction_equivalence(tmp_path):
    """Regressor predictions are identical after a fresh-instance reload."""
    regressor, _artifact_record, _manager, dataset = _trained_regressor(tmp_path)
    split = int(len(dataset.X) * 0.7)
    rows = range(split, len(dataset.X))
    before = [regressor.predict_return(dataset.X[i : i + 1]) for i in rows]
    del regressor

    loaded = load_regressor_binary(
        ArtifactManager(storage_dir=str(tmp_path)).get("lgb_reg")
    )
    assert loaded is not None
    after = [loaded.predict_return(dataset.X[i : i + 1]) for i in rows]
    for old, new in zip(before, after, strict=True):
        assert old is not None and new is not None
        assert abs(old - new) < 1e-12


def test_provenance_and_identity_preserved(tmp_path):
    """Checksum, feature schema, config and identity survive reload."""
    _classifier, artifact, _manager, dataset = _trained_classifier(tmp_path)
    loaded = load_classifier_binary(artifact)
    assert loaded is not None

    extra = artifact.extra_metadata
    assert extra["model_family"] == "lightgbm"
    assert extra["model_format_version"] == MODEL_FORMAT_VERSION
    assert extra["model_type"] == "classifier"
    assert extra["probability_calibrated"] is False
    assert extra["n_features"] == dataset.X.shape[1]
    assert extra["feature_names"] == list(dataset.feature_names)
    assert extra["config"]["n_estimators"] == 15
    assert extra["lightgbm_version"]

    assert loaded.feature_set_version == artifact.feature_set_version
    assert loaded.horizon_bars == artifact.horizon_bars
    assert loaded.label_type == artifact.label_type
    assert list(loaded.feature_names) == list(dataset.feature_names)
    assert loaded._config is not None and loaded._config.n_estimators == 15
    assert loaded._provenance["n_features"] == dataset.X.shape[1]


def test_checksum_matches_sha256(tmp_path):
    """The recorded checksum is the SHA-256 of the saved binary."""
    import hashlib

    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    with open(artifact.artifact_path, "rb") as handle:
        expected = hashlib.sha256(handle.read()).hexdigest()
    assert artifact.checksum == expected
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is True and error is None


def test_corrupted_binary_rejected(tmp_path):
    """A corrupted binary fails the checksum and is not loaded."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    with open(artifact.artifact_path, "wb") as handle:
        handle.write(b"not a lightgbm model")
    assert load_classifier_binary(artifact) is None
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is False
    assert error is not None and "checksum" in error.lower()


def test_missing_binary_rejected(tmp_path):
    """A missing binary is rejected with a clear integrity error."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    os.remove(artifact.artifact_path)
    assert load_classifier_binary(artifact) is None
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is False
    assert error is not None and "not found" in error.lower()


def test_wrong_model_type_and_family_rejected(tmp_path):
    """Classifiers cannot load as regressors and other families are rejected."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    assert load_regressor_binary(artifact) is None

    extra = dict(artifact.extra_metadata)
    extra["model_family"] = "xgboost"
    foreign = replace(artifact, extra_metadata=extra)
    assert load_classifier_binary(foreign) is None


def test_incompatible_feature_schema_rejected(tmp_path):
    """An artifact trained on another feature schema is not loaded."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    assert load_classifier_binary(
        artifact, expected_feature_set_version="6.1.0"
    ) is not None
    assert load_classifier_binary(
        artifact, expected_feature_set_version="9.9.9"
    ) is None


def test_incompatible_format_version_rejected(tmp_path):
    """Artifacts from an unsupported model-format version are rejected."""
    _classifier, artifact, _manager, _unused = _trained_classifier(tmp_path)
    extra = dict(artifact.extra_metadata)
    extra["model_format_version"] = "999"
    assert load_classifier_binary(replace(artifact, extra_metadata=extra)) is None


def test_pickle_artifact_path_rejected(tmp_path):
    """Pickle/joblib artifacts are refused outright."""
    artifact = replace(_artifact("pickle_model"), artifact_path=str(tmp_path / "m.pkl"))
    with pytest.raises(ValueError, match="unsafe suffix"):
        load_classifier_binary(artifact)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_classification_metrics_include_required_values():
    """Accuracy, balanced accuracy, P/R/F1, log loss, Brier and confusion matrix."""
    y_true = np.array([-1, -1, 0, 1, 1])
    y_pred = np.array([-1, 1, 0, 1, 0])
    proba = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.2, 0.3, 0.5],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
            [0.3, 0.4, 0.3],
        ]
    )
    metrics = compute_classification_metrics(y_true, y_pred, y_proba=proba)
    for key in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "log_loss",
        "brier_score",
        "confusion_matrix",
    ):
        assert key in metrics
    assert np.array(metrics["confusion_matrix"]).shape == (3, 3)
    assert 0.0 <= metrics["log_loss"]
    assert 0.0 <= metrics["brier_score"] <= 2.0
    assert metrics["probability_calibrated"] == 0.0


def test_regression_metrics_include_required_values():
    """MAE, RMSE, R-squared and directional accuracy are computed."""
    y_true = np.array([0.01, -0.02, 0.03, -0.01])
    y_pred = np.array([0.02, -0.01, -0.02, -0.01])
    metrics = compute_regression_metrics(y_true, y_pred)
    for key in ("mae", "rmse", "r_squared", "directional_accuracy"):
        assert key in metrics
    assert metrics["directional_accuracy"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def test_comparison_is_fair_and_separated():
    """All participants share the same rows, costs and split boundaries."""
    report = run_comparison(n_bars=150, seed=5)
    assumptions = report["assumptions"]

    assert set(STRATEGY_FAMILIES).issubset(report["cost_aware"].keys())
    assert {"lightgbm", "xgboost"}.issubset(report["cost_aware"].keys())
    assert assumptions["holdout_used_for_selection"] == 0.0
    assert assumptions["future_information_in_features"] == 0.0
    assert assumptions["xgboost_included"] is True

    n_eval = int(assumptions["evaluation_rows"])
    for metrics in report["cost_aware"].values():
        assert int(metrics["n_evaluation_bars"]) == n_eval
        assert metrics["transaction_cost_pct"] == assumptions["transaction_cost_pct"]
        assert metrics["horizon_bars"] == assumptions["label_horizon_bars"]

    # Classification and regression targets are reported separately.
    assert "accuracy" in report["classification"]["lightgbm"]
    assert "accuracy" in report["classification"]["xgboost"]
    assert "rmse" in report["regression"]["lightgbm"]
    assert "rmse" in report["regression"]["xgboost"]
    assert "accuracy" not in report["regression"]["lightgbm"]

    assert report["classification"]["lightgbm"]["probability_calibrated"] == 0.0


def test_comparison_is_reproducible():
    """Two runs with the same seed produce identical measurements."""
    first = run_comparison(n_bars=140, seed=9)
    second = run_comparison(n_bars=140, seed=9)
    assert first["cost_aware"] == second["cost_aware"]
    assert first["classification"]["lightgbm"] == second["classification"]["lightgbm"]
    assert first["regression"]["lightgbm"] == second["regression"]["lightgbm"]


def test_cost_aware_metrics_direction_semantics():
    """Directional accuracy compares predicted direction with realised sign."""
    realized = np.array([0.01, -0.02, 0.03, -0.01])
    good = cost_aware_metrics(realized, np.array([1, -1, 1, 0]), transaction_cost_pct=0.0)
    bad = cost_aware_metrics(realized, np.array([-1, 1, -1, 0]), transaction_cost_pct=0.0)
    assert good["directional_accuracy"] == 1.0
    assert bad["directional_accuracy"] == 0.0
    assert good["mean_net_return"] > bad["mean_net_return"]


# ---------------------------------------------------------------------------
# CLI and optional dependency
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, argv):
    from atlas.cli import main

    monkeypatch.setattr(sys, "argv", ["atlas", *argv])
    try:
        return main()
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2


def test_cli_command_discovery(capsys, monkeypatch):
    """Every documented M6.4 command is discoverable through the CLI."""
    code = _run_cli(monkeypatch, ["ml", "lightgbm", "--help"])
    output = capsys.readouterr().out
    assert code == 0
    for command in ("info", "train", "evaluate", "predict", "compare", "inspect"):
        assert command in output


def test_cli_rejects_invalid_arguments(monkeypatch, capsys):
    """Training, comparison and prediction validate numeric arguments."""
    assert _run_cli(
        monkeypatch, ["ml", "lightgbm", "train", "classifier", "--bars", "5"]
    ) == 2
    assert "at least 60" in capsys.readouterr().err

    assert _run_cli(
        monkeypatch, ["ml", "lightgbm", "compare", "--bars", "10"]
    ) == 2
    assert "at least 60" in capsys.readouterr().err

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "predict", "missing", "--bars", "0",
         "--storage-dir", "does-not-exist"],
    ) == 2


def test_cli_unknown_model_id(monkeypatch, capsys, tmp_path):
    """Unknown model IDs produce a clear error and exit code 2."""
    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "inspect", "nope", "--storage-dir", str(tmp_path)],
    ) == 2
    err = capsys.readouterr().err
    assert "no model artifact" in err
    assert "ml lightgbm train" in err


def test_cli_info(monkeypatch, capsys):
    """`info` reports the LightGBM version and uncalibrated semantics."""
    assert _run_cli(monkeypatch, ["ml", "lightgbm", "info"]) == 0
    output = capsys.readouterr().out
    assert "LightGBM version:" in output
    assert "uncalibrated" in output


def test_cli_full_workflow(monkeypatch, capsys, tmp_path):
    """train -> predict -> evaluate -> inspect -> compare works end to end."""
    storage = str(tmp_path)
    assert _run_cli(
        monkeypatch,
        [
            "ml", "lightgbm", "train", "classifier", "TEST/USD",
            "--bars", "140", "--n-estimators", "15", "--num-leaves", "7",
            "--max-depth", "3", "--seed", "42", "--storage-dir", storage,
        ],
    ) == 0
    train_output = capsys.readouterr().out
    assert "Model ID:" in train_output
    assert "Checksum:" in train_output
    assert "Feature names:" in train_output

    model_id = "lgb_classifier_TEST_USD_1d_42"

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "predict", model_id, "--bars", "3",
         "--storage-dir", storage],
    ) == 0
    predict_output = capsys.readouterr().out
    assert "raw_probability=" in predict_output
    assert "uncalibrated" in predict_output
    assert "no orders were created" in predict_output

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "evaluate", model_id, "--storage-dir", storage],
    ) == 0
    evaluate_output = capsys.readouterr().out
    assert "CLASSIFICATION METRICS" in evaluate_output
    assert "COST-AWARE RESEARCH METRICS" in evaluate_output
    assert "log_loss" in evaluate_output
    assert "confusion_matrix" in evaluate_output

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "inspect", model_id, "--storage-dir", storage],
    ) == 0
    inspect_output = capsys.readouterr().out
    assert "Checksum (SHA-256):" in inspect_output
    assert "LightGBM version:" in inspect_output
    assert "Model format version:" in inspect_output

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "compare", "--bars", "120", "--seed", "3"],
    ) == 0
    compare_output = capsys.readouterr().out
    assert "CLASSIFICATION METRICS" in compare_output
    assert "REGRESSION METRICS" in compare_output
    assert "COST-AWARE RESEARCH METRICS" in compare_output
    for family in STRATEGY_FAMILIES:
        assert family in compare_output


def test_cli_regressor_workflow(monkeypatch, capsys, tmp_path):
    """The regressor path produces a return estimate and no probability."""
    storage = str(tmp_path)
    assert _run_cli(
        monkeypatch,
        [
            "ml", "lightgbm", "train", "regressor", "TEST/USD",
            "--bars", "140", "--n-estimators", "15", "--num-leaves", "7",
            "--max-depth", "3", "--storage-dir", storage,
        ],
    ) == 0
    model_id = "lgb_regressor_TEST_USD_1d_42"

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "predict", model_id, "--bars", "2",
         "--storage-dir", storage],
    ) == 0
    output = capsys.readouterr().out
    assert "predicted_return=" in output
    assert "probability=not applicable" in output

    assert _run_cli(
        monkeypatch,
        ["ml", "lightgbm", "evaluate", model_id, "--storage-dir", storage],
    ) == 0
    output = capsys.readouterr().out
    assert "REGRESSION METRICS" in output
    assert "r_squared" in output
    assert "directional_accuracy" in output


def test_cli_register_transitions_registry(monkeypatch, capsys, tmp_path):
    """`--register` is opt-in and produces a REGISTERED artifact."""
    storage = str(tmp_path)
    assert _run_cli(
        monkeypatch,
        [
            "ml", "lightgbm", "train", "classifier", "TEST/USD",
            "--bars", "120", "--n-estimators", "10", "--num-leaves", "7",
            "--max-depth", "3", "--register", "--storage-dir", storage,
        ],
    ) == 0
    output = capsys.readouterr().out
    assert "Status: REGISTERED" in output
    assert "Research eligible: True" in output

    manager = ArtifactManager(storage_dir=storage)
    artifact = manager.get("lgb_classifier_TEST_USD_1d_42")
    assert artifact is not None and artifact.status == "REGISTERED"


def test_cli_optional_dependency_message(monkeypatch, capsys):
    """LightGBM commands explain how to install the optional dependency."""
    real_import = __import__

    def _blocked_import(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked_import)
    assert _run_cli(monkeypatch, ["ml", "lightgbm", "info"]) == 2
    assert "pip install" in capsys.readouterr().err


def test_core_imports_without_lightgbm():
    """ATLAS core and the LightGBM package import without LightGBM installed."""
    script = (
        "import sys; sys.modules['lightgbm'] = None; "
        "import atlas; import atlas.ml; import atlas.ml.lightgbm; "
        "import atlas.ml.lightgbm.classifier, atlas.ml.lightgbm.serialization, "
        "atlas.ml.lightgbm.trainer; import atlas.cli; print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


# ---------------------------------------------------------------------------
# Probability semantics and safety
# ---------------------------------------------------------------------------


def test_raw_probability_is_labelled_uncalibrated(tmp_path):
    """The classifier reports raw, explicitly uncalibrated probabilities."""
    classifier, _artifact_record, _manager, dataset = _trained_classifier(tmp_path)
    prediction = classifier.predict(dataset.X[:1])
    assert prediction is not None
    assert prediction.diagnostics["probability_calibrated"] == 0.0
    assert prediction.diagnostics["lightgbm_probability"] == pytest.approx(
        prediction.probability
    )
    assert "uncalibrated" in prediction.rationale.lower()
    assert classifier.calibration_status == "uncalibrated"
    assert classifier.probability_calibrated is False


def test_regressor_never_fabricates_probability(tmp_path):
    """Regression output carries no confidence value dressed up as probability."""
    regressor, _artifact_record, _manager, dataset = _trained_regressor(tmp_path)
    prediction = regressor.predict(dataset.X[:1])
    assert prediction is not None
    assert prediction.probability == 0.0
    assert prediction.diagnostics["probability_applicable"] == 0.0
    assert "not a probability" in prediction.rationale.lower()


def test_regression_does_not_accept_classification_objective():
    """A classification objective is rejected by the regressor."""
    _candles, dataset = _dataset()
    regressor = LightGBMReturnRegressor()
    bad_config = LightGBMConfig(objective="binary")
    with pytest.raises(ValueError, match="Unsupported regression objective"):
        regressor.fit(dataset.X, dataset.y_return, bad_config)


def test_abstention_never_fabricates_prediction():
    """Invalid features cause abstention, never fabricated values."""
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    y = _two_class_labels(len(dataset.X))
    classifier = LightGBMDirectionClassifier()
    classifier.fit(dataset.X[:split], y[:split], FAST_CONFIG)
    bad = np.full((1, dataset.X.shape[1]), np.nan)
    assert classifier.predict(bad) is None
    assert classifier.predict_proba(bad) is None

    regressor = LightGBMReturnRegressor()
    regressor.fit(dataset.X[:split], dataset.y_return[:split], FAST_CONFIG)
    assert regressor.predict(bad) is None
    assert regressor.predict_return(bad) is None


def test_both_model_families_remain_independent():
    """The LightGBM model family does not import XGBoost at module load."""
    script = (
        "import sys; sys.modules['xgboost'] = None; "
        "import atlas.ml.lightgbm, atlas.ml.lightgbm.classifier, "
        "atlas.ml.lightgbm.regressor, atlas.ml.lightgbm.serialization; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_no_live_trading_surface():
    """Models expose no broker, order or live-mode surface."""
    models = (LightGBMDirectionClassifier(), LightGBMReturnRegressor())
    forbidden = (
        "execute_trade",
        "create_order",
        "place_order",
        "modify_account",
        "set_live_mode",
        "bypass_riskgate",
        "promote",
    )
    for model in models:
        for name in forbidden:
            assert not hasattr(model, name)


def test_cli_exposes_no_live_command():
    """The ML CLI has no live-trading command."""
    from atlas.cli import build_parser

    with pytest.raises(SystemExit):
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            build_parser().parse_args(["ml", "lightgbm", "live"])
