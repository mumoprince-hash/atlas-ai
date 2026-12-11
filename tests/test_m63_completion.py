"""M6.3 completion gate tests.

Dedicated tests for the requirements that were outstanding at the M6.3 audit:

* real XGBoost model binary persistence and restart reload,
* checksum / schema / format-version / corruption rejection,
* functional CLI commands,
* the reproducible comparison against all six strategy families,
* uncalibrated probability semantics and paper-only safety invariants.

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
from atlas.ml.xgboost.baseline import (
    STRATEGY_FAMILIES,
    build_research_dataset,
    cost_aware_metrics,
    make_synthetic_candles,
    run_synthetic_comparison,
)
from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
from atlas.ml.xgboost.config import XGBoostConfig
from atlas.ml.xgboost.evaluation import compare_with_strategies
from atlas.ml.xgboost.regressor import XGBoostReturnRegressor
from atlas.ml.xgboost.serialization import (
    MODEL_FORMAT_VERSION,
    load_classifier_binary,
    load_regressor_binary,
    save_classifier_binary,
    save_regressor_binary,
    verify_artifact_integrity,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dataset(n_bars: int = 200):
    candles = make_synthetic_candles(n_bars, seed=11)
    return candles, build_research_dataset(candles, lookback=5, horizon=1)


def _artifact(model_id: str, label_type: str = "direction") -> ArtifactRecord:
    return ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type=label_type,
        train_start=0,
        train_end=120,
        val_start=121,
        val_end=160,
        test_start=161,
        test_end=190,
        training_timestamp=1_000_000.0,
        random_seed=42,
        status="TRAINED",
        metrics={},
        extra_metadata={},
        artifact_path=None,
        checksum=None,
    )


def _trained_classifier(tmp_path):
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    classifier = XGBoostDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        dataset.X[:split],
        dataset.y_direction[:split],
        XGBoostConfig(n_estimators=25, max_depth=3, random_state=42),
    )
    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_classifier_binary(
        classifier, _artifact("clf_restart"), manager
    )
    return classifier, artifact, manager, dataset


def _trained_regressor(tmp_path):
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    regressor = XGBoostReturnRegressor()
    regressor.set_feature_names(list(dataset.feature_names))
    regressor.fit(
        dataset.X[:split],
        dataset.y_return[:split],
        XGBoostConfig(n_estimators=25, max_depth=3, random_state=42),
    )
    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_regressor_binary(
        regressor, _artifact("reg_restart", label_type="returns"), manager
    )
    return regressor, artifact, manager, dataset


# ---------------------------------------------------------------------------
# Real model persistence: restart tests
# ---------------------------------------------------------------------------


def test_classifier_restart_predictions_match(tmp_path):
    """Train, save, discard, reload: classifier predictions are identical."""
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    classifier = XGBoostDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        dataset.X[:split],
        dataset.y_direction[:split],
        XGBoostConfig(n_estimators=25, max_depth=3, random_state=42),
    )

    eval_rows = range(split, len(dataset.X))
    before = [
        classifier.predict(dataset.X[i : i + 1]) for i in eval_rows
    ]
    before_proba = [
        classifier.predict_proba(dataset.X[i : i + 1]) for i in eval_rows
    ]

    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_classifier_binary(
        classifier, _artifact("clf_restart"), manager
    )

    # Discard the original object and rebuild from disk in a fresh manager.
    del classifier
    fresh_manager = ArtifactManager(storage_dir=str(tmp_path))
    reloaded_artifact = fresh_manager.get("clf_restart")
    assert reloaded_artifact is not None
    assert reloaded_artifact.checksum == artifact.checksum

    loaded = load_classifier_binary(reloaded_artifact)
    assert loaded is not None
    assert loaded.is_fitted()

    after = [loaded.predict(dataset.X[i : i + 1]) for i in eval_rows]
    after_proba = [
        loaded.predict_proba(dataset.X[i : i + 1]) for i in eval_rows
    ]

    for old, new in zip(before, after, strict=True):
        assert old is not None and new is not None
        assert old.direction == new.direction
        assert abs(old.probability - new.probability) < 1e-9
    for old, new in zip(before_proba, after_proba, strict=True):
        assert np.allclose(old, new, atol=1e-9)


def test_regressor_restart_predictions_match(tmp_path):
    """Train, save, discard, reload: regressor predictions are identical."""
    _candles, dataset = _dataset()
    split = int(len(dataset.X) * 0.7)
    regressor = XGBoostReturnRegressor()
    regressor.set_feature_names(list(dataset.feature_names))
    regressor.fit(
        dataset.X[:split],
        dataset.y_return[:split],
        XGBoostConfig(n_estimators=25, max_depth=3, random_state=42),
    )

    eval_rows = range(split, len(dataset.X))
    before = [
        regressor.predict_return(dataset.X[i : i + 1]) for i in eval_rows
    ]

    manager = ArtifactManager(storage_dir=str(tmp_path))
    artifact = save_regressor_binary(
        regressor, _artifact("reg_restart", label_type="returns"), manager
    )
    del regressor

    fresh_manager = ArtifactManager(storage_dir=str(tmp_path))
    reloaded_artifact = fresh_manager.get("reg_restart")
    assert reloaded_artifact is not None
    assert reloaded_artifact.checksum == artifact.checksum

    loaded = load_regressor_binary(reloaded_artifact)
    assert loaded is not None
    after = [
        loaded.predict_return(dataset.X[i : i + 1]) for i in eval_rows
    ]

    for old, new in zip(before, after, strict=True):
        assert old is not None and new is not None
        assert abs(old - new) < 1e-9


def test_saved_binary_is_native_json_not_pickle(tmp_path):
    """The saved model is a native XGBoost JSON file."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    assert artifact.artifact_path is not None
    assert artifact.artifact_path.endswith(".json")
    with open(artifact.artifact_path, "rb") as handle:
        head = handle.read(200)
    assert b"learner" in head
    assert not head.startswith(b"\x80")  # not a pickle stream


def test_provenance_and_identity_preserved(tmp_path):
    """Checksum, feature schema, config and identity survive reload."""
    _classifier, artifact, _manager, dataset = _trained_classifier(tmp_path)
    loaded = load_classifier_binary(artifact)
    assert loaded is not None

    extra = artifact.extra_metadata
    assert extra["model_family"] == "xgboost"
    assert extra["model_format_version"] == MODEL_FORMAT_VERSION
    assert extra["model_type"] == "classifier"
    assert extra["probability_calibrated"] is False
    assert extra["n_features"] == dataset.X.shape[1]
    assert extra["feature_names"] == list(dataset.feature_names)
    assert extra["config"]["n_estimators"] == 25

    assert loaded.feature_set_version == artifact.feature_set_version
    assert loaded.horizon_bars == artifact.horizon_bars
    assert loaded.label_type == artifact.label_type
    assert list(loaded.feature_names) == list(dataset.feature_names)
    assert loaded._config is not None
    assert loaded._config.n_estimators == 25
    assert loaded._provenance["n_features"] == dataset.X.shape[1]


# ---------------------------------------------------------------------------
# Defensive loading
# ---------------------------------------------------------------------------


def test_corrupted_binary_rejected(tmp_path):
    """A corrupted binary fails the checksum and is not loaded."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    with open(artifact.artifact_path, "wb") as handle:
        handle.write(b"not an xgboost model")

    assert load_classifier_binary(artifact) is None
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is False
    assert error is not None and "checksum" in error.lower()


def test_missing_binary_rejected(tmp_path):
    """A missing binary is rejected with a clear integrity error."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    os.remove(artifact.artifact_path)

    assert load_classifier_binary(artifact) is None
    is_valid, error = verify_artifact_integrity(artifact)
    assert is_valid is False
    assert error is not None and "not found" in error.lower()


def test_incompatible_feature_schema_rejected(tmp_path):
    """An artifact trained on another feature schema is not loaded."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    assert load_classifier_binary(
        artifact, expected_feature_set_version="6.1.0"
    ) is not None
    assert load_classifier_binary(
        artifact, expected_feature_set_version="9.9.9"
    ) is None


def test_incompatible_model_format_version_rejected(tmp_path):
    """Artifacts from an unsupported model-format version are rejected."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    extra = dict(artifact.extra_metadata)
    extra["model_format_version"] = "999"
    incompatible = replace(artifact, extra_metadata=extra)
    assert load_classifier_binary(incompatible) is None


def test_wrong_model_type_rejected(tmp_path):
    """A classifier binary cannot be loaded as a regressor."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    assert load_regressor_binary(artifact) is None


def test_pickle_artifact_path_rejected(tmp_path):
    """Pickle/joblib artifacts are refused outright."""
    artifact = _artifact("pickle_model")
    artifact = replace(artifact, artifact_path=str(tmp_path / "model.pkl"))
    with pytest.raises(ValueError, match="unsafe suffix"):
        load_classifier_binary(artifact)


def test_metadata_sidecar_written_separately(tmp_path):
    """Metadata is stored separately from the model binary."""
    _classifier, artifact, _manager, _unused_dataset = _trained_classifier(tmp_path)
    sidecar = tmp_path / "models" / "clf_restart.metadata.json"
    assert sidecar.exists()
    assert artifact.artifact_path.endswith("clf_restart.json")
    assert str(sidecar) != artifact.artifact_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, argv):
    from atlas.cli import main

    monkeypatch.setattr(sys, "argv", ["atlas", *argv])
    try:
        return main()
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2


def test_cli_command_discovery(capsys, monkeypatch):
    """Every documented M6.3 command is discoverable through the CLI."""
    code = _run_cli(monkeypatch, ["ml", "xgboost", "--help"])
    output = capsys.readouterr().out
    assert code == 0
    for command in ("info", "train", "evaluate", "predict", "compare", "inspect"):
        assert command in output


def test_cli_rejects_invalid_bars(monkeypatch, capsys):
    """Training and comparison validate --bars."""
    assert _run_cli(
        monkeypatch, ["ml", "xgboost", "train", "classifier", "--bars", "5"]
    ) == 2
    assert "at least 60" in capsys.readouterr().err

    assert _run_cli(
        monkeypatch, ["ml", "xgboost", "compare", "--bars", "10"]
    ) == 2
    assert "at least 60" in capsys.readouterr().err


def test_cli_synthetic_train_predict_evaluate_inspect(monkeypatch, capsys, tmp_path):
    """The full CLI workflow works from synthetic data alone."""
    storage = str(tmp_path)
    assert _run_cli(
        monkeypatch,
        [
            "ml", "xgboost", "train", "classifier", "TEST/USD",
            "--bars", "140", "--n-estimators", "15", "--max-depth", "3",
            "--seed", "42", "--storage-dir", storage,
        ],
    ) == 0
    train_output = capsys.readouterr().out
    assert "Model ID:" in train_output
    assert "Checksum:" in train_output
    assert "Feature names:" in train_output

    model_id = "xgb_classifier_TEST_USD_1d_42"

    assert _run_cli(
        monkeypatch,
        ["ml", "xgboost", "predict", model_id, "--bars", "3",
         "--storage-dir", storage],
    ) == 0
    predict_output = capsys.readouterr().out
    assert "raw_probability=" in predict_output
    assert "uncalibrated" in predict_output
    assert "no orders were created" in predict_output

    assert _run_cli(
        monkeypatch,
        ["ml", "xgboost", "evaluate", model_id, "--storage-dir", storage],
    ) == 0
    evaluate_output = capsys.readouterr().out
    assert "CLASSIFICATION METRICS" in evaluate_output
    assert "COST-AWARE RESEARCH METRICS" in evaluate_output
    assert "uncalibrated" in evaluate_output

    assert _run_cli(
        monkeypatch,
        ["ml", "xgboost", "inspect", model_id, "--storage-dir", storage],
    ) == 0
    inspect_output = capsys.readouterr().out
    assert "Checksum (SHA-256):" in inspect_output
    assert "Feature set version:" in inspect_output
    assert "Training boundary:" in inspect_output
    assert "Model format version:" in inspect_output


def test_cli_optional_dependency_message(monkeypatch, capsys):
    """XGBoost commands explain how to install the optional dependency."""

    real_import = __import__

    def _blocked_import(name, *args, **kwargs):
        if name == "xgboost":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked_import)
    code = _run_cli(monkeypatch, ["ml", "xgboost", "info"])
    assert code == 2
    assert "pip install" in capsys.readouterr().err


def test_core_imports_without_xgboost():
    """ATLAS core and the ML package import without XGBoost installed."""
    script = (
        "import sys; sys.modules['xgboost'] = None; "
        "import atlas; import atlas.ml; import atlas.ml.xgboost.serialization; "
        "import atlas.cli; print('ok')"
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
# Baseline comparison
# ---------------------------------------------------------------------------


def test_baseline_comparison_covers_all_six_families():
    """The comparison executes every strategy family on the same window."""
    report = run_synthetic_comparison(n_bars=200, seed=5)

    assert set(STRATEGY_FAMILIES).issubset(report["cost_aware"].keys())
    assumptions = report["assumptions"]
    assert assumptions["holdout_used_for_selection"] == 0.0
    assert assumptions["future_information_in_features"] == 0.0
    assert assumptions["evaluation_rows"] > 0

    # Every participant is measured on the exact same evaluation rows.
    n_eval = int(assumptions["evaluation_rows"])
    for metrics in report["cost_aware"].values():
        assert int(metrics["n_evaluation_bars"]) == n_eval
        assert metrics["transaction_cost_pct"] == assumptions["transaction_cost_pct"]
        assert metrics["horizon_bars"] == assumptions["label_horizon_bars"]

    # Classification and cost-aware metrics are reported separately.
    assert "accuracy" in report["classification"]["xgboost"]
    assert "mean_net_return" in report["cost_aware"]["xgboost"]
    assert report["classification"]["probability_calibrated"] == 0.0


def test_baseline_comparison_is_reproducible():
    """Two runs with the same seed produce identical measurements."""
    first = run_synthetic_comparison(n_bars=180, seed=9)
    second = run_synthetic_comparison(n_bars=180, seed=9)
    assert first["cost_aware"] == second["cost_aware"]
    assert first["classification"]["xgboost"] == second["classification"]["xgboost"]


def test_research_features_use_no_future_bars():
    """Row ``k`` features depend only on closes up to that decision bar."""
    candles, dataset = _dataset(150)
    # Rebuild features from a truncated series: the final complete row must be
    # identical, proving no future bar influenced it.
    truncated = candles[:-3]
    truncated_dataset = build_research_dataset(truncated, lookback=5, horizon=1)

    common = min(len(dataset.indices), len(truncated_dataset.indices))
    for i in range(common):
        assert dataset.indices[i] == truncated_dataset.indices[i]
        assert np.allclose(dataset.X[i], truncated_dataset.X[i], atol=1e-12)


def test_cost_aware_metrics_direction_semantics():
    """Directional accuracy compares predicted direction with realised sign."""
    realized = np.array([0.01, -0.02, 0.03, -0.01])
    correct = np.array([1, -1, 1, 0])
    wrong = np.array([-1, 1, -1, 0])

    good = cost_aware_metrics(realized, correct, transaction_cost_pct=0.0)
    bad = cost_aware_metrics(realized, wrong, transaction_cost_pct=0.0)

    assert good["directional_accuracy"] == 1.0
    assert bad["directional_accuracy"] == 0.0
    assert good["mean_net_return"] > bad["mean_net_return"]
    assert good["n_actionable_signals"] == 3.0


def test_comparison_handles_lower_is_better_metrics():
    """MAE comparisons know that lower is better."""
    comparison = compare_with_strategies(
        {"mae": 0.01, "accuracy": 0.6},
        {"trend_mae": 0.02, "trend_accuracy": 0.6},
    )
    assert comparison["trend_mae"]["better"] == "xgboost"
    assert comparison["trend_mae"]["higher_is_better"] is False
    assert comparison["trend_accuracy"]["better"] == "tie"


# ---------------------------------------------------------------------------
# Probability semantics
# ---------------------------------------------------------------------------


def test_raw_probability_is_labelled_uncalibrated(tmp_path):
    """The classifier reports raw, explicitly uncalibrated probabilities."""
    classifier, _unused_artifact, _manager, dataset = _trained_classifier(tmp_path)
    prediction = classifier.predict(dataset.X[:1])
    assert prediction is not None
    assert prediction.diagnostics["probability_calibrated"] == 0.0
    assert prediction.diagnostics["xgboost_probability"] == pytest.approx(
        prediction.probability
    )
    assert "uncalibrated" in prediction.rationale.lower()
    assert classifier.calibration_status == "uncalibrated"
    assert classifier.probability_calibrated is False


def test_regressor_never_fabricates_probability(tmp_path):
    """Regression output carries no confidence value dressed up as probability."""
    regressor, _unused_artifact, _manager, dataset = _trained_regressor(tmp_path)
    prediction = regressor.predict(dataset.X[:1])
    assert prediction is not None
    assert prediction.probability == 0.0
    assert prediction.diagnostics["probability_applicable"] == 0.0
    assert "not a probability" in prediction.rationale.lower()


def test_abstention_never_fabricates_prediction():
    """Invalid features cause abstention, never fabricated values."""
    _candles, dataset = _dataset(120)
    split = int(len(dataset.X) * 0.7)
    classifier = XGBoostDirectionClassifier()
    classifier.fit(
        dataset.X[:split],
        dataset.y_direction[:split],
        XGBoostConfig(n_estimators=10, max_depth=2, random_state=1),
    )
    bad = np.full((1, dataset.X.shape[1]), np.nan)
    assert classifier.predict(bad) is None

    regressor = XGBoostReturnRegressor()
    regressor.fit(
        dataset.X[:split],
        dataset.y_return[:split],
        XGBoostConfig(n_estimators=10, max_depth=2, random_state=1),
    )
    assert regressor.predict(bad) is None
    assert regressor.predict_return(bad) is None


# ---------------------------------------------------------------------------
# Paper-only safety invariants
# ---------------------------------------------------------------------------


def test_no_live_trading_surface():
    """Models expose no broker, order or live-mode surface."""
    classifier = XGBoostDirectionClassifier()
    regressor = XGBoostReturnRegressor()
    forbidden = (
        "execute_trade",
        "create_order",
        "place_order",
        "modify_account",
        "set_live_mode",
        "bypass_riskgate",
        "promote",
    )
    for model in (classifier, regressor):
        for name in forbidden:
            assert not hasattr(model, name)


def test_cli_exposes_no_live_command():
    """The ML CLI has no live-trading command."""
    from atlas.cli import build_parser

    with pytest.raises(SystemExit):
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            build_parser().parse_args(["ml", "xgboost", "live"])
