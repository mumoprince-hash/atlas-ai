"""M6.5 probability calibration and registry-extension tests.

Dedicated tests for the calibration milestone:

* Platt/sigmoid and isotonic calibration, including multiclass alignment and
  missing classes,
* small-sample refusal and explicit INSUFFICIENT_EVIDENCE outcomes,
* executable chronology/leakage checks and holdout isolation,
* Brier score, log loss, ECE, MCE and reliability bins,
* raw versus calibrated prediction semantics on XGBoost and LightGBM,
* registry calibration evidence, history and non-promotion,
* JSON persistence, checksum verification and fresh-process reload,
* import behaviour with optional ML dependencies blocked,
* paper-only safety invariants,
* the ``compute_split_boundaries`` ``total_n`` defect and LightGBM
  objective-specific target validation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.calibration import (
    CALIBRATION_FORMAT_VERSION,
    CalibrationArtifactError,
    CalibrationConfig,
    CalibrationError,
    CalibrationLeakageError,
    CalibrationManager,
    CalibrationMethod,
    CalibrationPlan,
    CalibrationStatus,
    CalibrationWindow,
    InsufficientCalibrationData,
    IsotonicCalibrator,
    SigmoidCalibrator,
    brier_score,
    build_calibration_artifact,
    evaluate_calibration,
    expected_calibration_error,
    load_calibration,
    load_calibrator_for_model,
    log_loss,
    maximum_calibration_error,
    reliability_bins,
    save_calibration,
    verify_calibration_integrity,
)
from atlas.ml.calibration.diagnostics import (
    breakdown,
    calibration_report,
    confidence_range_diagnostics,
    should_fit_regime_calibrator,
)
from atlas.ml.registry import CalibrationRecord, ModelRegistry
from atlas.ml.splitting import compute_purged_split, compute_split_boundaries
from atlas.risk import RiskConfig, RiskGate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fast_config(**overrides) -> CalibrationConfig:
    values = {
        "min_calibration_samples": 25,
        "min_samples_per_class": 8,
        "min_evaluation_samples": 20,
        "min_improvement_brier": 0.0,
        "max_expected_calibration_error": 1.0,
        "max_calibration_error": 1.0,
        "max_ece_dispersion": 1.0,
        "isotonic_min_samples": 25,
        "min_segment_rows": 5,
        "n_bins": 10,
    }
    values.update(overrides)
    return CalibrationConfig(**values)


def _synthetic_probabilities(n: int = 300, seed: int = 7, overconfidence: float = 2.4):
    """Overconfident binary probabilities with a known true model."""
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=n) * 1.4
    truth = 1.0 / (1.0 + np.exp(-scores))
    y = np.where(rng.random(n) < truth, 1, -1)
    p_up = 1.0 / (1.0 + np.exp(-overconfidence * scores))
    raw = np.column_stack([1.0 - p_up, np.zeros(n), p_up])
    return raw, y


def _recording_model(proba: np.ndarray):
    class RecordingModel:
        probability_applicable = True
        label_type = "direction"
        classification_classes = (-1, 1)

        def __init__(self, rows: np.ndarray) -> None:
            self.rows = rows
            self.calls: list[int] = []

        def predict_proba(self, X: np.ndarray):
            row = int(np.asarray(X, dtype=float)[0, 0])
            self.calls.append(row)
            return self.rows[row]

    return RecordingModel(proba)


def _artifact(
    model_id: str = "cal_test_model",
    *,
    status: str = "VALIDATED",
    checksum: str = "abc123",
) -> ArtifactRecord:
    return ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type="direction",
        train_start=0,
        train_end=100,
        val_start=101,
        val_end=140,
        test_start=141,
        test_end=299,
        training_timestamp=1700000000.0,
        random_seed=42,
        status=status,
        metrics={},
        extra_metadata={
            "model_family": "lightgbm",
            "feature_names": ["f0", "f1", "f2"],
            "instrument": "TEST/USD",
            "timeframe": "1d",
            "data_source": "deterministic synthetic",
        },
        artifact_path=None,
        checksum=checksum,
    )


def _fit_result(tmp_path, *, config: CalibrationConfig | None = None, model_artifact=None):
    config = config or _fast_config()
    raw, y = _synthetic_probabilities()
    model = _recording_model(raw)
    manager = CalibrationManager(config)
    plan = manager.plan_windows(
        val_end_row=100, n_rows=len(y), label_horizon=1, train_end_row=60
    )
    X = np.arange(len(y), dtype=float).reshape(-1, 1)
    result = manager.fit_and_evaluate(model, X, y, plan)
    if result.calibrator is None:
        return manager, result, model, None, raw, y
    artifact = model_artifact or _artifact()
    persisted = build_calibration_artifact(
        result, storage_dir=str(tmp_path), model_artifact=artifact
    )
    return manager, result, model, persisted, raw, y


# ---------------------------------------------------------------------------
# Sigmoid calibration
# ---------------------------------------------------------------------------

def test_sigmoid_calibration_fits_and_reduces_overconfidence():
    raw, y = _synthetic_probabilities()
    calibrator = SigmoidCalibrator().fit(
        raw, y, min_samples=25, min_samples_per_class=8
    )
    calibrated = calibrator.transform(raw)

    assert calibrator.labels == (-1, 1)
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    assert np.all(calibrated >= 0.0)
    assert brier_score(calibrated, y) < brier_score(raw, y)
    assert calibrator.n_samples == len(y)


def test_sigmoid_calibration_is_monotone_in_the_raw_score():
    raw, y = _synthetic_probabilities()
    calibrator = SigmoidCalibrator().fit(
        raw, y, min_samples=25, min_samples_per_class=8
    )
    grid = np.linspace(0.01, 0.99, 50)
    rows = np.column_stack([1.0 - grid, np.zeros_like(grid), grid])
    calibrated_up = calibrator.transform(rows)[:, 2]
    assert np.all(np.diff(calibrated_up) >= -1e-12)


def test_sigmoid_rejects_single_class_evidence():
    proba = np.array([[0.0, 0.0, 1.0]] * 40)
    with pytest.raises(InsufficientCalibrationData, match="two observed classes"):
        SigmoidCalibrator().fit(proba, np.ones(40, dtype=int), min_samples=2)


def test_sigmoid_rejects_too_few_samples_per_class():
    raw, y = _synthetic_probabilities(n=60)
    with pytest.raises(InsufficientCalibrationData, match="too few observations"):
        SigmoidCalibrator().fit(
            raw, y, min_samples=2, min_samples_per_class=40
        )


def test_sigmoid_rejects_empty_sample():
    with pytest.raises(InsufficientCalibrationData):
        SigmoidCalibrator().fit(
            np.zeros((0, 3)), np.zeros(0, dtype=int), min_samples=2
        )


def test_sigmoid_invalid_label_is_rejected():
    raw, _ = _synthetic_probabilities(n=40)
    with pytest.raises(CalibrationError, match="labels outside"):
        SigmoidCalibrator().fit(raw, np.full(40, 5), min_samples=2)


def test_sigmoid_round_trips_parameters():
    raw, y = _synthetic_probabilities()
    fitted = SigmoidCalibrator().fit(raw, y, min_samples=25, min_samples_per_class=8)
    restored = SigmoidCalibrator.from_dict(fitted.to_dict())
    assert np.allclose(fitted.transform(raw), restored.transform(raw))


# ---------------------------------------------------------------------------
# Isotonic calibration
# ---------------------------------------------------------------------------

def test_isotonic_calibration_produces_monotone_probabilities():
    raw, y = _synthetic_probabilities(n=400)
    calibrator = IsotonicCalibrator()
    calibrator.fit(raw, y)
    grid = np.linspace(0.01, 0.99, 60)
    rows = np.column_stack([1.0 - grid, np.zeros_like(grid), grid])
    calibrated_up = calibrator.transform(rows)[:, 2]
    assert np.all(np.diff(calibrated_up) >= -1e-12)
    assert np.all((calibrated_up >= 0.0) & (calibrated_up <= 1.0))


def test_isotonic_requires_substantial_evidence():
    raw, y = _synthetic_probabilities(n=50)
    with pytest.raises(InsufficientCalibrationData, match="at least 200"):
        IsotonicCalibrator().fit(raw, y)


def test_isotonic_rejects_degenerate_scores():
    y = np.array([1, -1] * 150)
    raw = np.tile([0.0, 0.0, 1.0], (len(y), 1))
    with pytest.raises(InsufficientCalibrationData, match="distinct raw scores"):
        IsotonicCalibrator(min_samples=10, min_samples_per_class=5).fit(raw, y)


def test_isotonic_round_trips_parameters():
    raw, y = _synthetic_probabilities(n=400)
    fitted = IsotonicCalibrator().fit(raw, y)
    restored = IsotonicCalibrator.from_dict(fitted.to_dict())
    assert np.allclose(fitted.transform(raw), restored.transform(raw))


# ---------------------------------------------------------------------------
# Multiclass alignment and missing classes
# ---------------------------------------------------------------------------

def _three_class_sample(n: int = 300, seed: int = 3):
    rng = np.random.default_rng(seed)
    y = rng.choice([-1, 0, 1], size=n, p=[0.4, 0.2, 0.4])
    scores = rng.normal(size=(n, 3))
    scores[:, 2] += 0.8
    scores[np.arange(n), np.array([{-1: 0, 0: 1, 1: 2}[v] for v in y])] += 0.4
    proba = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    return proba, y


def test_multiclass_sigmoid_preserves_class_alignment():
    raw, y = _three_class_sample()
    calibrator = SigmoidCalibrator().fit(
        raw, y, min_samples=30, min_samples_per_class=10
    )
    assert calibrator.labels == (-1, 0, 1)
    calibrated = calibrator.transform(raw)
    assert calibrated.shape == raw.shape
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    # The predicted class ordering must match ATLAS [-1, 0, 1].
    assert set(np.argmax(calibrated, axis=1)).issubset({0, 1, 2})


def test_multiclass_isotonic_preserves_class_alignment():
    raw, y = _three_class_sample(n=400)
    calibrator = IsotonicCalibrator(min_samples=100, min_samples_per_class=20).fit(raw, y)
    assert calibrator.labels == (-1, 0, 1)
    calibrated = calibrator.transform(raw)
    assert calibrated.shape == raw.shape
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_missing_neutral_class_keeps_zero_column():
    raw, y = _synthetic_probabilities()
    assert 0 not in set(y.tolist())
    calibrator = SigmoidCalibrator().fit(
        raw, y, min_samples=25, min_samples_per_class=8
    )
    assert calibrator.labels == (-1, 1)
    calibrated = calibrator.transform(raw)
    assert np.all(calibrated[:, 1] == 0.0)
    assert np.allclose(calibrated[:, 0] + calibrated[:, 2], 1.0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_brier_score_known_value():
    proba = np.array([[0.0, 0.1, 0.9]])
    assert brier_score(proba, np.array([1])) == pytest.approx(0.02)


def test_multiclass_brier_score_known_value():
    proba = np.array([[0.5, 0.2, 0.3]])
    # Label 0 is position 1 in (-1, 0, 1): one-hot [0,1,0].
    assert brier_score(proba, np.array([0])) == pytest.approx(0.98)


def test_log_loss_known_value():
    proba = np.array([[0.0, 0.2, 0.8]])
    assert log_loss(proba, np.array([1])) == pytest.approx(-np.log(0.8))


def test_log_loss_clips_zero_probability():
    proba = np.array([[0.0, 0.0, 1.0]])
    value = log_loss(proba, np.array([-1]))
    assert np.isfinite(value) and value > 30


def test_reliability_bins_report_empty_bins_safely():
    proba = np.array([[0.0, 0.2, 0.8], [0.0, 0.3, 0.7]])
    bins = reliability_bins(proba, np.array([1, 1]))
    assert len(bins) == 10
    empty = [entry for entry in bins if entry["count"] == 0]
    assert empty
    assert all(entry["mean_confidence"] is None for entry in empty)
    assert all(entry["gap"] is None for entry in empty)


def test_reliability_bin_counts_sum_to_sample_size():
    raw, y = _synthetic_probabilities()
    bins = reliability_bins(raw, y)
    assert sum(entry["count"] for entry in bins) == len(y)


def test_expected_and_maximum_calibration_error_known_values():
    proba = np.array([[0.0, 0.25, 0.75]] * 4)
    bins = reliability_bins(proba, np.array([1, 1, 1, -1]))
    assert expected_calibration_error(bins) == pytest.approx(0.0)
    assert maximum_calibration_error(bins) == pytest.approx(0.0)


def test_ece_accounts_for_bin_accuracy():
    # 75% confidence with mixed accuracy: the gap must reflect the outcome.
    proba = np.array([[0.0, 0.25, 0.75]] * 8)
    y = np.array([1] * 6 + [-1] * 2)
    bins = reliability_bins(proba, y)
    assert 0.0 <= expected_calibration_error(bins) < 0.25
    assert bins[7]["count"] == 8
    assert bins[7]["accuracy"] == pytest.approx(0.75)


def test_evaluate_calibration_reports_improvement_and_adequacy():
    raw, y = _synthetic_probabilities()
    calibrated = SigmoidCalibrator().fit(
        raw, y, min_samples=25, min_samples_per_class=8
    ).transform(raw)
    evidence = evaluate_calibration(raw, calibrated, y, config=_fast_config())
    assert evidence.n_samples == len(y)
    assert evidence.sample_adequate
    assert evidence.improvement["brier_score"] > 0.0
    assert evidence.metrics_calibrated is not None
    assert 0.0 <= evidence.metrics_calibrated["expected_calibration_error"] <= 1.0


def test_evaluate_calibration_marks_tiny_samples_inadequate():
    raw, y = _synthetic_probabilities(n=10)
    evidence = evaluate_calibration(
        raw, raw, y, config=_fast_config(min_evaluation_samples=1000)
    )
    assert evidence.sample_adequate is False


# ---------------------------------------------------------------------------
# Chronological windows, leakage and holdout isolation
# ---------------------------------------------------------------------------

def test_plan_windows_is_strictly_chronological():
    manager = CalibrationManager(_fast_config())
    plan = manager.plan_windows(
        val_end_row=100, n_rows=400, label_horizon=2, train_end_row=60
    )
    assert plan.calibration.decision_start >= 100 + 2
    assert plan.calibration.outcome_end <= plan.evaluation.decision_start
    assert plan.evaluation.decision_end <= 400
    if plan.holdout_start_row is not None:
        assert plan.holdout_start_row >= plan.evaluation.decision_end


def test_plan_records_exact_intervals():
    manager = CalibrationManager(_fast_config())
    plan = manager.plan_windows(
        val_end_row=100, n_rows=400, label_horizon=1, train_end_row=60
    )
    window = plan.calibration
    assert window.outcome_end == window.decision_end + 1
    assert window.n_rows == window.decision_end - window.decision_start
    assert window.decision_interval[0] == window.decision_start


def test_plan_overlapping_validation_is_rejected():
    with pytest.raises(CalibrationLeakageError, match="validation"):
        CalibrationPlan(
            calibration=CalibrationWindow(
                name="calibration",
                decision_start=95,
                decision_end=150,
                outcome_end=151,
                n_rows=55,
                label_horizon=1,
            ),
            evaluation=CalibrationWindow(
                name="evaluation",
                decision_start=160,
                decision_end=200,
                outcome_end=201,
                n_rows=40,
                label_horizon=1,
            ),
            train_end_row=60,
            val_end_row=100,
            holdout_start_row=None,
        )


def test_plan_evaluation_overlapping_calibration_outcome_is_rejected():
    with pytest.raises(CalibrationLeakageError, match="calibration outcomes"):
        CalibrationPlan(
            calibration=CalibrationWindow(
                name="calibration",
                decision_start=110,
                decision_end=160,
                outcome_end=163,
                n_rows=50,
                label_horizon=3,
            ),
            evaluation=CalibrationWindow(
                name="evaluation",
                decision_start=161,
                decision_end=200,
                outcome_end=203,
                n_rows=39,
                label_horizon=3,
            ),
            train_end_row=60,
            val_end_row=100,
            holdout_start_row=None,
        )


def test_plan_rejects_holdout_overlapping_evaluation():
    with pytest.raises(CalibrationLeakageError, match="holdout"):
        CalibrationPlan(
            calibration=CalibrationWindow(
                name="calibration",
                decision_start=110,
                decision_end=160,
                outcome_end=161,
                n_rows=50,
                label_horizon=1,
            ),
            evaluation=CalibrationWindow(
                name="evaluation",
                decision_start=170,
                decision_end=220,
                outcome_end=221,
                n_rows=50,
                label_horizon=1,
            ),
            train_end_row=60,
            val_end_row=100,
            holdout_start_row=200,
        )


def test_manager_refuses_training_window_for_calibration():
    config = _fast_config()
    manager = CalibrationManager(config)
    raw, y = _synthetic_probabilities()
    model = _recording_model(raw)
    plan = manager.plan_windows(
        val_end_row=100, n_rows=len(y), label_horizon=1, train_end_row=60
    )
    tampered = replace(plan, calibration=plan.calibration)
    object.__setattr__(tampered.calibration, "decision_start", 50)
    with pytest.raises(CalibrationLeakageError):
        manager.fit_and_evaluate(
            model, np.arange(len(y)).reshape(-1, 1), y, tampered
        )


def test_fit_only_queries_calibration_and_evaluation_windows():
    raw, y = _synthetic_probabilities()
    model = _recording_model(raw)
    manager = CalibrationManager(_fast_config())
    plan = manager.plan_windows(
        val_end_row=100, n_rows=len(y), label_horizon=1, train_end_row=60
    )
    manager.fit_and_evaluate(
        model, np.arange(len(y)).reshape(-1, 1), y, plan
    )
    allowed = set(range(*plan.calibration.decision_interval)) | set(
        range(*plan.evaluation.decision_interval)
    )
    assert model.calls
    assert set(model.calls).issubset(allowed)
    assert min(model.calls) >= plan.calibration.decision_start


def test_holdout_rows_are_never_queried():
    raw, y = _synthetic_probabilities()
    model = _recording_model(raw)
    manager = CalibrationManager(_fast_config())
    plan = manager.plan_windows(
        val_end_row=100, n_rows=len(y), label_horizon=1, train_end_row=60
    )
    assert plan.holdout_start_row is not None
    manager.fit_and_evaluate(model, np.arange(len(y)).reshape(-1, 1), y, plan)
    assert all(row < plan.holdout_start_row for row in model.calls)
    assert plan.to_dict()["holdout_used_for_calibration"] is False


def test_plan_requires_enough_rows():
    manager = CalibrationManager(_fast_config())
    with pytest.raises(CalibrationError, match="Not enough out-of-sample rows"):
        manager.plan_windows(
            val_end_row=100, n_rows=115, label_horizon=1, train_end_row=60
        )


def test_manager_refuses_regressor_like_models():
    _raw, y = _synthetic_probabilities()

    class RegressorLike:
        probability_applicable = False
        label_type = "returns"

        def predict_proba(self, X):  # pragma: no cover - never called
            return None

    manager = CalibrationManager(_fast_config())
    plan = manager.plan_windows(
        val_end_row=100, n_rows=len(y), label_horizon=1, train_end_row=60
    )
    with pytest.raises(TypeError, match="Regressors"):
        manager.fit_and_evaluate(
            RegressorLike(), np.arange(len(y)).reshape(-1, 1), y, plan
        )


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------

def test_insufficient_calibration_samples_is_explicit(tmp_path):
    _manager, result, _, _, _, _ = _fit_result(
        tmp_path,
        config=_fast_config(min_calibration_samples=10_000),
    )
    assert result.calibrator is None
    assert result.status is CalibrationStatus.INSUFFICIENT_EVIDENCE
    assert result.eligibility.reasons
    assert not result.is_usable


def test_weak_improvement_is_insufficient_evidence(tmp_path):
    _manager, result, _, _, _raw, _y = _fit_result(
        tmp_path, config=_fast_config(min_improvement_brier=100.0)
    )
    assert result.calibrator is not None
    assert result.status is CalibrationStatus.INSUFFICIENT_EVIDENCE
    assert any("minimum_brier_improvement" in reason for reason in result.eligibility.reasons)
    assert not result.eligibility.is_eligible


def test_eligibility_passes_with_sufficient_evidence(tmp_path):
    _manager, result, _, _, _, _ = _fit_result(tmp_path)
    assert result.calibrator is not None
    assert result.status is CalibrationStatus.CALIBRATED
    checks = result.eligibility.checks
    assert checks["minimum_calibration_samples"]["passed"]
    assert checks["minimum_samples_per_class"]["passed"]
    assert checks["minimum_evaluation_samples"]["passed"]
    assert checks["maximum_expected_calibration_error"]["passed"]


def test_isotonic_below_floor_is_insufficient(tmp_path):
    _, result, _, _, _, _ = _fit_result(
        tmp_path,
        config=_fast_config(
            method=CalibrationMethod.ISOTONIC, isotonic_min_samples=100_000
        ),
    )
    assert result.calibrator is None
    assert result.status is CalibrationStatus.INSUFFICIENT_EVIDENCE


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def test_breakdown_reports_sample_counts_and_honest_sufficiency():
    raw, y = _synthetic_probabilities(n=200)
    records = [
        {
            "y": int(y[index]),
            "raw_proba": raw[index].tolist(),
            "calibrated_proba": None,
            "regime": "trend_up" if index % 2 else "range",
            "instrument": "TEST/USD",
            "timeframe": "1d",
            "horizon_bars": 1,
        }
        for index in range(len(y))
    ]
    groups = breakdown(records, "regime", config=_fast_config(), min_group_samples=150)
    assert set(groups) == {"range", "trend_up"}
    for group in groups.values():
        assert group["n_samples"] == 100
        assert group["sufficient"] is False
        assert "minimum" in group["reason"]


def test_confidence_range_diagnostics_cover_all_rows():
    raw, y = _synthetic_probabilities(n=120)
    records = [
        {"y": int(y[index]), "raw_proba": raw[index].tolist()}
        for index in range(len(y))
    ]
    groups = confidence_range_diagnostics(
        records, config=_fast_config(), min_group_samples=10_000
    )
    assert sum(group["n_samples"] for group in groups.values()) == len(records)


def test_regime_calibrator_policy_requires_evidence():
    config = _fast_config()
    allowed, reason = should_fit_regime_calibrator(5, config)
    assert allowed is False
    assert "below" in reason
    allowed, reason = should_fit_regime_calibrator(500, config)
    assert allowed is True


def test_calibration_report_never_fits_regime_calibrators():
    raw, y = _synthetic_probabilities(n=40)
    records = [
        {
            "y": int(y[index]),
            "raw_proba": raw[index].tolist(),
            "regime": "range" if index % 2 else "volatile",
            "instrument": "TEST/USD",
            "timeframe": "1d",
            "horizon_bars": 1,
        }
        for index in range(len(y))
    ]
    report = calibration_report(
        records, config=_fast_config(min_calibration_samples=100)
    )
    assert report["regime_calibration_policy"]["policy"].startswith(
        "Regime-specific calibrators are not fitted automatically"
    )
    for regime in report["regime_calibration_policy"]["regimes"].values():
        assert regime["fit_regime_specific_calibrator"] is False


# ---------------------------------------------------------------------------
# Persistence and integrity
# ---------------------------------------------------------------------------

def test_calibration_artifact_round_trips_and_verifies(tmp_path):
    _, _, _, artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    assert saved.checksum
    assert saved.artifact_path.endswith(".json")
    with open(saved.artifact_path, encoding="utf-8") as handle:
        text = handle.read()
    assert text.lstrip().startswith("{")
    assert '"pickle"' not in text and "joblib" not in text

    loaded = load_calibration(saved.calibration_id, str(tmp_path))
    is_valid, error = verify_calibration_integrity(loaded)
    assert is_valid, error
    assert loaded.checksum == saved.checksum
    assert loaded.method == saved.method
    assert loaded.labels == saved.labels
    assert loaded.sample_count == saved.sample_count


def test_calibration_checksum_detects_tampering(tmp_path):
    _, _, _, artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    with open(saved.artifact_path, encoding="utf-8") as handle:
        document = json.load(handle)
    document["sample_count"] = int(document["sample_count"]) + 1
    with open(saved.artifact_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
    with pytest.raises(CalibrationArtifactError, match="Checksum mismatch"):
        load_calibration(saved.calibration_id, str(tmp_path))


def test_calibration_artifact_records_association_and_provenance(tmp_path):
    _, _result, _, artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    assert saved.model_id == "cal_test_model"
    assert saved.model_checksum == "abc123"
    assert saved.feature_names == ("f0", "f1", "f2")
    assert saved.plan["calibration"]["decision_start"] >= 100
    assert saved.provenance["leakage_checks"]["holdout_used_for_calibration"] is False
    assert CALIBRATION_FORMAT_VERSION == "1"


def test_load_rejects_wrong_model_association(tmp_path):
    _, _, _, artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    with pytest.raises(CalibrationArtifactError, match="belongs to model"):
        load_calibration(
            saved.calibration_id, str(tmp_path), expected_model_id="other_model"
        )
    with pytest.raises(CalibrationArtifactError, match="different model binary"):
        load_calibration(
            saved.calibration_id, str(tmp_path), expected_model_checksum="different"
        )


def test_load_calibrator_for_model_verifies_schema(tmp_path):
    _, _, _, artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    calibrator, loaded = load_calibrator_for_model(
        saved.calibration_id, str(tmp_path), _artifact()
    )
    assert calibrator.labels == loaded.labels
    wrong = replace(_artifact(), extra_metadata={"feature_names": ["x", "y", "z"]})
    with pytest.raises(CalibrationArtifactError, match="feature names"):
        load_calibrator_for_model(saved.calibration_id, str(tmp_path), wrong)


def test_missing_calibration_artifact_raises(tmp_path):
    with pytest.raises(CalibrationArtifactError, match="not found"):
        load_calibration("does_not_exist", str(tmp_path))


def test_fresh_process_restores_identical_calibrated_probabilities(tmp_path):
    _, _, _, artifact, raw, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    expected = load_calibrator_for_model(
        saved.calibration_id, str(tmp_path), _artifact()
    )[0].transform(raw[:5]).tolist()

    script = f"""
import json
from atlas.ml.calibration import load_calibration, build_calibrator
artifact = load_calibration({saved.calibration_id!r}, {str(tmp_path)!r})
calibrator = build_calibrator(artifact)
rows = json.loads({json.dumps(raw[:5].tolist())!r})
print(json.dumps([[float(v) for v in row] for row in calibrator.transform(__import__('numpy').array(rows))]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)
    assert np.allclose(np.array(actual), np.array(expected))


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def _registry_with_model(tmp_path, status: str = "VALIDATED"):
    manager = ArtifactManager(storage_dir=str(tmp_path))
    registry = ModelRegistry(artifact_manager=manager)
    artifact = manager.register(_artifact(status=status)) or manager.get("cal_test_model")
    return manager, registry, artifact


def test_registry_records_calibration_without_promotion(tmp_path):
    manager, registry, artifact = _registry_with_model(tmp_path)
    _, result, _, calibration_artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(calibration_artifact, str(tmp_path))
    record = CalibrationRecord.from_artifact(
        saved, registration_eligible=result.eligibility.is_eligible
    )
    registry.record_calibration(record)

    updated = manager.get("cal_test_model")
    assert updated.status == artifact.status  # unchanged by calibration
    assert registry.get_calibration("cal_test_model")["calibration_id"] == saved.calibration_id
    assert len(registry.calibration_history("cal_test_model")) == 1
    assert len(registry.list_calibrated()) == 1

    eligibility = registry.registration_eligibility("cal_test_model")
    assert eligibility.calibration_evidence_sufficient is True
    assert eligibility.registration_eligible is True
    assert eligibility.production_eligible is False


def test_registry_history_includes_calibration_event(tmp_path):
    _, registry, _ = _registry_with_model(tmp_path)
    _, result, _, calibration_artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(calibration_artifact, str(tmp_path))
    registry.record_calibration(
        CalibrationRecord.from_artifact(
            saved, registration_eligible=result.eligibility.is_eligible
        )
    )
    history = registry.history("cal_test_model")
    assert any(event["kind"] == "calibration" for event in history)


def test_registry_rejects_calibration_for_wrong_binary(tmp_path):
    _, registry, _ = _registry_with_model(tmp_path)
    calibration = CalibrationRecord(
        calibration_id="cal_x",
        model_id="cal_test_model",
        model_family="lightgbm",
        model_version="1.0.0",
        artifact_checksum="different-checksum",
        feature_set_version="6.1.0",
        training_provenance={},
        method="sigmoid",
        calibration_version="1.0.0",
        sample_count=100,
        metrics={},
        status="calibrated",
        evaluation_window={},
        artifact_path="x.json",
        checksum="y",
        registration_eligible=True,
        created_at=0.0,
    )
    with pytest.raises(ValueError, match="different model binary"):
        registry.record_calibration(calibration)


def test_registry_insufficient_calibration_is_not_registration_eligible(tmp_path):
    _, registry, _ = _registry_with_model(tmp_path)
    _, result, _, _calibration_artifact, _, _ = _fit_result(
        tmp_path, config=_fast_config(min_calibration_samples=10_000)
    )
    # No calibrator means no artifact can be built; record an explicit
    # insufficient-evidence record instead.
    record = CalibrationRecord(
        calibration_id="cal_insufficient",
        model_id="cal_test_model",
        model_family="lightgbm",
        model_version="1.0.0",
        artifact_checksum="abc123",
        feature_set_version="6.1.0",
        training_provenance={},
        method="sigmoid",
        calibration_version="1.0.0",
        sample_count=0,
        metrics={},
        status="insufficient_evidence",
        evaluation_window={},
        artifact_path="x.json",
        checksum="y",
        registration_eligible=False,
        created_at=0.0,
    )
    registry.record_calibration(record)
    eligibility = registry.registration_eligibility("cal_test_model")
    assert eligibility.calibration_evidence_sufficient is False
    assert eligibility.registration_eligible is False
    assert eligibility.production_eligible is False
    assert result.calibrator is None


def test_registry_lists_models_and_history_stays_durable(tmp_path):
    _manager, registry, _ = _registry_with_model(tmp_path)
    registry.transition("cal_test_model", "REGISTERED", by="test")
    reopened = ModelRegistry(
        artifact_manager=ArtifactManager(storage_dir=str(tmp_path))
    )
    events = reopened.history("cal_test_model")
    assert any(event.get("to_state") == "REGISTERED" for event in events)
    assert [record.model_id for record in reopened.all_models()] == ["cal_test_model"]


# ---------------------------------------------------------------------------
# Classifier integration (raw vs calibrated)
# ---------------------------------------------------------------------------

def _fitted_lightgbm_classifier():
    from atlas.ml.lightgbm.baseline import (
        build_research_dataset,
        chronological_split,
        make_synthetic_candles,
    )
    from atlas.ml.lightgbm.classifier import LightGBMDirectionClassifier
    from atlas.ml.lightgbm.config import LightGBMConfig

    candles = make_synthetic_candles(400, seed=42)
    dataset = build_research_dataset(candles, lookback=5, horizon=1)
    train_end, val_end = chronological_split(len(dataset.X))
    model = LightGBMDirectionClassifier()
    model.set_feature_names(list(dataset.feature_names))
    model.fit(
        dataset.X[:train_end],
        dataset.y_direction[:train_end],
        LightGBMConfig(n_estimators=12, num_leaves=7, max_depth=3, random_state=42),
        X_val=dataset.X[train_end:val_end],
        y_val=dataset.y_direction[train_end:val_end],
    )
    return model, dataset


def test_lightgbm_predictions_distinguish_uncalibrated_and_calibrated():
    pytest.importorskip("lightgbm")
    model, dataset = _fitted_lightgbm_classifier()
    row = dataset.X[-1:]
    raw = model.predict_proba(row)
    assert raw is not None

    uncalibrated = model.predict(row)
    assert uncalibrated is not None
    assert uncalibrated.calibration_status == "uncalibrated"
    assert uncalibrated.diagnostics["probability_calibrated"] == 0.0

    raw_sample, y = _synthetic_probabilities()
    calibrator = SigmoidCalibrator().fit(
        raw_sample, y, min_samples=25, min_samples_per_class=8
    )
    model.attach_calibrator(
        calibrator, metadata={"calibration_id": "synthetic"}, eligible=True
    )
    calibrated_prediction = model.predict(row)
    assert calibrated_prediction is not None
    assert calibrated_prediction.calibration_status == "calibrated"
    assert calibrated_prediction.diagnostics["probability_calibrated"] == 1.0
    assert calibrated_prediction.diagnostics["raw_probability"] >= 0.0
    # Raw probabilities remain available and unchanged.
    assert np.allclose(model.predict_proba(row), raw)
    calibrated_row, status = model.predict_calibrated_proba(row)
    assert status is CalibrationStatus.CALIBRATED
    assert calibrated_row is not None
    assert np.isclose(calibrated_row.sum(), 1.0)


def test_lightgbm_insufficient_evidence_falls_back_to_raw():
    pytest.importorskip("lightgbm")
    model, dataset = _fitted_lightgbm_classifier()
    raw_sample, y = _synthetic_probabilities()
    calibrator = SigmoidCalibrator().fit(
        raw_sample, y, min_samples=25, min_samples_per_class=8
    )
    model.attach_calibrator(calibrator, eligible=False)
    prediction = model.predict(dataset.X[-1:])
    assert prediction is not None
    assert prediction.calibration_status == "insufficient_evidence"
    assert prediction.diagnostics["probability_calibrated"] == 0.0
    row, status = model.predict_calibrated_proba(dataset.X[-1:])
    assert row is None
    assert status is CalibrationStatus.INSUFFICIENT_EVIDENCE


def test_xgboost_predictions_distinguish_calibration_status():
    pytest.importorskip("xgboost")
    from atlas.ml.xgboost.baseline import (
        build_research_dataset,
        chronological_split,
        make_synthetic_candles,
    )
    from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
    from atlas.ml.xgboost.config import XGBoostConfig

    candles = make_synthetic_candles(400, seed=42)
    dataset = build_research_dataset(candles, lookback=5, horizon=1)
    train_end, val_end = chronological_split(len(dataset.X))
    model = XGBoostDirectionClassifier()
    model.set_feature_names(list(dataset.feature_names))
    model.fit(
        dataset.X[:train_end],
        dataset.y_direction[:train_end],
        XGBoostConfig(n_estimators=12, max_depth=3, random_state=42),
        X_val=dataset.X[train_end:val_end],
        y_val=dataset.y_direction[train_end:val_end],
    )
    row = dataset.X[-1:]
    prediction = model.predict(row)
    assert prediction is not None
    assert prediction.calibration_status == "uncalibrated"

    raw_sample, y = _synthetic_probabilities()
    calibrator = SigmoidCalibrator().fit(
        raw_sample, y, min_samples=25, min_samples_per_class=8
    )
    model.attach_calibrator(calibrator, eligible=True)
    calibrated_prediction = model.predict(row)
    assert calibrated_prediction is not None
    assert calibrated_prediction.calibration_status == "calibrated"
    assert calibrated_prediction.diagnostics["probability_calibrated"] == 1.0


def test_regressor_has_no_calibration_surface():
    from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor
    from atlas.ml.xgboost.regressor import XGBoostReturnRegressor

    for regressor in (LightGBMReturnRegressor(), XGBoostReturnRegressor()):
        assert regressor.probability_applicable is False
        assert not hasattr(regressor, "attach_calibrator")


# ---------------------------------------------------------------------------
# Optional dependencies and safety invariants
# ---------------------------------------------------------------------------

def test_calibration_imports_with_optional_dependencies_blocked():
    script = """
import sys
for name in ("xgboost", "lightgbm", "scipy", "sklearn"):
    sys.modules[name] = None
import atlas.ml.calibration as calibration
import atlas.ml.splitting as splitting
import atlas.ml.registry as registry
from atlas.ml.interfaces import ModelPrediction
print("ok", calibration.CalibrationMethod.SIGMOID.value)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok sigmoid" in result.stdout


def test_risk_gate_remains_independent_of_calibration(tmp_path):
    from atlas.models import Side, TradeProposal, utc_now

    _, result, _, artifact, _, _ = _fit_result(tmp_path)
    saved = save_calibration(artifact, str(tmp_path))
    assert saved.eligible is True  # calibration evidence passed

    gate = RiskGate(RiskConfig())
    proposal = TradeProposal(
        symbol="TEST/USD",
        side=Side.BUY,
        entry_price=100.0,
        stop_price=99.0,
        quantity=1.0,
        rationale="calibration must not bypass risk",
        created_at=utc_now(),
    )
    decision = gate.evaluate(proposal, current_equity=100.0, mode="live")
    assert decision.approved is False
    assert "paper" in decision.reason.lower()
    assert result.eligibility.is_eligible is True


def test_calibration_module_has_no_execution_primitives():
    from atlas.ml import calibration

    text = str(calibration.__file__)
    assert text.endswith("__init__.py")
    for forbidden in ("place_order", "submit_order", "broker"):
        assert not hasattr(calibration, forbidden)


# ---------------------------------------------------------------------------
# compute_split_boundaries total_n defect (investigation + regression)
# ---------------------------------------------------------------------------

def test_split_total_n_is_series_length():
    split = compute_split_boundaries(200)
    assert split.total_n == 200
    assert split.total_n == split.test_end + 1
    assert split.n_train + split.n_val + split.n_test == split.total_n


def test_split_total_n_is_not_test_length_plus_one():
    split = compute_split_boundaries(100)
    # Regression for the historical n_test + 1 defect.
    assert split.total_n != split.n_test + 1
    assert split.total_n == 100


def test_split_counts_match_boundaries():
    split = compute_split_boundaries(500)
    assert split.n_train == split.train_end + 1
    assert split.n_val == split.val_end - split.train_end
    assert split.n_test == split.test_end - split.val_end
    assert split.total_n == split.test_end + 1


def test_purged_split_total_n_still_matches_last_index():
    split = compute_split_boundaries(200)
    purged = compute_purged_split(split, purge_train_bars=5)
    assert purged.total_n == purged.test_end + 1


# ---------------------------------------------------------------------------
# LightGBM objective-specific target validation
# ---------------------------------------------------------------------------

def test_lightgbm_poisson_rejects_negative_targets():
    from atlas.ml.lightgbm.regressor import validate_regression_targets

    with pytest.raises(ValueError, match="non-negative"):
        validate_regression_targets(np.array([0.1, -0.2, 0.3]), "poisson")


def test_lightgbm_gamma_rejects_zero_targets():
    from atlas.ml.lightgbm.regressor import validate_regression_targets

    with pytest.raises(ValueError, match="strictly positive"):
        validate_regression_targets(np.array([0.1, 0.0, 0.3]), "gamma")


def test_lightgbm_mape_rejects_zero_targets():
    from atlas.ml.lightgbm.regressor import validate_regression_targets

    with pytest.raises(ValueError, match="MAPE"):
        validate_regression_targets(np.array([0.1, 0.0, 0.3]), "regression", "mape")


def test_lightgbm_mape_metric_rejects_zero_targets():
    from atlas.ml.lightgbm.regressor import validate_regression_targets

    with pytest.raises(ValueError, match="MAPE"):
        validate_regression_targets(
            np.array([0.1, 0.0, 0.3]), "regression", ["rmse", "mape"]
        )


def test_lightgbm_objective_target_validation_accepts_valid_domains():
    from atlas.ml.lightgbm.regressor import validate_regression_targets

    values = np.array([0.1, 0.2, 0.3])
    validate_regression_targets(values, "poisson")
    validate_regression_targets(values, "gamma")
    validate_regression_targets(values, "regression", "rmse")


def test_lightgbm_trainer_fit_rejects_invalid_poisson_targets():
    pytest.importorskip("lightgbm")
    from atlas.ml.lightgbm.config import LightGBMConfig
    from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor

    X = np.random.default_rng(0).normal(size=(60, 3))
    y = np.linspace(-0.1, 0.2, 60)
    regressor = LightGBMReturnRegressor()
    with pytest.raises(ValueError, match="non-negative"):
        regressor.fit(X, y, LightGBMConfig(objective="poisson", n_estimators=5))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run_cli(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    script = (
        "import sys\n"
        "sys.argv = ['atlas'] + sys.argv[1:]\n"
        "from atlas.cli import main\n"
        "raise SystemExit(main())\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_cli_calibration_and_registry_commands(tmp_path):
    pytest.importorskip("lightgbm")
    storage = str(tmp_path / "artifacts")

    info = _run_cli(["ml", "calibration", "info", "--storage-dir", storage])
    assert info.returncode == 0, info.stderr
    assert "INSUFFICIENT_EVIDENCE" in info.stdout
    assert "ATLAS research default thresholds" in info.stdout

    train = _run_cli(
        [
            "ml",
            "lightgbm",
            "train",
            "classifier",
            "TEST/USD",
            "--bars",
            "700",
            "--n-estimators",
            "20",
            "--storage-dir",
            storage,
        ]
    )
    assert train.returncode == 0, train.stderr
    model_id = next(
        line.split(":", 1)[1].strip()
        for line in train.stdout.splitlines()
        if line.startswith("Model ID:")
    )
    assert model_id

    fit = _run_cli(
        [
            "ml",
            "calibration",
            "fit",
            model_id,
            "--storage-dir",
            storage,
            "--min-calibration-samples",
            "25",
            "--min-samples-per-class",
            "5",
            "--min-evaluation-samples",
            "20",
            "--min-brier-improvement",
            "0.0",
            "--max-ece",
            "1.0",
            "--max-mce",
            "1.0",
            "--max-ece-dispersion",
            "10.0",
        ]
    )
    assert fit.returncode == 0, fit.stderr
    assert "Calibration ID:" in fit.stdout
    calibration_id = next(
        line.split(":", 1)[1].strip()
        for line in fit.stdout.splitlines()
        if line.startswith("Calibration ID:")
    )
    assert "Production eligible: False" in fit.stdout

    evaluated = _run_cli(
        [
            "ml",
            "calibration",
            "evaluate",
            model_id,
            "--storage-dir",
            storage,
            "--min-evaluation-samples",
            "20",
            "--max-ece",
            "1.0",
            "--max-mce",
            "1.0",
            "--max-ece-dispersion",
            "10.0",
        ]
    )
    assert evaluated.returncode == 0, evaluated.stderr
    assert "RAW PROBABILITIES" in evaluated.stdout
    assert "CALIBRATED PROBABILITIES" in evaluated.stdout

    inspected = _run_cli(
        ["ml", "calibration", "inspect", calibration_id, "--storage-dir", storage]
    )
    assert inspected.returncode == 0, inspected.stderr
    assert "Integrity verified: True" in inspected.stdout

    listing = _run_cli(["ml", "registry", "list", "--storage-dir", storage])
    assert listing.returncode == 0, listing.stderr
    assert model_id in listing.stdout

    model_inspect = _run_cli(
        ["ml", "registry", "inspect", model_id, "--storage-dir", storage]
    )
    assert model_inspect.returncode == 0, model_inspect.stderr
    assert "production eligible: False" in model_inspect.stdout

    history = _run_cli(
        ["ml", "registry", "history", model_id, "--storage-dir", storage]
    )
    assert history.returncode == 0, history.stderr
    assert "calibration" in history.stdout
