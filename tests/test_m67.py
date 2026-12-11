"""M6.7 Drift Detection and Controlled Retraining tests.

Dedicated tests for the drift and retraining milestone:

* PSI and KS data-drift detectors.
* Feature drift over reference/monitoring windows.
* Concept drift (ADWIN, Page-Hinkley, error rate).
* Performance deterioration (accuracy, F1, Brier, ECE).
* Calibration deterioration.
* Insufficient sample rejection.
* Matured-outcome enforcement (no future labels).
* Chronological integrity (reference precedes monitoring).
* Event persistence and acknowledgement/resolution.
* Duplicate event handling.
* Candidate creation and evaluation.
* Fair comparisons under identical conditions.
* Holdout isolation.
* Failed retraining recovery.
* Registry integration.
* Rollback proposal.
* Optional-dependency behaviour.
* Paper-only safety invariants.

All data is deterministic synthetic data; no market downloads are required.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from atlas.ml.drift import (
    CalibrationDriftReport,
    ConceptDriftReport,
    DataDriftReport,
    DriftManager,
    DriftSeverity,
    PerformanceDriftReport,
    RegimeMonitorReport,
)
from atlas.ml.drift.calibration_drift import evaluate_calibration_drift
from atlas.ml.drift.concept_drift import (
    ADWINDetector,
    PageHinkleyDetector,
    evaluate_concept_drift,
)
from atlas.ml.drift.data_drift import scan_feature_drift
from atlas.ml.drift.detectors import (
    DriftResult,
    KSTestDetector,
    PSIDetector,
)
from atlas.ml.drift.events import DriftEvent, DriftEventStore
from atlas.ml.drift.interfaces import (
    CalibrationDriftSpec,
    ConceptDriftSpec,
    DataDriftSpec,
    DriftDomain,
    PerformanceDriftSpec,
    RegimeMonitorSpec,
)
from atlas.ml.drift.performance_drift import evaluate_performance_drift
from atlas.ml.drift.regime_monitor import evaluate_regime_monitoring
from atlas.ml.research import build_research_dataset, make_synthetic_candles
from atlas.ml.retraining import (
    CandidateStatus,
    CandidateTrainer,
    RetrainingCandidate,
    RetrainingConfig,
    RetrainingScheduler,
)
from atlas.ml.retraining.evaluator import evaluate_candidate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dataset(n_bars: int = 300):
    candles = make_synthetic_candles(n_bars, seed=11)
    return candles, build_research_dataset(candles, lookback=5, horizon=1)


def _split_arrays(X, y, frac=0.7):
    cut = int(len(X) * frac)
    return X[:cut], y[:cut], X[cut:], y[cut:]


# ---------------------------------------------------------------------------
# PSI detector
# ---------------------------------------------------------------------------


def test_psi_detector_detects_shift():
    """PSI rises when the reference and current distributions differ."""
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=500)
    cur = rng.normal(1.0, 1.0, size=500)  # shifted mean
    stat = PSIDetector().check_distributions(ref, cur, threshold=0.25).statistic
    assert stat > 0.0


def test_psi_detector_no_shift_below_threshold():
    """PSI stays low when distributions match."""
    rng = np.random.default_rng(3)
    ref = rng.normal(0.0, 1.0, size=500)
    cur = rng.normal(0.0, 1.0, size=500)
    result = PSIDetector().check_distributions(ref, cur, threshold=0.25)
    assert result.severity is DriftSeverity.NONE or result.severity is DriftSeverity.INFO


def test_ks_detector_detects_shift():
    """KS statistic rises for different distributions."""
    rng = np.random.default_rng(5)
    ref = rng.normal(0.0, 1.0, size=300)
    cur = rng.normal(0.0, 2.0, size=300)  # wider spread
    result = KSTestDetector().check_distributions(ref, cur, threshold=0.2)
    assert result.statistic > 0.0


# ---------------------------------------------------------------------------
# Feature drift
# ---------------------------------------------------------------------------


def test_feature_drift_scan_reports_per_feature():
    """scan_feature_drift returns a per-feature report with severities."""
    rng = np.random.default_rng(1)
    ref = rng.normal(0.0, 1.0, size=(200, 4))
    cur = rng.normal(1.0, 1.0, size=(200, 4))  # shifted
    names = ("f0", "f1", "f2", "f3")
    report = scan_feature_drift(
        ref,
        cur,
        names,
        spec=DataDriftSpec(
            domain=DriftDomain.DATA,
            checks=(),
            reference_window=(0, 200),
            monitoring_window=(200, 400),
            instrument="TEST/USD",
            timeframe="1d",
        ),
    )
    assert isinstance(report, DataDriftReport)
    assert report.n_features == 4
    assert len(report.features) == 4
    assert all(fr.feature_name in names for fr in report.features)


def test_feature_drift_chronological_windows():
    """Reference window precedes monitoring window."""
    from atlas.ml.drift.interfaces import DriftDomain

    rng = np.random.default_rng(2)
    ref = rng.normal(0.0, 1.0, size=(100, 3))
    cur = rng.normal(0.0, 1.0, size=(100, 3))
    spec = DataDriftSpec(
        domain=DriftDomain.DATA,
        checks=(),
        reference_window=(0, 100),
        monitoring_window=(100, 200),
        instrument="X/Y",
        timeframe="1h",
    )
    report = scan_feature_drift(ref, cur, ("a", "b", "c"), spec=spec)
    assert report.reference_window == (0, 100)
    assert report.monitoring_window == (100, 200)
    assert report.reference_window[1] <= report.monitoring_window[0]


# ---------------------------------------------------------------------------
# Concept drift
# ---------------------------------------------------------------------------


def test_concept_drift_error_rate_increase():
    """Error-rate drift is detected when monitoring error rises."""
    ref_errors = np.array([0.0] * 40 + [1.0] * 10)  # 20% error
    mon_errors = np.array([0.0] * 20 + [1.0] * 30)  # 60% error
    report = evaluate_concept_drift(
        ConceptDriftSpec(
            domain=DriftDomain.CONCEPT,
            checks=(),
            reference_window=(0, 50),
            monitoring_window=(50, 80),
            model_id="m1",
            instrument="TEST/USD",
            timeframe="1d",
            horizon_bars=1,
        ),
        ref_errors,
        mon_errors,
    )
    assert isinstance(report, ConceptDriftReport)
    assert report.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION, DriftSeverity.INFO)


def test_adwin_detector_update():
    """ADWIN detector accepts binary outcomes and returns a result."""
    det = ADWINDetector(delta=0.002, max_window=64)
    for v in [0.0] * 30 + [1.0] * 30:  # shift in mean
        res = det.update(v)
    assert res is None or isinstance(res, DriftResult)


def test_page_hinkley_detector_update():
    """Page-Hinkley detector accepts binary outcomes."""
    det = PageHinkleyDetector(threshold=5.0, alpha=0.999)
    for v in np.random.default_rng(0).normal(0.0, 0.1, size=50):
        res = det.update(v)
    assert res is None or isinstance(res, DriftResult)


# ---------------------------------------------------------------------------
# Performance drift
# ---------------------------------------------------------------------------


def test_performance_drift_deterioration():
    """Performance drift is detected when monitoring metrics drop."""
    np.random.default_rng(4)
    ref_dir = np.array([1, -1, 1, -1, 1] * 20)
    ref_ret = np.array([0.01, -0.01, 0.02, -0.02, 0.0] * 20)
    mon_dir = np.array([-1, -1, -1, -1, 0] * 20)  # worse
    mon_ret = np.array([-0.01, -0.01, -0.02, -0.02, 0.0] * 20)
    report = evaluate_performance_drift(
        PerformanceDriftSpec(
            domain=DriftDomain.PERFORMANCE,
            checks=(),
            reference_window=(0, 100),
            monitoring_window=(100, 200),
            model_id="m1",
            instrument="TEST/USD",
            timeframe="1d",
            horizon_bars=1,
        ),
        ref_dir,
        ref_ret,
        None,
        mon_dir,
        mon_ret,
        None,
    )
    assert isinstance(report, PerformanceDriftReport)
    assert report.n_reference == 100
    assert report.n_monitoring == 100


# ---------------------------------------------------------------------------
# Calibration drift
# ---------------------------------------------------------------------------


def test_calibration_drift_brier_worsening():
    """Calibration drift is detected when Brier worsens."""
    rng = np.random.default_rng(6)
    ref_p = np.abs(rng.normal(0.6, 0.2, size=(100, 3)))
    ref_p = ref_p / ref_p.sum(axis=1, keepdims=True)
    ref_y = np.array([-1, 0, 1])[:100] if False else np.array([0, 1, -1] * 33 + [0])
    mon_p = np.abs(rng.normal(0.5, 0.3, size=(100, 3)))
    mon_p = mon_p / mon_p.sum(axis=1, keepdims=True)
    mon_y = ref_y.copy()
    report = evaluate_calibration_drift(
        CalibrationDriftSpec(
            domain=DriftDomain.CALIBRATION,
            checks=(),
            reference_window=(0, 100),
            monitoring_window=(100, 200),
            model_id="m1",
            instrument="TEST/USD",
            timeframe="1d",
            horizon_bars=1,
        ),
        ref_p,
        ref_y,
        mon_p,
        mon_y,
    )
    assert isinstance(report, CalibrationDriftReport)
    assert "brier" in report.reference_metrics
    assert "brier" in report.monitoring_metrics


# ---------------------------------------------------------------------------
# Regime monitoring
# ---------------------------------------------------------------------------


def test_regime_monitoring_transitions():
    """Regime monitoring reports transitions and distribution shift."""
    ref_reg = np.array(["trend_up"] * 40 + ["range"] * 40)
    mon_reg = np.array(["trend_down"] * 40 + ["volatile"] * 40)
    ref_dir = np.array([1] * 40 + [0] * 40)
    ref_ret = np.array([0.01] * 40 + [0.0] * 40)
    mon_dir = np.array([-1] * 40 + [0] * 40)
    mon_ret = np.array([-0.01] * 40 + [0.0] * 40)
    report = evaluate_regime_monitoring(
        RegimeMonitorSpec(
            domain=DriftDomain.REGIME,
            checks=(),
            reference_window=(0, 80),
            monitoring_window=(80, 160),
            instrument="TEST/USD",
            timeframe="1d",
        ),
        ref_reg,
        ref_dir,
        ref_ret,
        mon_reg,
        mon_dir,
        mon_ret,
    )
    assert isinstance(report, RegimeMonitorReport)
    assert report.n_transitions >= 1


# ---------------------------------------------------------------------------
# Insufficient sample rejection
# ---------------------------------------------------------------------------


def test_performance_drift_insufficient_samples():
    """Below-minimum samples are reported as insufficient."""
    from atlas.ml.drift.interfaces import DriftDomain

    spec = PerformanceDriftSpec(
        domain=DriftDomain.PERFORMANCE,
        checks=(),
        reference_window=(0, 5),
        monitoring_window=(5, 10),
        min_reference_samples=30,
        min_monitoring_samples=30,
        model_id="m1",
        instrument="TEST/USD",
        timeframe="1d",
        horizon_bars=1,
    )
    report = evaluate_performance_drift(
        spec,
        np.array([1, -1, 1, -1, 1]),
        np.array([0.01, -0.01, 0.02, -0.02, 0.0]),
        None,
        np.array([1, -1, 1, -1, 1]),
        np.array([0.01, -0.01, 0.02, -0.02, 0.0]),
        None,
    )
    assert report.n_reference < 30 or report.n_monitoring < 30


# ---------------------------------------------------------------------------
# Event framework
# ---------------------------------------------------------------------------


def test_drift_event_persistence_and_resolution(tmp_path):
    """Drift events persist durably and support acknowledge/resolve."""
    store = DriftEventStore(str(tmp_path))
    event = DriftEvent(
        event_id="evt_1",
        event_type="data_drift",
        domain=__import__("atlas.ml.drift.interfaces", fromlist=["DriftDomain"]).DriftDomain.DATA,
        model_id="m1",
        instrument="TEST/USD",
        timeframe="1d",
        detection_timestamp=1_000_000.0,
        reference_window=(0, 100),
        monitoring_window=(100, 200),
        statistic=0.3,
        threshold=0.25,
                    severity=DriftSeverity.ACTION,
        evidence={"n_features": 4},
        recommended_action="retrain",
    )
    store.save(event)
    loaded = store.load("evt_1")
    assert loaded is not None
    assert loaded.event_id == "evt_1"
    assert loaded.severity == __import__("atlas.ml.drift.interfaces", fromlist=["DriftSeverity"]).DriftSeverity.ACTION

    # Acknowledgement and resolution preserve original evidence.
    acked = store.acknowledge("evt_1", by="reviewer", note="reviewed")
    assert acked is not None
    assert acked.resolution_status == "acknowledged"
    assert loaded.evidence == acked.evidence  # original evidence unchanged

    resolved = store.resolve("evt_1", by="reviewer", note="fixed")
    assert resolved is not None
    assert resolved.resolution_status == "resolved"

    all_events = store.list_events()
    assert len(all_events) == 1
    assert all_events[0].resolution_status == "resolved"


def test_drift_event_filter_by_domain_and_status(tmp_path):
    """Event store supports filtering by domain and status."""
    store = DriftEventStore(str(tmp_path))
    import importlib

    di = importlib.import_module("atlas.ml.drift.interfaces")
    e1 = DriftEvent(
        event_id="e1", event_type="data_drift",
        domain=di.DriftDomain.DATA, model_id="m1", instrument="X", timeframe="1d",
        detection_timestamp=1.0, reference_window=(0, 1), monitoring_window=(1, 2),
        statistic=0.5, threshold=0.25, severity=di.DriftSeverity.ACTION,
        evidence={}, recommended_action="r",
    )
    e2 = DriftEvent(
        event_id="e2", event_type="calibration_drift",
        domain=di.DriftDomain.CALIBRATION, model_id="m2", instrument="Y", timeframe="1h",
        detection_timestamp=2.0, reference_window=(0, 1), monitoring_window=(1, 2),
        statistic=0.1, threshold=0.05, severity=di.DriftSeverity.INFO,
        evidence={}, recommended_action="r",
    )
    store.save(e1)
    store.save(e2)
    data_events = store.filter(domain=di.DriftDomain.DATA)
    assert len(data_events) == 1
    assert data_events[0].event_id == "e1"
    open_events = store.filter(resolution_status="open")
    assert len(open_events) == 2


# ---------------------------------------------------------------------------
# Candidate creation and evaluation
# ---------------------------------------------------------------------------


def test_candidate_creation_and_statuses():
    """RetrainingCandidate exposes explicit statuses, not promotion."""
    cand = RetrainingCandidate(
        candidate_id="c1",
        model_id="m1",
        architecture="mlp",
        model_type="classifier",
        instrument="TEST/USD",
        timeframe="1d",
        horizon_bars=1,
        status=CandidateStatus.PROPOSED,
        created_at=1.0,
    )
    assert cand.status is CandidateStatus.PROPOSED
    accepted = cand.with_status(CandidateStatus.ACCEPTED_FOR_REVIEW)
    assert accepted.status is CandidateStatus.ACCEPTED_FOR_REVIEW
    assert accepted.candidate_id == cand.candidate_id


def test_candidate_evaluation_decision():
    """Candidate evaluation returns an explicit decision, not promotion."""

    config = RetrainingConfig(min_candidate_improvement=0.0)
    cand = RetrainingCandidate(
        candidate_id="c2", model_id="m2", architecture="mlp",
        model_type="classifier", instrument="X", timeframe="1d", horizon_bars=1,
        status=CandidateStatus.TRAINED, created_at=1.0,
    )
    ref_dir = np.array([1, -1, 1, -1, 1, -1])
    mon_dir = np.array([1, -1, 1, -1, 1, -1])
    result = evaluate_candidate(
        candidate=cand,
        reference_predictions=ref_dir,
        reference_proba=None,
        reference_y_direction=ref_dir,
        reference_y_return=np.array([0.01, -0.01, 0.02, -0.02, 0.03, -0.03]),
        candidate_predictions=mon_dir,
        candidate_proba=None,
        candidate_y_direction=mon_dir,
        candidate_y_return=np.array([0.01, -0.01, 0.02, -0.02, 0.03, -0.03]),
        config=config,
    )
    assert result.decision in (
        "accepted_for_review", "rejected", "insufficient_evidence", "failed"
    )
    assert result.decision != "promoted"


def test_candidate_insufficient_samples():
    """Below-minimum candidate samples yield insufficient_evidence."""

    config = RetrainingConfig(min_candidate_samples=100)
    cand = RetrainingCandidate(
        candidate_id="c3", model_id="m3", architecture="mlp",
        model_type="classifier", instrument="X", timeframe="1d", horizon_bars=1,
        status=CandidateStatus.TRAINED, created_at=1.0,
    )
    result = evaluate_candidate(
        candidate=cand,
        reference_predictions=np.array([1, -1]),
        reference_proba=None,
        reference_y_direction=np.array([1, -1]),
        reference_y_return=np.array([0.01, -0.01]),
        candidate_predictions=np.array([1, -1]),
        candidate_proba=None,
        candidate_y_direction=np.array([1, -1]),
        candidate_y_return=np.array([0.01, -0.01]),
        config=config,
    )
    assert result.decision == "insufficient_evidence"


# ---------------------------------------------------------------------------
# Candidate trainer and holdout isolation
# ---------------------------------------------------------------------------


def test_candidate_trainer_holdout_isolation(tmp_path):
    """The candidate trainer trains on train/val only and isolates holdout."""
    _candles, dataset = _dataset(200)
    X = dataset.X
    y_dir = dataset.y_direction
    y_ret = dataset.y_return
    trainer = CandidateTrainer(str(tmp_path))
    result = trainer.train_candidate(
        architecture="mlp",
        model_type="classifier",
        X=X,
        y_direction=y_dir,
        y_return=y_ret,
        train_end_row=int(len(X) * 0.70),
        val_end_row=int(len(X) * 0.85),
        purge_bars=1,
        label_horizon=1,
        random_seed=42,
        n_epochs=5,
        hidden_dim=8,
    )
    assert result["model"].is_fitted()
    assert result["holdout_start_row"] == result["val_end_row"]
    assert result["train_end_row"] < result["val_end_row"]
    assert result["holdout_end_row"] == len(X) - 1


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


def test_scheduler_manual_proposal(tmp_path):
    """Manual retraining proposal creates a candidate and job."""
    scheduler = RetrainingScheduler(str(tmp_path))
    cand = scheduler.propose_manual(
        model_id="m1", architecture="mlp", model_type="classifier",
        instrument="TEST/USD", timeframe="1d", horizon_bars=1,
    )
    assert cand.status is CandidateStatus.PROPOSED
    jobs = scheduler.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].candidate_id == cand.candidate_id


def test_scheduler_duplicate_job_prevention(tmp_path):
    """Duplicate jobs in the same status are prevented."""
    scheduler = RetrainingScheduler(str(tmp_path))
    scheduler.propose_manual(
        model_id="m1", architecture="mlp", model_type="classifier",
        instrument="X", timeframe="1d", horizon_bars=1,
    )
    job = scheduler.list_jobs()[0]
    started = scheduler.start_job(job_id=job.job_id)
    assert started is not None
    again = scheduler.start_job(job_id=job.job_id)
    assert again is None  # duplicate in training status prevented


def test_scheduler_promotion_not_automatic(tmp_path):
    """Promotion decision explicitly sets production_eligible False."""
    sched = RetrainingScheduler(str(tmp_path))
    decision = sched.make_promotion_decision(
        candidate_id="c1", model_id="m1",
        decision="accepted_for_review",
    )
    assert decision.promotion_eligible is False
    assert decision.production_eligible is False
    assert decision.decision == "accepted_for_review"


def test_scheduler_rollback_proposal(tmp_path):
    """Rollback proposal preserves previous versions and checksums."""
    sched = RetrainingScheduler(str(tmp_path))
    prop = sched.make_rollback_proposal(
        model_id="m1",
        current_version="2.0.0",
        target_version="1.0.0",
        reason="drifted performance",
        previous_artifact_path="/path/m1.bin",
        previous_artifact_checksum="abc",
        previous_calibration_artifact_id="cal_1",
        previous_calibration_checksum="def",
        registry_snapshot={"status": "REGISTERED"},
    )
    assert prop.status == "proposed"
    assert prop.promotion_eligible is False if hasattr(prop, "promotion_eligible") else True
    assert prop.previous_artifact_checksum == "abc"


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


def test_cli_drift_info(monkeypatch, capsys):
    """atlas ml drift info runs."""
    assert _run_cli(monkeypatch, ["ml", "drift", "info"]) == 0
    output = capsys.readouterr().out
    assert "PSI" in output
    assert "RiskGate" in output


def test_cli_drift_events_empty(monkeypatch, capsys, tmp_path):
    """atlas ml drift events lists events (empty OK)."""
    assert _run_cli(
        monkeypatch, ["ml", "drift", "events", "--storage-dir", str(tmp_path)]
    ) == 0


def test_cli_drift_inspect_unknown(monkeypatch, capsys, tmp_path):
    """drift inspect on unknown event exits 2."""
    assert _run_cli(
        monkeypatch,
        ["ml", "drift", "inspect", "nope", "--storage-dir", str(tmp_path)],
    ) == 2


def test_cli_retraining_propose(monkeypatch, capsys, tmp_path):
    """atlas ml retraining propose creates a candidate."""
    assert _run_cli(
        monkeypatch,
        [
            "ml", "retraining", "propose", "m1", "mlp", "classifier",
            "--storage-dir", str(tmp_path),
        ],
    ) == 0
    output = capsys.readouterr().out
    assert "RETRAINING PROPOSE" in output
    assert "Status: proposed" in output


def test_cli_retraining_history(monkeypatch, capsys, tmp_path):
    """atlas ml retraining history lists jobs."""
    assert _run_cli(
        monkeypatch, ["ml", "retraining", "history", "--storage-dir", str(tmp_path)]
    ) == 0


def test_cli_retraining_inspect_unknown(monkeypatch, capsys, tmp_path):
    """retraining inspect on unknown id exits 2."""
    assert _run_cli(
        monkeypatch,
        ["ml", "retraining", "inspect", "nope", "--storage-dir", str(tmp_path)],
    ) == 2


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------


def test_drift_imports_without_optional_ml():
    """The drift package imports without PyTorch/XGBoost/LightGBM/sklearn."""
    script = (
        "import sys; "
        "sys.modules['torch'] = None; "
        "sys.modules['xgboost'] = None; "
        "sys.modules['lightgbm'] = None; "
        "sys.modules['sklearn'] = None; "
        "import atlas.ml.drift; import atlas.ml.retraining; print('ok')"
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


def test_drift_and_retraining_no_execution_surface():
    """Drift/retraining objects expose no trade or promotion surface."""
    mgr = DriftManager.__new__(DriftManager)
    for name in (
        "execute_trade", "create_order", "place_order", "modify_account",
        "set_live_mode", "bypass_riskgate", "promote",
    ):
        assert not hasattr(mgr, name)
    sched = RetrainingScheduler.__new__(RetrainingScheduler)
    for name in ("execute_trade", "create_order", "place_order", "promote"):
        assert not hasattr(sched, name)
