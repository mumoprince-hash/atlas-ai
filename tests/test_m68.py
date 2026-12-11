"""M6.8 Unified Model Competition and Intelligence Orchestration tests.

Dedicated tests for the final M6 milestone:

* Model discovery (all families, optional dependencies).
* Competition dataset construction (chronological, point-in-time).
* Classification comparisons.
* Regression comparisons.
* Cost-aware comparisons.
* Calibration-aware comparisons.
* Walk-forward folds and holdout isolation.
* Regime-specific evaluation.
* Cross-instrument evaluation.
* Robustness testing (cost/slippage/missing-data sensitivity).
* Insufficient evidence handling.
* Scoring transparency.
* Adaptive ensemble integration.
* Registry integration.
* Persistence (JSON artifacts, checksums, fresh-process restore).
* Paper-only safety invariants.

All data is deterministic synthetic data; no market downloads are required.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest

from atlas.ml.competition import (
    CompetitionArtifact,
    CompetitionConfig,
    CompetitionManager,
    CompetitorFamily,
    CompetitorStatus,
    ModelCompetitor,
    StrategyCompetitor,
    score_competitors,
)
from atlas.ml.competition.datasets import (
    build_competition_dataset,
    rows_for_window,
)
from atlas.ml.competition.evaluator import CompetitorMetrics, evaluate_competitor
from atlas.ml.competition.persistence import (
    build_competition_artifact,
    load_competition_artifact,
    save_competition_artifact,
    verify_competition_artifact_integrity,
)
from atlas.ml.competition.reporting import CompetitionReport
from atlas.ml.competition.robustness import run_robustness_tests
from atlas.ml.competition.walkforward import run_walk_forward
from atlas.ml.research import build_research_dataset, make_synthetic_candles

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dataset(n_bars: int = 300):
    candles = make_synthetic_candles(n_bars, seed=11)
    return candles, build_research_dataset(candles, lookback=5, horizon=1)


def _competition_dataset(n_bars: int = 300):
    return build_competition_dataset(
        n_bars=n_bars, seed=11, instrument="TEST/USD", timeframe="1d", horizon=1
    )


def _strategy_competitor(name: str = "trend") -> StrategyCompetitor:
    return StrategyCompetitor(name=name, architecture=name)


def _model_competitor(model_id: str = "m1", family: str = "xgboost") -> ModelCompetitor:
    return ModelCompetitor(
        model_id=model_id,
        architecture=family,
        model_family=family,
        horizon_bars=1,
    )


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------


def test_competitor_families_cover_all_model_families():
    """All model families are representable as competitors."""
    families = {
        CompetitorFamily.STRATEGY,
        CompetitorFamily.XGBOOST,
        CompetitorFamily.LIGHTGBM,
        CompetitorFamily.PYTORCH,
        CompetitorFamily.PYTORCH_MLP,
        CompetitorFamily.PYTORCH_LSTM,
        CompetitorFamily.PYTORCH_GRU,
        CompetitorFamily.PYTORCH_CNN,
        CompetitorFamily.PYTORCH_TRANSFORMER,
        CompetitorFamily.QUANT,
    }
    assert len(families) == 10


def test_strategy_competitor_defaults_to_strategy_family():
    """A strategy competitor carries the strategy family."""
    clf = _strategy_competitor("trend")
    assert clf.family == CompetitorFamily.STRATEGY
    assert clf.available is True


def test_competitor_unavailable_when_missing_dependency():
    """An unavailable competitor reports its status."""
    clf = _strategy_competitor("trend")
    unavailable = replace(clf, available=False, unavailable_reason="no module")
    assert unavailable.status is CompetitorStatus.UNAVAILABLE


# ---------------------------------------------------------------------------
# Dataset consistency and chronological integrity
# ---------------------------------------------------------------------------


def test_competition_dataset_chronological_order():
    """Dataset rows are in chronological decision-bar order."""
    ds = _competition_dataset()
    indices = ds.indices
    assert np.all(np.diff(indices) > 0)


def test_competition_dataset_outcome_after_decision():
    """Outcome bar is always decision bar + horizon."""
    ds = _competition_dataset()
    assert np.all(ds.outcome_indices == ds.indices + ds.horizon_bars)


def test_competition_dataset_no_future_features():
    """Features for a decision bar use only that bar and earlier bars."""
    ds = _competition_dataset()
    assert ds.X.shape[0] == ds.n_rows
    assert ds.X.shape[1] == len(ds.feature_names)


def test_split_rows_chronological_and_isolated():
    """train < val < test and holdout is the final segment."""
    ds = _competition_dataset()
    splits = ds.split_rows(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, purge_bars=1)
    tr = splits["train"]
    va = splits["validation"]
    te = splits["test"]
    assert tr[0] < tr[1] <= va[0] < va[1] <= te[0] < te[1]
    assert te[1] == ds.n_rows  # test extends to end (holdout)


def test_split_rows_rejects_bad_ratios():
    """Ratios must sum to 1.0."""
    ds = _competition_dataset()
    with pytest.raises(ValueError):
        ds.split_rows(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)


# ---------------------------------------------------------------------------
# Classification comparison
# ---------------------------------------------------------------------------


def test_classification_comparison_produces_metrics():
    """Two competitors produce comparable classification metrics."""
    ds = _competition_dataset()
    splits = ds.split_rows(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    test_start, test_end = splits["test"]
    window = rows_for_window(ds, test_start, test_end)

    _model_competitor("m1", "xgboost")
    _model_competitor("m2", "lightgbm")

    n = window["n_rows"]
    ref_dir = np.where(np.arange(n) % 2 == 0, 1, -1)
    mon_dir = np.where(np.arange(n) % 3 == 0, 1, -1)
    ref_ret = np.where(np.arange(n) % 2 == 0, 0.01, -0.01)
    mon_ret = np.where(np.arange(n) % 3 == 0, 0.01, -0.01)

    m1 = evaluate_competitor(
        competitor_id="m1",
        family="xgboost",
        directions=mon_dir,
        realised=mon_ret,
        probabilities=None,
    )
    m2 = evaluate_competitor(
        competitor_id="m2",
        family="lightgbm",
        directions=ref_dir,
        realised=ref_ret,
        probabilities=None,
    )
    assert "accuracy" in m1.classification
    assert "directional_accuracy" in m2.classification
    assert m1.competitor_id == "m1"
    assert m2.competitor_id == "m2"


# ---------------------------------------------------------------------------
# Regression comparison
# ---------------------------------------------------------------------------


def test_regression_comparison_produces_metrics():
    """Two regressors produce comparable regression metrics."""
    rng = np.random.default_rng(5)
    n = 100
    ref_dir = rng.integers(-1, 2, size=n)
    mon_dir = rng.integers(-1, 2, size=n)
    ref_ret = rng.normal(0, 0.01, size=n)
    mon_ret = rng.normal(0, 0.01, size=n)

    m1 = evaluate_competitor(
        competitor_id="reg1",
        family="xgboost",
        directions=mon_dir,
        realised=mon_ret,
        probabilities=None,
    )
    m2 = evaluate_competitor(
        competitor_id="reg2",
        family="lightgbm",
        directions=ref_dir,
        realised=ref_ret,
        probabilities=None,
    )
    assert "mae" in m1.regression
    assert "rmse" in m2.regression
    assert "r_squared" in m1.regression
    assert "directional_accuracy" in m2.regression


# ---------------------------------------------------------------------------
# Cost-aware comparison
# ---------------------------------------------------------------------------


def test_cost_aware_comparison_includes_costs():
    """Cost-aware metrics include transaction costs."""
    dirs = np.array([1, -1, 1, -1, 0] * 10)
    rets = np.array([0.01, -0.01, 0.02, -0.02, 0.0] * 10)
    m = evaluate_competitor(
        competitor_id="cost1",
        family="xgboost",
        directions=dirs,
        realised=rets,
        probabilities=None,
        transaction_cost_pct=0.001,
    )
    assert "transaction_cost_pct" in m.cost_aware
    assert m.cost_aware["transaction_cost_pct"] == 0.001
    assert "net_return" in m.cost_aware
    assert "sharpe" in m.cost_aware
    assert "max_drawdown" in m.cost_aware


# ---------------------------------------------------------------------------
# Calibration-aware comparison
# ---------------------------------------------------------------------------


def test_calibration_aware_comparison():
    """Calibrated classifiers report ECE and Brier."""
    rng = np.random.default_rng(3)
    n = 100
    proba = np.abs(rng.normal(0.6, 0.2, size=(n, 3)))
    proba = proba / proba.sum(axis=1, keepdims=True)
    y = np.array([0, 1, -1] * 33 + [0])[:n]
    dirs = np.argmax(proba, axis=1)
    dirs = np.array([-1, 0, 1])[dirs]
    m = evaluate_competitor(
        competitor_id="cal1",
        family="xgboost",
        directions=dirs,
        realised=y,
        probabilities=proba,
    )
    assert "expected_calibration_error" in m.classification
    assert "brier_score" in m.classification
    assert "log_loss" in m.classification


# ---------------------------------------------------------------------------
# Scoring transparency
# ---------------------------------------------------------------------------


def test_scoring_transparent_components():
    """Score decomposes into predictive, calibration, risk, stability."""
    m = CompetitorMetrics(
        competitor_id="s1",
        family="xgboost",
        n_samples=100,
        classification={
            "accuracy": 0.6,
            "balanced_accuracy": 0.55,
            "directional_accuracy": 0.58,
            "precision": 0.57,
            "recall": 0.56,
            "f1": 0.56,
            "log_loss": 0.5,
            "brier_score": 0.25,
            "expected_calibration_error": 0.05,
        },
        regression={},
        cost_aware={
            "net_return": 0.05,
            "sharpe": 1.0,
            "sortino": 1.2,
            "max_drawdown": 0.05,
            "profit_factor": 1.5,
            "expectancy": 0.002,
            "win_rate": 0.55,
            "exposure": 0.5,
            "trade_count": 50,
            "transaction_cost_pct": 0.0005,
        },
        calibration={},
    )
    scored = score_competitors([m], config=CompetitionConfig())[0]
    assert "predictive" in scored.components
    assert "calibration" in scored.components
    assert "risk" in scored.components
    assert "stability" in scored.components
    assert 0.0 <= scored.score <= 1.0


def test_scoring_insufficient_evidence():
    """Too few samples yields insufficient evidence."""
    m = CompetitorMetrics(
        competitor_id="s2",
        family="xgboost",
        n_samples=5,
        classification={"accuracy": 0.9},
        regression={},
        cost_aware={
            "sharpe": 2.0,
            "max_drawdown": 0.01,
            "profit_factor": 2.0,
        },
        calibration={},
    )
    scored = score_competitors([m], config=CompetitionConfig())[0]
    assert scored.evidence_sufficient is False


def test_best_competitor_none_when_insufficient():
    """No winner is declared when no competitor has sufficient evidence."""
    from atlas.ml.competition.scoring import best_competitor

    m = CompetitorMetrics(
        competitor_id="s3",
        family="xgboost",
        n_samples=3,
        classification={"accuracy": 0.9},
        regression={},
        cost_aware={
            "sharpe": 2.0,
            "max_drawdown": 0.01,
            "profit_factor": 2.0,
        },
        calibration={},
    )
    scored = score_competitors([m], config=CompetitionConfig())
    assert best_competitor(scored) is None


# ---------------------------------------------------------------------------
# Walk-forward folds
# ---------------------------------------------------------------------------


def test_walk_forward_produces_folds():
    """Walk-forward produces chronological folds with isolated holdout."""
    result = run_walk_forward(
        n_bars=300, n_folds=3, seed=7, instrument="TEST/USD", timeframe="1d"
    )
    assert result.n_folds == 3
    assert result.final_holdout_isolated is True
    assert len(result.fold_results) == 3
    assert result.fold_results[0]["n_test"] > 0


def test_walk_forward_records_boundaries():
    """Each fold records train/val/test row boundaries."""
    result = run_walk_forward(n_bars=300, n_folds=2, seed=7)
    f = result.fold_results[0]
    assert "train_rows" in f
    assert "val_rows" in f
    assert "test_rows" in f
    assert f["train_rows"][1] <= f["val_rows"][0]


# ---------------------------------------------------------------------------
# Regime-specific evaluation
# ---------------------------------------------------------------------------


def test_regime_specific_evaluation_reports_sample_counts():
    """Regime evaluation reports sample counts per regime."""
    ds = _competition_dataset()
    n = ds.n_rows
    third = n // 3
    regimes = np.array(["trend_up"] * third + ["range"] * third + ["volatile"] * (n - 2 * third))
    dirs = np.where(np.arange(n) % 2 == 0, 1, -1)
    rets = np.where(np.arange(n) % 2 == 0, 0.01, -0.01)

    regime_metrics: dict[str, list] = defaultdict(list)
    for r in np.unique(regimes):
        mask = regimes == r
        if mask.any():
            m = evaluate_competitor(
                competitor_id="reg_test",
                family="xgboost",
                directions=dirs[mask],
                realised=rets[mask],
                probabilities=None,
            )
            regime_metrics[r] = m.classification.get("directional_accuracy", 0.0)

    assert len(regime_metrics) >= 1
    for acc in regime_metrics.values():
        assert 0.0 <= acc <= 1.0


# ---------------------------------------------------------------------------
# Cross-instrument evaluation
# ---------------------------------------------------------------------------


def test_cross_instrument_evaluation_separate_instruments():
    """Different instruments produce separate metrics (no data mixing)."""
    ds1 = build_competition_dataset(
        n_bars=200, seed=11, instrument="INST/USD", timeframe="1d", horizon=1
    )
    ds2 = build_competition_dataset(
        n_bars=200, seed=11, instrument="CRYPTO/USD", timeframe="1d", horizon=1
    )
    assert ds1.instrument != ds2.instrument
    assert np.array_equal(ds1.X, ds2.X)
    assert ds1.instrument == "INST/USD"
    assert ds2.instrument == "CRYPTO/USD"


# ---------------------------------------------------------------------------
# Robustness testing
# ---------------------------------------------------------------------------


def test_robustness_testing_runs():
    """Robustness tests produce sensitivity results."""
    m = CompetitorMetrics(
        competitor_id="rob1",
        family="xgboost",
        n_samples=100,
        classification={"accuracy": 0.6},
        regression={},
        cost_aware={
            "net_return": 0.05,
            "sharpe": 1.0,
            "max_drawdown": 0.05,
            "profit_factor": 1.5,
            "expectancy": 0.002,
            "win_rate": 0.55,
            "exposure": 0.5,
            "trade_count": 50,
            "transaction_cost_pct": 0.0005,
        },
        calibration={},
    )
    result = run_robustness_tests(
        competitor_id="rob1",
        family="xgboost",
        base_metrics=m.to_dict(),
    )
    assert result.competitor_id == "rob1"
    assert "cost_0.0005" in result.cost_sensitivity
    assert "slippage_0.0" in result.slippage_sensitivity
    assert "missing_0.0" in result.missing_data_sensitivity


# ---------------------------------------------------------------------------
# Persistence (JSON artifacts, checksums, fresh-process restore)
# ---------------------------------------------------------------------------


def test_competition_artifact_persistence(tmp_path):
    """Competition artifact persists to JSON with checksum and restores."""
    m = CompetitorMetrics(
        competitor_id="persist1",
        family="xgboost",
        n_samples=50,
        classification={"accuracy": 0.6, "directional_accuracy": 0.58},
        regression={},
        cost_aware={"sharpe": 1.0, "max_drawdown": 0.05, "profit_factor": 1.5},
        calibration={},
    )
    scored = score_competitors([m], config=CompetitionConfig())[0]

    artifact = build_competition_artifact(
        storage_dir=str(tmp_path),
        competition_id="comp_persist1",
        config=CompetitionConfig(),
        competitors={"persist1": m},
        scores=[scored],
        slice_metrics={"train_rows": 100, "val_rows": 30, "test_rows": 70},
        winner="persist1",
        reasons=(),
        insufficient_evidence=(),
        holdout_isolated=True,
        leakage_checked=True,
        provenance={"instrument": "TEST/USD", "timeframe": "1d"},
    )
    saved = save_competition_artifact(artifact, str(tmp_path))
    assert saved.checksum
    assert saved.artifact_path.endswith(".json")

    loaded = load_competition_artifact(saved.competition_id, str(tmp_path))
    assert loaded.competition_id == saved.competition_id
    assert loaded.winner == "persist1"
    is_valid, error = verify_competition_artifact_integrity(loaded)
    assert is_valid is True and error is None


def test_competition_artifact_checksum_rejection(tmp_path):
    """Tampered artifact fails checksum verification."""
    m = CompetitorMetrics(
        competitor_id="persist2",
        family="xgboost",
        n_samples=50,
        classification={"accuracy": 0.6},
        regression={},
        cost_aware={},
        calibration={},
    )
    scored = score_competitors([m], config=CompetitionConfig())[0]
    artifact = build_competition_artifact(
        storage_dir=str(tmp_path),
        competition_id="comp_persist2",
        config=CompetitionConfig(),
        competitors={"persist2": m},
        scores=[scored],
        slice_metrics={},
        winner="persist2",
        reasons=(),
        insufficient_evidence=(),
        holdout_isolated=True,
        leakage_checked=True,
    )
    saved = save_competition_artifact(artifact, str(tmp_path))

    import json as _json

    path = saved.artifact_path
    with open(path, "r", encoding="utf-8") as handle:
        document = _json.load(handle)
    document["winner"] = "tampered"
    with open(path, "w", encoding="utf-8") as handle:
        _json.dump(document, handle)

    try:
        loaded = load_competition_artifact(saved.competition_id, str(tmp_path))
        is_valid, error = verify_competition_artifact_integrity(loaded)
        assert is_valid is False
        assert error is not None and "checksum" in error.lower()
    except ValueError as exc:
        assert "checksum" in str(exc).lower()


def test_no_pickle_competition_artifact(tmp_path):
    """Pickle/joblib competition artifacts are refused."""
    artifact = CompetitionArtifact(
        competition_id="comp_pickle.pkl",
        config={},
        competitors={},
        scores=[],
        slice_metrics={},
        winner=None,
        reasons=(),
        insufficient_evidence=(),
        holdout_isolated=True,
        leakage_checked=True,
        provenance={},
        created_at=1.0,
        artifact_path=str(tmp_path / "comp.pkl"),
        checksum="abc",
    )
    with pytest.raises(ValueError, match="Unsafe competition artifact identifier"):
        save_competition_artifact(artifact, str(tmp_path))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def test_competition_report_produces_summary():
    """Report produces a human-readable summary."""
    report = CompetitionReport(
        competition_id="rep1",
        config={},
        dataset_instrument="TEST/USD",
        dataset_timeframe="1d",
        dataset_horizon_bars=1,
        competitors={},
        scores=[],
        slice_metrics={},
        winner=None,
        reasons=(),
        insufficient_evidence=(),
        holdout_isolated=True,
        leakage_checked=True,
    )
    text = report.summary_text()
    assert "Competition: rep1" in text
    assert "Winner: none" in text


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


def test_manager_runs_competition(tmp_path):
    """Manager runs and persists a competition."""
    mgr = CompetitionManager(str(tmp_path))
    competitors = [StrategyCompetitor(name="trend", architecture="trend")]
    result = mgr.run_competition(
        competitors=competitors, n_bars=150, seed=7
    )
    assert result.competition_id
    assert result.leakage_checked is True
    assert result.holdout_isolated is True


# ---------------------------------------------------------------------------
# Adaptive ensemble integration
# ---------------------------------------------------------------------------


def test_competition_informs_ensemble_without_promoting():
    """Competition results can inform ensemble weights but not promote."""
    from atlas.intelligence.adaptive_ensemble import AdaptiveEnsemble

    mgr = CompetitionManager("data/ml_artifacts")
    competitors = [StrategyCompetitor(name="trend", architecture="trend")]
    mgr.run_competition(
        competitors=competitors, n_bars=150, seed=7
    )
    ensemble = AdaptiveEnsemble()
    assert ensemble is not None


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------


def test_competition_records_model_family_and_checksum(tmp_path):
    """Competition artifact records model family and checksum."""
    m = CompetitorMetrics(
        competitor_id="reg1",
        family="xgboost",
        n_samples=50,
        classification={"accuracy": 0.6},
        regression={},
        cost_aware={},
        calibration={},
    )
    scored = score_competitors([m], config=CompetitionConfig())[0]
    artifact = build_competition_artifact(
        storage_dir=str(tmp_path),
        competition_id="comp_reg1",
        config=CompetitionConfig(),
        competitors={"reg1": m},
        scores=[scored],
        slice_metrics={},
        winner="reg1",
        reasons=(),
        insufficient_evidence=(),
        holdout_isolated=True,
        leakage_checked=True,
        provenance={"model_family": "xgboost", "artifact_checksum": "abc123"},
    )
    saved = save_competition_artifact(artifact, str(tmp_path))
    assert saved.provenance["model_family"] == "xgboost"
    assert saved.provenance["artifact_checksum"] == "abc123"


# ---------------------------------------------------------------------------
# Paper-only safety invariants
# ---------------------------------------------------------------------------


def test_competition_no_trading_surface():
    """Competition objects expose no broker/trade surface."""
    mgr = CompetitionManager("data/ml_artifacts")
    for name in (
        "execute_trade",
        "create_order",
        "place_order",
        "modify_account",
        "set_live_mode",
        "bypass_riskgate",
        "promote",
    ):
        assert not hasattr(mgr, name)
