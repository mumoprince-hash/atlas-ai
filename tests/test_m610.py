from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from atlas.intelligence.base import Prediction
from atlas.intelligence.strategy_intelligence_manager import (
    StrategyIntelligenceManager,
)
from atlas.ledger import LedgerService, LedgerStore
from atlas.ledger.models import OutcomeStatus
from atlas.models import Candle


def _candles(symbol: str = "EUR/USD", n: int = 10, start: datetime | None = None, timeframe: str = "1d") -> list[Candle]:
    start = start or datetime(2026, 1, 1, tzinfo=UTC)
    out = []
    price = 100.0
    for i in range(n):
        ts = start + timedelta(days=i)
        o = price
        c = price + (1.0 if i % 2 == 0 else -0.5)
        out.append(Candle(symbol=symbol, timeframe=timeframe, timestamp=ts, open=o, high=max(o, c) + 0.2, low=min(o, c) - 0.2, close=c, volume=1000, source="test", asset_class="forex"))
        price = c
    return out


def _pred(ts: datetime, symbol="EUR/USD", timeframe="1d", direction=1, prob=0.7, conf=0.6, horizon=1, engine="technical") -> Prediction:
    return Prediction(symbol=symbol, timeframe=timeframe, engine=engine, direction=direction, probability=prob, confidence=conf, horizon_bars=horizon, rationale="test", as_of=ts, regime="trend", diagnostics={"x": 1.0})


def _svc(tmp_path: Path) -> LedgerService:
    return LedgerService(LedgerStore(tmp_path / "ledger.db"))


def test_prediction_creation_unique_and_persistence(tmp_path: Path) -> None:
    db = tmp_path / "ledger.db"
    svc = LedgerService(LedgerStore(db))
    candles = _candles()
    p = _pred(candles[0].timestamp)
    r1 = svc.record_prediction(p, instrument="EUR/USD", asset_class="forex", model_family="technical", model_id="technical_v1", model_version="1.0", feature_schema=["rsi"], feature_ordering=["rsi"], feature_snapshot={"rsi": 55.0}, decision_bar_index=0, data_source="unit_test", candle_data_checksum="abc123")
    r2 = svc.record_prediction(p, instrument="EUR/USD", asset_class="forex", model_family="technical", model_id="technical_v1", model_version="1.0", feature_schema=["rsi"], feature_ordering=["rsi"], feature_snapshot={"rsi": 55.0}, decision_bar_index=0, data_source="unit_test", candle_data_checksum="abc123")
    assert r1.prediction_id != r2.prediction_id
    assert r1.feature_snapshot_checksum
    # fresh process
    code = r"""
import json,sys
from atlas.ledger import LedgerStore, LedgerService
svc=LedgerService(LedgerStore(sys.argv[1]))
rows=svc.list_predictions()
print(json.dumps({'count':len(rows),'ids':[r.prediction_id for r in rows]}))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(db)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["count"] == 2
    assert r1.prediction_id in payload["ids"]


def test_provenance_feature_snapshot_and_checksum(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles()
    rec = svc.record_prediction(_pred(candles[0].timestamp), instrument="EUR/USD", asset_class="forex", model_family="xgboost", model_id="xgb_1", model_version="v2", model_artifact_checksum="modelsum", feature_set_version="fs_v1", feature_schema=["f1","f2"], feature_ordering=["f1","f2"], feature_snapshot={"f1":1.0,"f2":2.0}, decision_bar_index=0, data_source="csv:test", candle_data_checksum="candlesum", calibration_status="calibrated", calibration_artifact_id="cal1", calibration_artifact_checksum="calsum")
    got = svc.get_prediction(rec.prediction_id)
    assert got is not None
    assert got.model_artifact_checksum == "modelsum"
    assert got.calibration_artifact_checksum == "calsum"
    assert got.candle_data_checksum == "candlesum"
    assert got.feature_snapshot == {"f1":1.0,"f2":2.0}
    assert got.feature_snapshot_checksum is not None
    assert got.feature_schema == ("f1","f2")


def test_classification_regression_strategy_ensemble_records(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles()
    ts = candles[0].timestamp
    # classification-like
    c = svc.record_prediction(_pred(ts, engine="quant"), instrument="EUR/USD", prediction_type="classification", model_family="quant", model_id="quant", model_version="1")
    # regression
    r = svc.record_prediction({"symbol":"EUR/USD","timeframe":"1d","engine":"xgb_reg","direction":1,"probability":None,"confidence":0.4,"horizon_bars":1,"rationale":"r","as_of":ts,"predicted_value":0.01}, instrument="EUR/USD", prediction_type="regression", model_family="xgboost", model_id="xgb_reg", model_version="1")
    # strategy
    s = svc.record_prediction(_pred(ts, engine="trend"), instrument="EUR/USD", prediction_type="strategy_signal", model_family="strategy", model_id="trend", model_version="1")
    # ensemble
    e = svc.record_prediction(_pred(ts, engine="ensemble"), instrument="EUR/USD", prediction_type="ensemble", model_family="ensemble", model_id="ensemble_v1", model_version="1")
    assert c.prediction_type == "classification"
    assert r.prediction_type == "regression"
    assert r.predicted_value == 0.01
    assert s.prediction_type == "strategy_signal"
    assert e.prediction_type == "ensemble"


def test_outcome_maturity_and_no_future_leakage(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    rec = svc.record_prediction(_pred(candles[0].timestamp, horizon=2), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    # not enough candles for horizon=2? need index 2 available; series has 0..4 so enough. use shorter.
    rec2 = svc.record_prediction(_pred(candles[3].timestamp, horizon=2), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=3)
    out_pending = svc.evaluate_outcome(rec2.prediction_id, candles)
    assert out_pending.outcome_status == OutcomeStatus.PENDING
    assert out_pending.actual_value is None

    out_mature = svc.evaluate_outcome(rec.prediction_id, candles)
    assert out_mature.outcome_status == OutcomeStatus.MATURED
    assert out_mature.actual_direction in (-1, 0, 1)
    assert out_mature.realized_forward_return is not None
    assert out_mature.measurement_start_timestamp == candles[0].timestamp.isoformat()
    assert out_mature.measurement_end_timestamp == candles[2].timestamp.isoformat()


def test_outcome_idempotency_no_duplicates(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    rec = svc.record_prediction(_pred(candles[0].timestamp, horizon=1), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    o1 = svc.evaluate_outcome(rec.prediction_id, candles)
    o2 = svc.evaluate_outcome(rec.prediction_id, candles)
    assert o1.outcome_id == o2.outcome_id
    outcomes = svc.store.list_outcomes(prediction_id=rec.prediction_id)
    assert len(outcomes) == 1


def test_invalid_and_insufficient_data(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    rec = svc.record_prediction(_pred(candles[0].timestamp, horizon=10), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    out = svc.evaluate_outcome(rec.prediction_id, candles)
    assert out.outcome_status in {OutcomeStatus.PENDING, OutcomeStatus.INSUFFICIENT_DATA}

    # invalid candle
    bad = list(candles)
    bad[1] = Candle(**{**bad[1].__dict__, "high": -1.0})
    rec2 = svc.record_prediction(_pred(candles[0].timestamp, horizon=1), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    out2 = svc.evaluate_outcome(rec2.prediction_id, bad)
    assert out2.outcome_status == OutcomeStatus.INVALID


def test_chronological_order_and_leakage_protection(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    # non-chronological
    bad = [candles[1], candles[0], candles[2], candles[3], candles[4]]
    rec = svc.record_prediction(_pred(candles[0].timestamp, horizon=1), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    out = svc.evaluate_outcome(rec.prediction_id, bad)
    assert out.outcome_status == OutcomeStatus.INVALID
    assert "chronological" in (out.metadata.get("reason") or "").lower()


def test_append_only_prediction_history(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    rec = svc.record_prediction(_pred(candles[0].timestamp, horizon=1), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    svc.evaluate_outcome(rec.prediction_id, candles)
    got = svc.get_prediction(rec.prediction_id)
    assert got is not None
    # original prediction fields unchanged
    assert got.prediction_id == rec.prediction_id
    assert got.decision_timestamp == rec.decision_timestamp
    assert got.model_version == "1"
    # no update method exists; direct SQL mutation would be outside API, so ensure store has no update_prediction
    assert not hasattr(svc.store, "update_prediction")


def test_paper_trade_linkage_and_rejected_proposal_traceability(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=3)
    rec = svc.record_prediction(_pred(candles[0].timestamp), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    # rejected proposal traceable, no order/trade required
    svc.link_prediction(rec.prediction_id, trade_proposal_id="prop1", risk_decision_id="risk_reject_1", link_type="risk_rejected", metadata={"reason":"max loss"})
    links = svc.store.list_links(rec.prediction_id)
    assert len(links) == 1
    assert links[0].trade_proposal_id == "prop1"
    assert links[0].order_id is None
    assert links[0].closed_trade_id is None

    rec2 = svc.record_prediction(_pred(candles[0].timestamp), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    svc.link_prediction(rec2.prediction_id, account_id="acct1", order_id="ord1", closed_trade_id="trd1", link_type="paper_trade")
    linked = svc.store.list_predictions_with_links(has_trade=True)
    unlinked = svc.store.list_predictions_with_links(has_trade=False)
    assert any(p.prediction_id == rec2.prediction_id for p in linked)
    assert all(p.prediction_id != rec2.prediction_id for p in unlinked)


def test_query_filters_and_report(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    a = svc.record_prediction(_pred(candles[0].timestamp, symbol="EUR/USD"), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    svc.record_prediction(_pred(candles[0].timestamp, symbol="GBP/USD"), instrument="GBP/USD", model_family="xgboost", model_id="xgb", model_version="1", decision_bar_index=0)
    svc.evaluate_outcome(a.prediction_id, candles)
    assert len(svc.list_predictions(instrument="EUR/USD")) == 1
    assert len(svc.list_predictions(model_id="xgb")) == 1
    assert len(svc.list_predictions(timeframe="1d")) == 2
    report = svc.report()
    assert report["prediction_count"] == 2
    assert report["matured_count"] == 1
    assert "t1" in report["by_model"]


def test_immature_outcomes_do_not_influence_downstream_intelligence(tmp_path: Path) -> None:
    """Explicit: immature outcomes must not enter strategy/adaptive ensemble intelligence."""
    svc = _svc(tmp_path)
    candles = _candles(n=3)
    rec = svc.record_prediction(_pred(candles[2].timestamp, horizon=5), instrument="EUR/USD", model_family="strategy", model_id="trend", model_version="1", decision_bar_index=2)
    out = svc.evaluate_outcome(rec.prediction_id, candles)
    assert out.outcome_status == OutcomeStatus.PENDING

    # Only matured outcomes allowed for downstream intelligence
    matured = svc.matured_outcomes_for_intelligence()
    assert all(o.outcome_status == OutcomeStatus.MATURED for o in matured)
    assert rec.prediction_id not in {o.prediction_id for o in matured}

    # Simulate downstream consumer: only matured outcomes may be fed.
    sim = StrategyIntelligenceManager()
    for o in svc.matured_outcomes_for_intelligence():
        # This loop must not execute for immature outcomes.
        sim.record_outcome("trend", 0, o.realized_forward_return or 0.0, was_correct=True)
    # No immature outcome was converted into performance evidence.
    assert len(svc.matured_outcomes_for_intelligence()) == 0

    # No matured evidence exists for ensemble/manager updates.
    assert svc.report()["matured_count"] == 0


def test_reconcile_and_integrity(tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    candles = _candles(n=5)
    rec = svc.record_prediction(_pred(candles[0].timestamp, horizon=1), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1", decision_bar_index=0)
    svc.evaluate_outcome(rec.prediction_id, candles)
    rep = svc.reconcile()
    assert rep["ok"] is True
    assert svc.store.integrity_check() == []
    assert svc.store.foreign_key_check() == []


def test_migration_and_interrupted_transaction(tmp_path: Path) -> None:
    db = tmp_path / "ledger.db"
    store = LedgerStore(db)
    # migration version present
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT version FROM schema_version").fetchall()
    conn.close()
    assert rows == [(1,)]
    # interrupted transaction (force rollback)
    with pytest.raises(RuntimeError), store.transaction() as conn:
        conn.execute("INSERT INTO schema_version(version, applied_at) VALUES (999, 'tmp')")
        raise RuntimeError("boom")
    # DB still usable
    svc = LedgerService(store)
    svc.record_prediction(_pred(datetime(2026,1,1,tzinfo=UTC)), instrument="EUR/USD", model_family="technical", model_id="t1", model_version="1")


def test_optional_dependency_safety() -> None:
    # Ledger package must not import execution/broker modules.
    import atlas.ledger.service as svc_mod
    src = Path(svc_mod.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ["place_order", "submit_order", "paperbroker", "riskgate", "ccxt", "alpaca"]:
        assert forbidden not in src
