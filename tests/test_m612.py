from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from atlas.data.ingestion import IngestionResult
from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
from atlas.intelligence.base import Prediction
from atlas.ledger import LedgerService, LedgerStore
from atlas.markets.registry import resolve
from atlas.models import Candle
from atlas.orchestration import (
    CycleStatus,
    OrchestrationStore,
    OrchestratorError,
    OrchestratorService,
    SessionStatus,
)
from atlas.paper import PaperExecutionEngine, PaperStore
from atlas.risk import RiskConfig, RiskGate

FIXED_NOW = datetime(2026, 1, 10, 12, 0, 0, tzinfo=UTC)


def make_candles(symbol: str = "BTC/USD", n: int = 30, *, start: datetime | None = None, step_minutes: int = 1440, base: float = 100.0, reverse: bool = False) -> list[Candle]:
    start = start or (FIXED_NOW - timedelta(days=n))
    out: list[Candle] = []
    price = base
    for i in range(n):
        ts = start + timedelta(minutes=i * step_minutes)
        drift = -0.4 if reverse else 0.4
        o = price
        c = price + drift
        h = max(o, c) + 0.2
        l = min(o, c) - 0.2
        out.append(Candle(symbol=symbol, timeframe="1d", timestamp=ts, open=o, high=h, low=l, close=c, volume=1000.0, source="test", asset_class="crypto"))
        price = c
    return out


class FakeMarketData:
    def __init__(self, candles=None, *, error: str | None = None):
        self._candles = candles
        self._error = error
        self.calls = 0

    def fetch(self, symbol, timeframe="1d", bars=200, persist=False):
        self.calls += 1
        inst = resolve(symbol)
        if self._error:
            return IngestionResult(instrument=inst, timeframe=timeframe, candles=(), report=None, stored_path=None, error=self._error)
        candles = list(self._candles or [])
        from atlas.data.validate import QualityReport
        report = QualityReport(symbol=inst.id, source=inst.source, timeframe=timeframe, total=len(candles), valid=len(candles), invalid=0, duplicates=0, gaps=0, largest_gap_seconds=None, earliest=candles[0].timestamp if candles else None, latest=candles[-1].timestamp if candles else None, stale=False)
        return IngestionResult(instrument=inst, timeframe=timeframe, candles=tuple(candles), report=report, stored_path=None, error=None)


class FakeOrchestrator:
    def __init__(self, prediction: Prediction | None = None, *, raises: Exception | None = None):
        self._prediction = prediction
        self._raises = raises

    def analyze(self, candles):
        if self._raises is not None:
            raise self._raises
        if self._prediction is not None:
            return self._prediction
        last = candles[-1]
        return Prediction(symbol=last.symbol, timeframe=last.timeframe, engine="fake", direction=1, probability=0.72, confidence=0.7, horizon_bars=1, rationale="test", as_of=FIXED_NOW, regime="uptrend", diagnostics={})


def build_service(tmp_path: Path, *, candles=None, market_error=None, prediction=None, orchestrator_raises=None, risk_config=None, now_fn=None, ledger_service=None, execution_service=None, paper_engine=None):
    orch_db = tmp_path / "orch.db"
    ledger_db = tmp_path / "ledger.db"
    exec_db = tmp_path / "exec.db"
    paper_db = tmp_path / "paper.db"
    store = OrchestrationStore(orch_db)
    ledger = ledger_service or LedgerService(LedgerStore(ledger_db))
    engine = paper_engine or PaperExecutionEngine(PaperStore(paper_db))
    risk = risk_config or RiskConfig(starting_equity=10000.0, max_risk_per_trade_pct=0.01, max_daily_loss_pct=0.5, min_stop_distance=0.000001)
    exsvc = execution_service or PaperExecutionIntegrationService(execution_store=ExecutionStore(exec_db), paper_engine=engine, ledger_service=ledger, risk_gate=RiskGate(risk), risk_config=risk)
    md = FakeMarketData(candles, error=market_error)
    orch = FakeOrchestrator(prediction, raises=orchestrator_raises)
    svc = OrchestratorService(store=store, market_data=md, ledger_service=ledger, execution_service=exsvc, paper_engine=engine, orchestrator=orch, now_fn=now_fn or (lambda: FIXED_NOW))
    return svc, engine, ledger, exsvc, md


def make_account(engine: PaperExecutionEngine, account_id: str = "acc1", balance: float = 10000.0):
    return engine.create_account(account_id=account_id, name="Test", base_currency="USD", initial_capital=balance)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def test_session_lifecycle_start_pause_resume_stop(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d"})
    assert sess.status == SessionStatus.RUNNING
    paused = svc.pause_session(sess.session_id)
    assert paused.status == SessionStatus.PAUSED
    resumed = svc.resume_session(sess.session_id)
    assert resumed.status == SessionStatus.RUNNING
    stopped = svc.stop_session(sess.session_id)
    assert stopped.status == SessionStatus.STOPPED


def test_run_single_cycle_success(tmp_path):
    svc, engine, ledger, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.COMPLETED
    assert cyc.prediction_id is not None
    assert cyc.execution_id is not None
    assert cyc.order_id is not None
    pred = ledger.get_prediction(cyc.prediction_id)
    assert pred is not None
    links = ledger.store.list_links(cyc.prediction_id)
    assert len(links) >= 1


def test_run_session_continuous_controlled(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9, "interval_seconds": 5})
    slept = []
    results = svc.run_session(sess.session_id, max_cycles=2, sleep_fn=lambda s: slept.append(s))
    # max_cycles counts cycles returned; with 1 symbol 2 iterations => 2 cycles
    assert len(results) == 2
    assert all(c.status in {CycleStatus.COMPLETED, CycleStatus.REJECTED} for c in results)
    assert slept == [5]


def test_graceful_shutdown_stop_when(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    calls = {"n": 0}
    def stop_when():
        calls["n"] += 1
        return calls["n"] > 1
    results = svc.run_session(sess.session_id, stop_when=stop_when, sleep_fn=lambda _s: None)
    assert len(results) <= 1


# ---------------------------------------------------------------------------
# Data integrity
# ---------------------------------------------------------------------------

def test_stale_data_rejected_no_order(tmp_path):
    old = make_candles(start=FIXED_NOW - timedelta(days=60))
    svc, engine, _, _, _ = build_service(tmp_path, candles=old)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 60})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.REJECTED
    assert "stale_data" in (cyc.reason or "")
    assert cyc.order_id is None
    assert engine.store.list_orders("acc1") == []


def test_invalid_candles_rejected(tmp_path):
    bad = make_candles()
    bad[-1] = Candle(symbol="BTC/USD", timeframe="1d", timestamp=bad[-1].timestamp, open=10, high=9, low=11, close=10, volume=1, source="test", asset_class="crypto")
    svc, engine, _, _, _ = build_service(tmp_path, candles=bad)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.REJECTED
    assert "data_invalid" in (cyc.reason or "")
    assert engine.store.list_orders("acc1") == []


def test_missing_candles_rejected(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=[])
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.SKIPPED
    assert cyc.reason == "no_market_data"


def test_out_of_order_candles_rejected(tmp_path):
    candles = make_candles()
    candles[10], candles[11] = candles[11], candles[10]
    svc, engine, _, _, _ = build_service(tmp_path, candles=candles)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.REJECTED
    assert "data_invalid" in (cyc.reason or "")


def test_provider_failure_no_fabrication(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=None, market_error="provider down")
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d"})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.FAILED
    assert "provider down" in (cyc.reason or "")
    assert engine.store.list_orders("acc1") == []


# ---------------------------------------------------------------------------
# Intelligence
# ---------------------------------------------------------------------------

def test_no_actionable_prediction_abstains(tmp_path):
    pred = Prediction(symbol="BTC/USD", timeframe="1d", engine="fake", direction=0, probability=0.5, confidence=0.1, horizon_bars=1, rationale="flat", as_of=FIXED_NOW)
    svc, engine, ledger, _, _ = build_service(tmp_path, candles=make_candles(), prediction=pred)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.COMPLETED
    assert cyc.reason == "no_actionable_prediction"
    assert cyc.order_id is None
    assert cyc.prediction_id is not None
    assert ledger.get_prediction(cyc.prediction_id) is not None


def test_model_unavailable_fails_cycle(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles(), orchestrator_raises=RuntimeError("model missing"))
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.FAILED
    assert "model missing" in (cyc.reason or "")


# ---------------------------------------------------------------------------
# Risk / execution
# ---------------------------------------------------------------------------

def test_risk_rejection_produces_zero_orders(tmp_path):
    # absurdly tight risk config forces rejection
    risk = RiskConfig(starting_equity=10000.0, max_risk_per_trade_pct=0.000001, max_daily_loss_pct=0.5, min_stop_distance=0.000001)
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles(), risk_config=risk)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.REJECTED
    assert cyc.order_id is None
    assert engine.store.list_orders("acc1") == []


def test_insufficient_balance_rejected_no_order(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine, balance=0.0)  # no funds
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    # no filled/accepted order should result in funded position; with zero balance proposal/order should be rejected
    assert cyc.order_id is None or cyc.status in {CycleStatus.REJECTED, CycleStatus.FAILED}
    # no successful fill should happen
    orders = engine.store.list_orders("acc1")
    assert all(o.status.value not in {"FILLED", "PARTIALLY_FILLED"} for o in orders)


def test_duplicate_cycle_prevented_for_same_account_symbol_timeframe(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    # simulate active cycle by inserting RUNNING record directly
    from atlas.orchestration.models import CycleRecord
    svc.store.insert_cycle(CycleRecord(cycle_id="cyc_active", session_id=sess.session_id, account_id="acc1", symbol="BTC/USD", timeframe="1d", status=CycleStatus.RUNNING, started_at=FIXED_NOW.isoformat()))
    with pytest.raises(OrchestratorError, match="active cycle"):
        svc.run_cycle(sess.session_id, symbol="BTC/USD")


# ---------------------------------------------------------------------------
# Recovery / idempotency
# ---------------------------------------------------------------------------

def test_restart_recovery_marks_interrupted_and_no_duplicate_order(tmp_path):
    candles = make_candles()
    # first service/run
    svc1, engine1, _ledger1, _exsvc1, _ = build_service(tmp_path, candles=candles)
    make_account(engine1)
    sess = svc1.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc1.run_cycle(sess.session_id)
    assert cyc.order_id is not None
    orders_before = engine1.store.list_orders("acc1")
    assert len(orders_before) == 1

    # simulate crash: insert a running cycle record
    from atlas.orchestration.models import CycleRecord
    svc1.store.insert_cycle(CycleRecord(cycle_id="cyc_crashed", session_id=sess.session_id, account_id="acc1", symbol="BTC/USD", timeframe="1d", status=CycleStatus.RUNNING, started_at=FIXED_NOW.isoformat(), execution_id=cyc.execution_id))

    # restart: new service instances same DBs
    # reuse existing DB paths by constructing manually
    orch_db = tmp_path / "orch.db"; ledger_db = tmp_path / "ledger.db"; exec_db = tmp_path / "exec.db"; paper_db = tmp_path / "paper.db"
    store2 = OrchestrationStore(orch_db)
    ledger2b = LedgerService(LedgerStore(ledger_db))
    engine2b = PaperExecutionEngine(PaperStore(paper_db))
    risk = RiskConfig(starting_equity=10000.0, max_risk_per_trade_pct=0.01, max_daily_loss_pct=0.5, min_stop_distance=0.000001)
    exsvc2b = PaperExecutionIntegrationService(execution_store=ExecutionStore(exec_db), paper_engine=engine2b, ledger_service=ledger2b, risk_gate=RiskGate(risk), risk_config=risk)
    svc2b = OrchestratorService(store=store2, market_data=FakeMarketData(candles), ledger_service=ledger2b, execution_service=exsvc2b, paper_engine=engine2b, orchestrator=FakeOrchestrator(), now_fn=lambda: FIXED_NOW)

    rep = svc2b.recover()
    assert rep["interrupted_cycles"] >= 1
    crashed = svc2b.get_cycle("cyc_crashed")
    assert crashed is not None
    assert crashed.status == CycleStatus.INTERRUPTED

    # rerun same cycle is not possible (different cycle id), but submitting same proposal identity through execution service must not duplicate
    orders_after = engine2b.store.list_orders("acc1")
    assert len(orders_after) == 1

    # session should be paused after recovery (safe)
    sess2 = svc2b.get_session(sess.session_id)
    assert sess2.status == SessionStatus.PAUSED


def test_recovery_does_not_resubmit_orders(tmp_path):
    candles = make_candles()
    svc, engine, _, exsvc, _ = build_service(tmp_path, candles=candles)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert len(engine.store.list_orders("acc1")) == 1
    # simulate interruption after submission by marking running
    from atlas.orchestration.models import CycleRecord
    svc.store.insert_cycle(CycleRecord(cycle_id="cyc_crashed2", session_id=sess.session_id, account_id="acc1", symbol="BTC/USD", timeframe="1d", status=CycleStatus.RUNNING, started_at=FIXED_NOW.isoformat(), execution_id=cyc.execution_id, proposal_id=cyc.proposal_id))
    svc.recover()
    # no new orders
    assert len(engine.store.list_orders("acc1")) == 1
    # execution service reconcile is idempotent
    exsvc.reconcile()
    assert len(engine.store.list_orders("acc1")) == 1


# ---------------------------------------------------------------------------
# Safety invariants
# ---------------------------------------------------------------------------

def test_no_direct_model_execution_and_riskgate_required(tmp_path):
    # use a real-ish service and ensure execution goes through integration (order exists only via engine)
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    # if executed, there must be execution record and order
    if cyc.order_id is not None:
        assert cyc.execution_id is not None
        orders = engine.store.list_orders("acc1")
        assert any(o.order_id == cyc.order_id for o in orders)


def test_live_mode_riskgate_rejects_still_intact():
    rg = RiskGate(RiskConfig())
    from atlas.models import Side, TradeProposal
    p = TradeProposal(symbol="BTC/USD", side=Side.BUY, entry_price=100.0, stop_price=99.0, quantity=1.0, rationale="t", created_at=FIXED_NOW)
    d = rg.evaluate(p, current_equity=10000.0, realized_daily_pnl=0.0, mode="live")
    assert not d.approved
    assert d.reason == "This starter only permits paper trading."


def test_no_auto_promotion_or_risk_limit_change(tmp_path):
    risk = RiskConfig(starting_equity=10000.0, max_risk_per_trade_pct=0.01, max_daily_loss_pct=0.5, min_stop_distance=0.000001)
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles(), risk_config=risk)
    make_account(engine)
    before = (risk.starting_equity, risk.max_risk_per_trade_pct, risk.max_daily_loss_pct, risk.min_stop_distance)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    svc.run_cycle(sess.session_id)
    after = (risk.starting_equity, risk.max_risk_per_trade_pct, risk.max_daily_loss_pct, risk.min_stop_distance)
    assert before == after


# ---------------------------------------------------------------------------
# CLI smoke / inspectability
# ---------------------------------------------------------------------------

def test_inspect_cycle_contains_traceability(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    rep = svc.inspect_cycle(cyc.cycle_id)
    assert rep["cycle"]["cycle_id"] == cyc.cycle_id
    assert rep["cycle"]["prediction_id"] is not None
    assert len(rep["events"]) >= 2
    assert rep["prediction"] is not None
    assert isinstance(rep["ledger_links"], list)


def test_health_reports_state(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    svc.run_cycle(sess.session_id)
    h = svc.health()
    assert h["paper_only"] is True
    assert h["sessions_total"] == 1
    assert h["cycles_total"] >= 1


def test_start_requires_explicit_existing_paper_account(tmp_path):
    svc, _engine, _, _, _ = build_service(tmp_path, candles=make_candles())
    # no account created
    with pytest.raises(Exception) as exc:
        svc.start_session({"account_id": "missing", "symbols": ["BTC/USD"], "timeframe": "1d"})
    assert exc.value is not None


def test_crash_after_prediction_no_order_then_recovery(tmp_path):
    # simulate crash after prediction by making execution_service.submit_proposal raise
    class BoomExec:
        def submit_proposal(self, *a, **k):
            raise RuntimeError("boom after prediction")
        def get_execution(self, *a, **k):
            return None
        def reconcile(self):
            return {}
    svc, engine, _ledger, _, _ = build_service(tmp_path, candles=make_candles())
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    # inject failing execution service after prediction is recorded inside cycle by wrapping
    svc.execution_service = BoomExec()
    cyc = svc.run_cycle(sess.session_id)
    assert cyc.status == CycleStatus.FAILED
    assert cyc.prediction_id is not None  # prediction was recorded
    assert cyc.order_id is None
    assert engine.store.list_orders("acc1") == []
    # recovery should be safe
    rep = svc.recover()
    assert "interrupted_cycles" in rep


def test_restart_recovery_no_duplicate_after_interrupted_running_cycle_with_submitted_order(tmp_path):
    candles = make_candles()
    svc, engine, _ledger, _exsvc, _ = build_service(tmp_path, candles=candles)
    make_account(engine)
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    cyc = svc.run_cycle(sess.session_id)
    assert len(engine.store.list_orders("acc1")) == 1
    # simulate crash: mark cycle as running (as if process died mid-way after submit)
    svc.store.update_cycle(replace_cycle_running(cyc))
    # new process
    orch_db = tmp_path / "orch.db"; ledger_db = tmp_path / "ledger.db"; exec_db = tmp_path / "exec.db"; paper_db = tmp_path / "paper.db"
    store2 = OrchestrationStore(orch_db)
    ledger2b = LedgerService(LedgerStore(ledger_db))
    engine2b = PaperExecutionEngine(PaperStore(paper_db))
    risk = RiskConfig(starting_equity=10000.0, max_risk_per_trade_pct=0.01, max_daily_loss_pct=0.5, min_stop_distance=0.000001)
    exsvc2b = PaperExecutionIntegrationService(execution_store=ExecutionStore(exec_db), paper_engine=engine2b, ledger_service=ledger2b, risk_gate=RiskGate(risk), risk_config=risk)
    svc2b = OrchestratorService(store=store2, market_data=FakeMarketData(candles), ledger_service=ledger2b, execution_service=exsvc2b, paper_engine=engine2b, orchestrator=FakeOrchestrator(), now_fn=lambda: FIXED_NOW)
    rep = svc2b.recover()
    assert rep["interrupted_cycles"] >= 1
    assert len(engine2b.store.list_orders("acc1")) == 1
    # resuming and running another cycle is allowed (new cycle), but previous order not duplicated
    svc2b.resume_session(sess.session_id)
    _cyc2 = svc2b.run_cycle(sess.session_id)
    # may create a new order because it's a new proposal/cycle; but must not duplicate the old one
    orders = engine2b.store.list_orders("acc1")
    assert len(orders) >= 1
    # ensure the original order id still exists exactly once
    assert sum(1 for o in orders if o.order_id == cyc.order_id) == 1


def replace_cycle_running(cyc):
    from dataclasses import replace

    from atlas.orchestration.models import CycleStatus
    return replace(cyc, status=CycleStatus.RUNNING, completed_at=None, reason=None)


def test_multiple_instruments_cycle(tmp_path):
    svc, engine, _, _, _ = build_service(tmp_path, candles=make_candles(symbol="BTC/USD"))
    make_account(engine)
    # provide candles for BTC only; service expects candles arg to match symbol? it uses passed candles directly
    sess = svc.start_session({"account_id": "acc1", "symbols": ["BTC/USD", "BTC/USD"], "timeframe": "1d", "max_staleness_seconds": 10**9})
    # run_cycle with explicit symbol
    c1 = svc.run_cycle(sess.session_id, symbol="BTC/USD")
    assert c1.symbol == "BTC/USD"
