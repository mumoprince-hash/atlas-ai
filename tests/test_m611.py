from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
from atlas.ledger import LedgerService, LedgerStore
from atlas.models import Candle
from atlas.paper import OrderStatus, PaperExecutionEngine, PaperStore
from atlas.risk import RiskConfig, RiskGate


def _candles(symbol='EUR/USD', n=5, start=None):
    start = start or datetime(2026, 1, 1, tzinfo=UTC)
    out = []
    price = 1.1000
    for i in range(n):
        ts = start + timedelta(days=i)
        o = price
        c = price + 0.0010
        out.append(Candle(symbol=symbol, timeframe='1d', timestamp=ts, open=o, high=max(o,c)+0.0005, low=min(o,c)-0.0005, close=c, volume=1000, source='test', asset_class='forex'))
        price = c
    return out


def _setup(tmp_path: Path, *, equity='10000'):
    paper_store = PaperStore(tmp_path / 'paper.db')
    paper_engine = PaperExecutionEngine(paper_store)
    acct = paper_engine.create_account(name='p', initial_capital=equity, account_id='acct1')
    ledger = LedgerService(LedgerStore(tmp_path / 'ledger.db'))
    exec_store = ExecutionStore(tmp_path / 'exec.db')
    svc = PaperExecutionIntegrationService(execution_store=exec_store, paper_engine=paper_engine, ledger_service=ledger, risk_gate=RiskGate(RiskConfig()))
    return svc, paper_engine, ledger, acct


def _record_prediction(ledger: LedgerService, candles, *, symbol='EUR/USD', direction=1, pred_id=None):
    payload = {
        'prediction_id': pred_id,
        'instrument': symbol,
        'asset_class': 'forex',
        'timeframe': '1d',
        'direction': direction,
        'prediction_type': 'classification',
        'predicted_probability': 0.7,
        'predicted_confidence': 0.8,
        'model_family': 'technical',
        'model_id': 'tech_v1',
        'model_version': '1',
        'feature_schema': ['rsi'],
        'feature_ordering': ['rsi'],
        'feature_snapshot': {'rsi': 55.0},
        'decision_timestamp': candles[-1].timestamp.isoformat(),
        'prediction_timestamp': candles[-1].timestamp.isoformat(),
        'decision_candle_timestamp': candles[-1].timestamp.isoformat(),
        'decision_bar_index': len(candles)-1,
        'horizon_bars': 1,
        'intended_target_definition': 'directional_outcome_h1',
        'data_source': 'test',
    }
    return ledger.record_prediction(payload)


def _proposal(prediction_id, *, symbol='EUR/USD', side='buy', qty=1.0, ref=1.1050, stop=1.1000, tp=1.1150, proposal_id='prop1', account_id='acct1'):
    return {
        'proposal_id': proposal_id,
        'prediction_id': prediction_id,
        'account_id': account_id,
        'symbol': symbol,
        'side': side,
        'quantity': qty,
        'order_type': 'market',
        'reference_price': ref,
        'stop_loss_price': stop,
        'take_profit_price': tp,
        'rationale': 'test',
    }


def test_valid_proposal_creates_one_order_and_links_ledger(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    rec = svc.submit_proposal(_proposal(pred.prediction_id), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.order_id is not None
    assert rec.risk_approved is True
    assert rec.status.value in {'ORDER_FILLED', 'ORDER_ACCEPTED', 'ORDER_PARTIALLY_FILLED'}
    orders = engine.store.list_orders(acct.account_id)
    assert len(orders) == 1
    assert orders[0].status in {OrderStatus.FILLED, OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED}
    links = ledger.store.list_links(pred.prediction_id)
    assert any(l.order_id == rec.order_id for l in links)
    assert any(l.risk_decision_id == rec.risk_decision_id for l in links)


def test_invalid_prediction_id_rejected_no_order(tmp_path: Path) -> None:
    svc, engine, _ledger, acct = _setup(tmp_path)
    candles = _candles()
    rec = svc.submit_proposal(_proposal('pred_missing'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.order_id is None
    assert rec.status.value == 'PREDICTION_REJECTED'
    assert engine.store.list_orders(acct.account_id) == []


def test_instrument_mismatch_rejected(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles(symbol='EUR/USD')
    pred = _record_prediction(ledger, candles, symbol='EUR/USD')
    rec = svc.submit_proposal(_proposal(pred.prediction_id, symbol='GBP/USD'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value in {'PREDICTION_REJECTED', 'DATA_REJECTED'}
    assert rec.order_id is None
    assert len(engine.store.list_orders(acct.account_id)) == 0


def test_direction_mismatch_rejected(tmp_path: Path) -> None:
    svc, _engine, ledger, _acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles, direction=1)  # bullish
    rec = svc.submit_proposal(_proposal(pred.prediction_id, side='sell', stop=1.1100), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value == 'PREDICTION_REJECTED'
    assert rec.order_id is None


def test_invalid_quantity_and_missing_reference_rejected(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    bad1 = _proposal(pred.prediction_id, qty=0, proposal_id='pbad1')
    rec1 = svc.submit_proposal(bad1, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec1.status.value == 'DATA_REJECTED'
    bad2 = _proposal(pred.prediction_id, ref=None, proposal_id='pbad2')
    rec2 = svc.submit_proposal(bad2, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec2.status.value == 'DATA_REJECTED'
    assert len(engine.store.list_orders(acct.account_id)) == 0


def test_stale_candle_rejected(tmp_path: Path) -> None:
    svc, _engine, ledger, _acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    rec = svc.submit_proposal(_proposal(pred.prediction_id), candles=candles, now=candles[-1].timestamp + timedelta(days=30), max_staleness_seconds=60)
    assert rec.status.value == 'DATA_REJECTED'
    assert 'stale' in (rec.rejection_reason or '').lower()
    assert rec.order_id is None


def test_missing_and_invalid_market_data_fail_closed(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    # missing candles
    rec = svc.submit_proposal(_proposal(pred.prediction_id, proposal_id='p1'), candles=None)
    assert rec.status.value == 'DATA_REJECTED'
    # invalid OHLC
    bad = list(candles)
    bad[-1] = Candle(**{**bad[-1].__dict__, 'high': -1.0})
    pred2 = _record_prediction(ledger, candles, pred_id=None)
    rec2 = svc.submit_proposal(_proposal(pred2.prediction_id, proposal_id='p2'), candles=bad, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec2.status.value == 'DATA_REJECTED'
    # chronology failure
    bad2 = [candles[1], candles[0]] + candles[2:]
    pred3 = _record_prediction(ledger, candles)
    rec3 = svc.submit_proposal(_proposal(pred3.prediction_id, proposal_id='p3'), candles=bad2, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec3.status.value == 'DATA_REJECTED'
    assert engine.store.list_orders(acct.account_id) == []


def test_risk_gate_rejection_and_exception_fail_closed(tmp_path: Path) -> None:
    paper_store = PaperStore(tmp_path / 'paper.db')
    engine = PaperExecutionEngine(paper_store)
    acct = engine.create_account(initial_capital='10000', account_id='acct1')
    ledger = LedgerService(LedgerStore(tmp_path / 'ledger.db'))
    candles = _candles()
    pred = _record_prediction(ledger, candles)

    # Rejection: oversized loss for tiny risk budget
    strict_gate = RiskGate(RiskConfig(max_risk_per_trade_pct=0.0000001, min_stop_distance=0.0))
    svc = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec.db'), paper_engine=engine, ledger_service=ledger, risk_gate=strict_gate)
    # qty large enough to exceed max loss: equity 10000 * 0.0000001 = 0.001 max loss; risk_per_unit 0.005 * qty 1 = 0.005 > 0.001
    rec = svc.submit_proposal(_proposal(pred.prediction_id), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value == 'RISK_REJECTED'
    assert rec.risk_approved is False
    assert rec.order_id is None
    assert len(engine.store.list_orders(acct.account_id)) == 0

    # Exception
    class BoomGate:
        config = RiskConfig()
        def evaluate(self, *a, **k):
            raise RuntimeError('boom')
    svc2 = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec2.db'), paper_engine=engine, ledger_service=ledger, risk_gate=BoomGate())
    pred2 = _record_prediction(ledger, candles)
    rec2 = svc2.submit_proposal(_proposal(pred2.prediction_id, proposal_id='p2'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec2.status.value == 'RISK_REJECTED'
    assert rec2.order_id is None

    # Invalid return
    class BadGate:
        config = RiskConfig()
        def evaluate(self, *a, **k):
            return {'approved': True}
    svc3 = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec3.db'), paper_engine=engine, ledger_service=ledger, risk_gate=BadGate())
    pred3 = _record_prediction(ledger, candles)
    rec3 = svc3.submit_proposal(_proposal(pred3.prediction_id, proposal_id='p3'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec3.status.value == 'RISK_REJECTED'
    assert rec3.order_id is None


def test_high_confidence_prediction_still_rejected_by_riskgate(tmp_path: Path) -> None:
    paper_store = PaperStore(tmp_path / 'paper.db')
    engine = PaperExecutionEngine(paper_store)
    acct = engine.create_account(initial_capital='100', account_id='acct1')
    ledger = LedgerService(LedgerStore(tmp_path / 'ledger.db'))
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    # high confidence in ledger, but position size too large for equity/risk config
    svc = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec.db'), paper_engine=engine, ledger_service=ledger, risk_gate=RiskGate(RiskConfig(max_risk_per_trade_pct=0.001)))
    rec = svc.submit_proposal(_proposal(pred.prediction_id, qty=1000.0, ref=1.1050, stop=1.1000), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value == 'RISK_REJECTED'
    assert rec.order_id is None
    assert engine.store.list_orders(acct.account_id) == []


def test_live_mode_blocked_by_riskgate(tmp_path: Path) -> None:
    # direct RiskGate invariant
    gate = RiskGate(RiskConfig())
    from atlas.models import Side, TradeProposal
    p = TradeProposal(symbol='EUR/USD', side=Side.BUY, entry_price=1.1, stop_price=1.09, quantity=1.0, rationale='t', created_at=datetime.now(UTC))
    d = gate.evaluate(p, current_equity=1000.0, realized_daily_pnl=0.0, mode='live')
    assert d.approved is False
    assert 'paper' in d.reason.lower()


def test_inactive_and_reconcile_required_accounts_block_submission(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    # mark reconcile required manually
    from atlas.paper.models import AccountState, AccountStatus
    a = engine.get_account(acct.account_id)
    bad = AccountState(**{**a.__dict__, 'status': AccountStatus.RECONCILE_REQUIRED.value})
    with engine.store.transaction() as conn:
        engine.store.save_account(bad, conn=conn)
    rec = svc.submit_proposal(_proposal(pred.prediction_id), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value == 'ACCOUNT_REJECTED'
    assert rec.order_id is None


def test_insufficient_balance_rejected_before_order(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path, equity='1.0')
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    rec = svc.submit_proposal(_proposal(pred.prediction_id, qty=100.0), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value in {'ACCOUNT_REJECTED', 'SUBMISSION_FAILED', 'RISK_REJECTED'}
    # no filled order should be created
    orders = engine.store.list_orders(acct.account_id)
    assert all(o.status.value != 'FILLED' for o in orders)


def test_accepted_unfilled_limit_order_remains_unfilled(tmp_path: Path) -> None:
    svc, engine, ledger, _acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    proposal = _proposal(pred.prediction_id, proposal_id='limit1')
    proposal['order_type'] = 'limit'
    proposal['limit_price'] = 1.0000  # below market
    proposal['reference_price'] = 1.1050
    proposal['stop_loss_price'] = 0.9900
    rec = svc.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.order_id is not None
    order = engine.store.get_order(rec.order_id)
    assert order is not None
    assert order.status == OrderStatus.ACCEPTED
    assert order.filled_quantity == 0
    assert rec.status.value == 'ORDER_ACCEPTED'


def test_duplicate_submission_and_restart_idempotent(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    proposal = _proposal(pred.prediction_id, proposal_id='dup1')
    r1 = svc.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    r2 = svc.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert r1.execution_id == r2.execution_id
    assert r1.order_id == r2.order_id
    assert len(engine.store.list_orders(acct.account_id)) == 1
    assert len(svc.list_executions(account_id=acct.account_id)) == 1

    # fresh process
    db = str(tmp_path / 'paper.db')
    ldb = str(tmp_path / 'ledger.db')
    edb = str(tmp_path / 'exec.db')
    code = r'''
import json, sys
from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
from atlas.ledger import LedgerService, LedgerStore
from atlas.paper import PaperExecutionEngine, PaperStore
from atlas.risk import RiskConfig, RiskGate
from atlas.models import Candle
from datetime import datetime, UTC, timedelta
start = datetime(2026,1,1,tzinfo=UTC)
candles=[]; price=1.1000
for i in range(5):
    ts=start+timedelta(days=i); o=price; c=price+0.0010
    candles.append(Candle(symbol='EUR/USD',timeframe='1d',timestamp=ts,open=o,high=max(o,c)+0.0005,low=min(o,c)-0.0005,close=c,volume=1000,source='test',asset_class='forex')); price=c
svc = PaperExecutionIntegrationService(execution_store=ExecutionStore(sys.argv[3]), paper_engine=PaperExecutionEngine(PaperStore(sys.argv[1])), ledger_service=LedgerService(LedgerStore(sys.argv[2])), risk_gate=RiskGate(RiskConfig()))
proposal={'proposal_id':'dup1','prediction_id':sys.argv[4],'account_id':'acct1','symbol':'EUR/USD','side':'buy','quantity':1.0,'order_type':'market','reference_price':1.1050,'stop_loss_price':1.1000,'take_profit_price':1.1150,'rationale':'test'}
rec = svc.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp+timedelta(minutes=1))
orders = svc.paper_engine.store.list_orders('acct1')
print(json.dumps({'exec_id':rec.execution_id,'order_id':rec.order_id,'order_count':len(orders),'status':rec.status.value}))
'''
    proc = subprocess.run([sys.executable, '-c', code, db, ldb, edb, pred.prediction_id], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload['exec_id'] == r1.execution_id
    assert payload['order_id'] == r1.order_id
    assert payload['order_count'] == 1


def test_ledger_link_failure_does_not_duplicate_order(tmp_path: Path) -> None:
    paper_store = PaperStore(tmp_path / 'paper.db')
    engine = PaperExecutionEngine(paper_store)
    acct = engine.create_account(initial_capital='10000', account_id='acct1')
    ledger = LedgerService(LedgerStore(tmp_path / 'ledger.db'))
    candles = _candles()
    pred = _record_prediction(ledger, candles)

    class FlakyLedger:
        def __init__(self, inner):
            self.inner = inner
            self.fail_link = True
        def get_prediction(self, *a, **k):
            return self.inner.get_prediction(*a, **k)
        def link_prediction(self, *a, **k):
            if self.fail_link:
                raise RuntimeError('ledger down')
            return self.inner.link_prediction(*a, **k)
        @property
        def store(self):
            return self.inner.store

    flaky = FlakyLedger(ledger)
    svc = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec.db'), paper_engine=engine, ledger_service=flaky, risk_gate=RiskGate(RiskConfig()))
    rec = svc.submit_proposal(_proposal(pred.prediction_id, proposal_id='plink'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    # order should exist exactly once, but execution marked reconciliation required
    orders = engine.store.list_orders(acct.account_id)
    assert len(orders) == 1
    assert rec.order_id == orders[0].order_id
    assert rec.status.value == 'RECONCILIATION_REQUIRED'

    # retry should not create duplicate order
    flaky.fail_link = False
    rec2 = svc.submit_proposal(_proposal(pred.prediction_id, proposal_id='plink'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec2.order_id == rec.order_id
    orders2 = engine.store.list_orders(acct.account_id)
    assert len(orders2) == 1


def test_no_direct_model_execution_and_safety_invariants(tmp_path: Path) -> None:
    # service requires explicit proposal and uses risk gate + paper engine only
    import atlas.execution.service as svc_mod
    src = Path(svc_mod.__file__).read_text(encoding='utf-8').lower()
    for forbidden in ['ccxt', 'alpaca', 'binance', 'coinbase', 'place_live_order', 'live_trading', 'submit_live']:
        assert forbidden not in src
    assert 'mode="paper"' in src or "mode='paper'" in src

# ---------------- M6.11.1 hardening ----------------

def _force_trade(engine, acct_id: str, symbol: str, qty: str, entry: str, exit: str, entry_fee: str, exit_fee: str, closed_at: str, trade_id: str) -> None:
    # Insert authoritative trade row directly for deterministic daily-PnL tests.
    from decimal import Decimal

    from atlas.paper.models import OrderSide, TradeRecord
    with engine.store.transaction() as conn:
        engine.store.insert_trade(TradeRecord(
            trade_id=trade_id, account_id=acct_id, symbol=symbol, side=OrderSide.BUY,
            quantity=Decimal(qty), entry_price=Decimal(entry), exit_price=Decimal(exit),
            gross_pnl=(Decimal(exit)-Decimal(entry))*Decimal(qty),
            fees=Decimal(entry_fee)+Decimal(exit_fee),
            net_pnl=(Decimal(exit)-Decimal(entry))*Decimal(qty) - Decimal(entry_fee) - Decimal(exit_fee),
            opened_at=closed_at, closed_at=closed_at, entry_order_id=f'e_{trade_id}', exit_order_id=f'x_{trade_id}',
            position_id=f'pos_{trade_id}', note='test', entry_fee_allocated=Decimal(entry_fee), exit_fee=Decimal(exit_fee),
        ), conn=conn)


def test_daily_realized_pnl_positive_negative_and_fees(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    _record_prediction(ledger, candles)
    # Positive realized pnl on same UTC day as decision (fees included once)
    now = candles[-1].timestamp + timedelta(minutes=1)
    _force_trade(engine, acct.account_id, 'EUR/USD', '1', '1.1000', '1.1100', '0.001', '0.001', now.isoformat(), 'tpos')
    pnl, err = svc._calculate_realized_daily_pnl(acct.account_id, now)
    assert err is None
    assert abs(pnl - 0.008) < 1e-9  # gross 0.01 - entry_fee 0.001 - exit_fee 0.001

    pred2 = _record_prediction(ledger, candles)
    # Add negative realized pnl on same UTC day so total is negative and exceeds daily limit.
    _force_trade(engine, acct.account_id, 'EUR/USD', '1', '1.1000', '1.0900', '0.001', '0.001', now.isoformat(), 'tneg')
    pnl2, err2 = svc._calculate_realized_daily_pnl(acct.account_id, now)
    assert err2 is None
    assert abs(pnl2 - (-0.004)) < 1e-9  # 0.008 + (-0.012) = -0.004
    # max daily loss = 10000*0.0000001 = 0.001, and pnl2 is -0.004 => should reject
    strict = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec2.db'), paper_engine=engine, ledger_service=ledger, risk_gate=RiskGate(RiskConfig(max_daily_loss_pct=0.0000001)))
    rec = strict.submit_proposal(_proposal(pred2.prediction_id, proposal_id='p_daily'), candles=candles, now=now)
    assert rec.status.value == 'RISK_REJECTED'
    assert 'daily loss' in (rec.risk_reason or '').lower()
    assert rec.order_id is None


def test_daily_realized_pnl_partial_closes_and_day_boundary(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    now = datetime(2026, 1, 6, 12, 0, tzinfo=UTC)
    # previous UTC day - excluded
    _force_trade(engine, acct.account_id, 'EUR/USD', '1', '1.1000', '1.1200', '0.00', '0.00', '2026-01-05T23:59:59+00:00', 'tprev')
    # same UTC day partial closes - included (fees once per trade record as stored)
    _force_trade(engine, acct.account_id, 'EUR/USD', '1', '1.1000', '1.1050', '0.01', '0.01', '2026-01-06T00:00:00+00:00', 't1')
    _force_trade(engine, acct.account_id, 'EUR/USD', '1', '1.1000', '1.0900', '0.02', '0.02', '2026-01-06T11:00:00+00:00', 't2')
    pnl, err = svc._calculate_realized_daily_pnl(acct.account_id, now)
    assert err is None
    # t1 net = 0.005 -0.01-0.01 = -0.015 ; t2 net = -0.01 -0.02-0.02 = -0.05 ; total -0.065
    assert abs(pnl - (-0.065)) < 1e-9

    # missing/inconsistent accounting blocks submission
    from decimal import Decimal

    from atlas.paper.models import OrderSide, TradeRecord
    bad = TradeRecord(trade_id='tbad', account_id=acct.account_id, symbol='EUR/USD', side=OrderSide.BUY,
        quantity=Decimal(1), entry_price=Decimal(1), exit_price=Decimal(2), gross_pnl=Decimal(1), fees=Decimal(0), net_pnl=Decimal(1),
        opened_at='bad', closed_at='not-a-ts', entry_order_id='e', exit_order_id='x', position_id='p', note='')
    with engine.store.transaction() as conn:
        conn.execute(
            "INSERT INTO trades (trade_id, account_id, symbol, side, quantity, entry_price, exit_price, gross_pnl, fees, net_pnl, opened_at, closed_at, entry_order_id, exit_order_id, position_id, note, entry_fee_allocated, exit_fee, metadata_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (bad.trade_id,bad.account_id,bad.symbol,bad.side.value,str(bad.quantity),str(bad.entry_price),str(bad.exit_price),str(bad.gross_pnl),str(bad.fees),str(bad.net_pnl),bad.opened_at,bad.closed_at,bad.entry_order_id,bad.exit_order_id,bad.position_id,bad.note,'0','0','{}')
        )
    pred = _record_prediction(ledger, candles)
    rec = svc.submit_proposal(_proposal(pred.prediction_id, proposal_id='pbadpnl'), candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.status.value == 'RISK_REJECTED'
    assert 'daily pnl unavailable' in (rec.risk_reason or '').lower()
    assert rec.order_id is None


def test_idempotency_conflicts_and_restart(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    base = _proposal(pred.prediction_id, proposal_id='sameid')
    r1 = svc.submit_proposal(base, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert r1.order_id is not None
    orders_before = len(engine.store.list_orders(acct.account_id))

    # changed reference price => conflict, no new order
    p2 = dict(base); p2['reference_price'] = 1.1040
    r2 = svc.submit_proposal(p2, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert r2.status.value == 'DATA_REJECTED'
    assert 'conflicting duplicate' in (r2.rejection_reason or '').lower()
    assert len(engine.store.list_orders(acct.account_id)) == orders_before

    # changed quantity / stop / order type / prediction id
    for mutate in [
        {'quantity': 2.0},
        {'stop_loss_price': 1.0990},
        {'order_type': 'limit', 'limit_price': 1.1050},
        {'prediction_id': _record_prediction(ledger, candles).prediction_id},
    ]:
        px = dict(base); px.update(mutate)
        rx = svc.submit_proposal(px, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
        assert rx.status.value == 'DATA_REJECTED'
        assert 'conflicting duplicate' in (rx.rejection_reason or '').lower()
    assert len(engine.store.list_orders(acct.account_id)) == orders_before

    # different proposal ID is legitimate new proposal
    p_new = dict(base); p_new['proposal_id'] = 'different'
    pred2 = _record_prediction(ledger, candles)
    p_new['prediction_id'] = pred2.prediction_id
    r_new = svc.submit_proposal(p_new, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert r_new.order_id is not None
    assert len(engine.store.list_orders(acct.account_id)) == orders_before + 1

    # restart + retry same proposal
    svc2 = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec.db'), paper_engine=PaperExecutionEngine(PaperStore(tmp_path / 'paper.db')), ledger_service=LedgerService(LedgerStore(tmp_path / 'ledger.db')), risk_gate=RiskGate(RiskConfig()))
    r_restart = svc2.submit_proposal(base, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert r_restart.order_id == r1.order_id
    assert len(PaperStore(tmp_path / 'paper.db').list_orders(acct.account_id)) == orders_before + 1


def test_evaluate_then_submit_and_restart(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    proposal = _proposal(pred.prediction_id, proposal_id='evalsubmit')
    ev = svc.evaluate_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert ev.status.value == 'APPROVED'
    assert ev.risk_approved is True
    assert ev.order_id is None

    # submit after evaluate should create actual order (same proposal identity)
    sub = svc.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=2))
    assert sub.order_id is not None
    assert sub.risk_approved is True
    assert sub.status.value in {'ORDER_FILLED', 'ORDER_ACCEPTED', 'ORDER_PARTIALLY_FILLED'}
    assert len(engine.store.list_orders(acct.account_id)) == 1

    # restart then submit again => same order, no duplicate
    svc2 = PaperExecutionIntegrationService(execution_store=ExecutionStore(tmp_path / 'exec.db'), paper_engine=PaperExecutionEngine(PaperStore(tmp_path / 'paper.db')), ledger_service=LedgerService(LedgerStore(tmp_path / 'ledger.db')), risk_gate=RiskGate(RiskConfig()))
    sub2 = svc2.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=3))
    assert sub2.order_id == sub.order_id
    assert len(PaperStore(tmp_path / 'paper.db').list_orders(acct.account_id)) == 1


def test_ledger_linkage_idempotent_no_duplicate_logical_links(tmp_path: Path) -> None:
    svc, engine, ledger, acct = _setup(tmp_path)
    candles = _candles()
    pred = _record_prediction(ledger, candles)
    proposal = _proposal(pred.prediction_id, proposal_id='linkidemp')
    rec = svc.submit_proposal(proposal, candles=candles, now=candles[-1].timestamp + timedelta(minutes=1))
    assert rec.order_id is not None
    links1 = ledger.store.list_links(pred.prediction_id)
    n1 = len(links1)
    assert n1 >= 1

    # repeated identical linkage
    for _ in range(3):
        ledger.link_prediction(
            pred.prediction_id, account_id=acct.account_id, trade_proposal_id=proposal['proposal_id'],
            risk_decision_id=rec.risk_decision_id, order_id=rec.order_id,
            link_type='paper_execution', metadata={'execution_id': rec.execution_id, 'status': rec.status.value},
        )
    links2 = ledger.store.list_links(pred.prediction_id)
    assert len(links2) == n1

    # repeated reconciliation does not duplicate
    svc.reconcile(); svc.reconcile()
    links3 = ledger.store.list_links(pred.prediction_id)
    assert len(links3) == n1
    assert len(engine.store.list_orders(acct.account_id)) == 1
