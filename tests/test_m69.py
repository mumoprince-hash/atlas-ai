from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from atlas.paper import (
    OrderSide,
    OrderStatus,
    OrderType,
    PaperExecutionEngine,
    PaperStore,
    PositionStatus,
)


def _engine(tmp_path: Path, *, allow_short: bool = False) -> PaperExecutionEngine:
    store = PaperStore(tmp_path / "paper.db")
    return PaperExecutionEngine(store, allow_short=allow_short)


def test_create_and_restore_account_fresh_process(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    engine = PaperExecutionEngine(PaperStore(db))
    engine.create_account(name="primary", initial_capital="100.50", account_id="acct_1")

    # Fresh process restore
    code = r"""
import json, sqlite3, sys
from atlas.paper import PaperStore, PaperExecutionEngine
db = sys.argv[1]
engine = PaperExecutionEngine(PaperStore(db))
acct = engine.get_account('acct_1')
print(json.dumps({
  'account_id': acct.account_id,
  'name': acct.name,
  'initial_capital': str(acct.initial_capital),
  'cash_balance': str(acct.cash_balance),
  'total_equity': str(acct.total_equity),
  'status': acct.status,
}))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(db)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["account_id"] == "acct_1"
    assert payload["name"] == "primary"
    assert Decimal(payload["initial_capital"]) == Decimal("100.50000000")
    assert Decimal(payload["cash_balance"]) == Decimal("100.50000000")
    assert Decimal(payload["total_equity"]) == Decimal("100.50000000")
    assert payload["status"] == "ACTIVE"


def test_decimal_money_arithmetic(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="100.10")
    # Buy 1 unit at 10.00 with default costs (fee 1bps, spread 1bps, slippage 1bps)
    order = engine.submit_order(
        account_id=acct.account_id,
        symbol="BTC/USD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity="1",
        reference_price="10.00",
        idempotency_key="ord-1",
    )
    assert order.status == OrderStatus.FILLED
    acct2 = engine.get_account(acct.account_id)
    # Adverse buy fill = 10 * (1 + (0.5 + 1)/10000) = 10 * 1.00015 = 10.0015
    # fee = 10.0015 * 0.0001 = 0.00100015 (8dp)
    # cash = 100.10 - 10.0015 - 0.00100015 = 90.09749985
    # equity = cash + mark*qty = 90.09749985 + 10.0015 = 100.09899985
    assert acct2.cash_balance == Decimal("90.09749985")
    assert acct2.total_equity == Decimal("100.09899985")
    assert isinstance(acct2.cash_balance, Decimal)


def test_order_lifecycle_and_idempotency(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    o1 = engine.submit_order(
        account_id=acct.account_id,
        symbol="EUR/USD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity="1",
        reference_price="1.1000",
        idempotency_key="same-key",
    )
    o2 = engine.submit_order(
        account_id=acct.account_id,
        symbol="EUR/USD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity="999",  # different payload should not create duplicate
        reference_price="1.1000",
        idempotency_key="same-key",
    )
    assert o1.order_id == o2.order_id
    orders = engine.store.list_orders(acct.account_id)
    assert len(orders) == 1
    assert o1.status in {OrderStatus.FILLED, OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED}


def test_duplicate_idempotency_persisted_across_fresh_process(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    engine = PaperExecutionEngine(PaperStore(db))
    acct = engine.create_account(initial_capital="1000", account_id="acct_dup")
    engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="1.1", idempotency_key="k1",
    )
    code = r"""
import json, sys
from atlas.paper import PaperStore, PaperExecutionEngine, OrderSide, OrderType
db = sys.argv[1]
e = PaperExecutionEngine(PaperStore(db))
o = e.submit_order(account_id='acct_dup', symbol='EUR/USD', side=OrderSide.BUY, order_type=OrderType.MARKET,
    quantity='1', reference_price='1.1', idempotency_key='k1')
orders = e.store.list_orders('acct_dup')
print(json.dumps({'order_id': o.order_id, 'count': len(orders)}))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(db)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["count"] == 1


def test_insufficient_balance_rejected(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="10")
    order = engine.submit_order(
        account_id=acct.account_id,
        symbol="BTC/USD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity="2",
        reference_price="100",
        idempotency_key="too-big",
    )
    assert order.status == OrderStatus.REJECTED
    assert "insufficient" in (order.reject_reason or "").lower()
    acct2 = engine.get_account(acct.account_id)
    assert acct2.cash_balance == Decimal("10.00000000")


def test_invalid_order_rejected(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    order = engine.submit_order(
        account_id=acct.account_id,
        symbol="EUR/USD",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity="1",
        limit_price=None,
        reference_price="1.1",
        idempotency_key="bad-limit",
    )
    assert order.status == OrderStatus.REJECTED
    assert "limit_price" in (order.reject_reason or "")


def test_limit_order_unmarketable_stays_accepted(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    order = engine.submit_order(
        account_id=acct.account_id,
        symbol="EUR/USD",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity="1",
        limit_price="1.0000",
        reference_price="1.1000",
        idempotency_key="limit-wait",
    )
    assert order.status == OrderStatus.ACCEPTED
    assert order.filled_quantity == Decimal("0.00000000")


def test_market_and_limit_fill_simulation(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    m = engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="1.1000", idempotency_key="m1",
    )
    assert m.status == OrderStatus.FILLED
    assert m.average_fill_price is not None
    assert m.average_fill_price > Decimal("1.10000000")  # adverse buy fill

    l = engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.SELL,
        order_type=OrderType.LIMIT, quantity="1", limit_price="1.0000", reference_price="1.2000", idempotency_key="l1",
    )
    assert l.status == OrderStatus.FILLED
    assert l.average_fill_price is not None
    assert l.average_fill_price < Decimal("1.20000000")  # adverse sell fill


def test_partial_fill(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    order = engine.submit_order(
        account_id=acct.account_id,
        symbol="EUR/USD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity="10",
        reference_price="1.0",
        max_fill_quantity="4",
        idempotency_key="partial-1",
    )
    assert order.status == OrderStatus.PARTIALLY_FILLED
    assert order.filled_quantity == Decimal("4.00000000")
    assert order.remaining_quantity == Decimal("6.00000000")


def test_position_open_and_close_realized_pnl(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    buy = engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="100", idempotency_key="buy1",
    )
    assert buy.status == OrderStatus.FILLED
    pos = engine.store.get_open_position(acct.account_id, "EUR/USD")
    assert pos is not None
    assert pos.status == PositionStatus.OPEN
    assert pos.quantity == Decimal("1.00000000")

    sell = engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.SELL,
        order_type=OrderType.MARKET, quantity="1", reference_price="110", idempotency_key="sell1",
    )
    assert sell.status == OrderStatus.FILLED
    pos2 = engine.store.get_open_position(acct.account_id, "EUR/USD")
    assert pos2 is None
    trades = engine.store.list_trades(acct.account_id)
    assert len(trades) == 1
    assert trades[0].net_pnl > 0
    acct2 = engine.get_account(acct.account_id)
    assert acct2.realized_pnl > 0
    assert acct2.total_equity > Decimal("1000.00000000")


def test_partial_position_close(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="2", reference_price="100", idempotency_key="b1",
    )
    engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.SELL,
        order_type=OrderType.MARKET, quantity="1", reference_price="105", idempotency_key="s1",
    )
    pos = engine.store.get_open_position(acct.account_id, "EUR/USD")
    assert pos is not None
    assert pos.quantity == Decimal("1.00000000")
    trades = engine.store.list_trades(acct.account_id)
    assert len(trades) == 1
    assert trades[0].quantity == Decimal("1.00000000")


def test_stop_loss_and_take_profit_and_duplicate_exit_prevention(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="100",
        stop_loss_price="95", take_profit_price="110", idempotency_key="entry-sl",
    )
    pos = engine.store.get_open_position(acct.account_id, "EUR/USD")
    assert pos is not None
    # Same bar should trigger stop first when both touched (conservative rule)
    exits = engine.evaluate_stops(
        account_id=acct.account_id, symbol="EUR/USD",
        candle_high="111", candle_low="94", candle_open="100", candle_close="96",
        bar_timestamp="2026-01-01T00:00:00+00:00",
    )
    assert len(exits) == 1
    assert exits[0].metadata.get("trigger") == "stop_loss"
    assert engine.store.get_open_position(acct.account_id, "EUR/USD") is None

    # Duplicate evaluation same bar must not create second exit
    exits2 = engine.evaluate_stops(
        account_id=acct.account_id, symbol="EUR/USD",
        candle_high="111", candle_low="94", candle_open="100", candle_close="96",
        bar_timestamp="2026-01-01T00:00:00+00:00",
    )
    assert len(exits2) == 0 or all(e.idempotency_key.startswith("exit:") for e in exits2)
    trades = engine.store.list_trades(acct.account_id)
    assert len(trades) == 1


def test_gap_through_stop_uses_open(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="100",
        stop_loss_price="95", idempotency_key="gap-entry",
    )
    exits = engine.evaluate_stops(
        account_id=acct.account_id, symbol="EUR/USD",
        candle_high="93", candle_low="90", candle_open="92", candle_close="91",
        bar_timestamp="2026-01-02T00:00:00+00:00",
    )
    assert len(exits) == 1
    # Gap through: fill should be based on open (92) adverse, not stop (95)
    assert exits[0].average_fill_price is not None
    assert exits[0].average_fill_price < Decimal("95.00000000")


def test_restart_restore_orders_positions_trades(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    e1 = PaperExecutionEngine(PaperStore(db))
    acct = e1.create_account(name="restart", initial_capital="1000", account_id="acct_r")
    e1.submit_order(account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="100", idempotency_key="r1")
    e1.submit_order(account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.SELL,
        order_type=OrderType.MARKET, quantity="1", reference_price="101", idempotency_key="r2")

    e2 = PaperExecutionEngine(PaperStore(db))
    acct2 = e2.get_account("acct_r")
    orders = e2.store.list_orders("acct_r")
    trades = e2.store.list_trades("acct_r")
    positions = e2.store.list_positions("acct_r")
    assert len(orders) == 2
    assert len(trades) == 1
    assert len(positions) >= 1
    assert acct2.status == "ACTIVE"


def test_reconciliation_detects_manual_corruption(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    engine = PaperExecutionEngine(PaperStore(db))
    acct = engine.create_account(initial_capital="1000", account_id="acct_c")
    engine.submit_order(account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="100", idempotency_key="c1")

    # Corrupt stored equity manually
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE accounts SET total_equity='999999.00000000' WHERE account_id='acct_c'")
    conn.commit()
    conn.close()

    engine2 = PaperExecutionEngine(PaperStore(db))
    report = engine2.reconcile("acct_c")
    assert report.ok is False
    assert any("equity mismatch" in i.lower() for i in report.issues)
    acct2 = engine2.get_account("acct_c")
    assert acct2.status == "RECONCILE_REQUIRED"


def test_foreign_key_integrity_enforced(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    store = PaperStore(db)
    with pytest.raises(sqlite3.IntegrityError), store.transaction() as conn:
        conn.execute(
            """INSERT INTO orders (order_id,account_id,symbol,side,order_type,quantity,filled_quantity,remaining_quantity,
               requested_price,limit_price,average_fill_price,stop_loss_price,take_profit_price,fee_total,status,
               idempotency_key,reject_reason,created_at,updated_at,submitted_at,filled_at,cancelled_at,expires_at,note,metadata_json)
               VALUES ('o1','missing','EUR/USD','buy','market','1','0','1',NULL,NULL,NULL,NULL,NULL,'0','NEW','k',NULL,'t','t',NULL,NULL,NULL,NULL,NULL,'{}')"""
        )


def test_schema_migration_versioned(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    PaperStore(db)
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT version FROM schema_version ORDER BY version").fetchall()
    conn.close()
    # v1 base schema + v2 accounting-fee attribution migration
    assert rows == [(1,), (2,)]


def test_failed_transaction_rolls_back(tmp_path: Path) -> None:
    """A forced failure mid-transaction must not leave partial state."""
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    # Monkeypatch store.insert_fill to fail after order insert would be complex;
    # instead verify transaction context rolls back on exception.
    store = engine.store
    before_orders = len(store.list_orders(acct.account_id))
    with pytest.raises(RuntimeError), store.transaction() as conn:
        conn.execute(
            """INSERT INTO orders (order_id,account_id,symbol,side,order_type,quantity,filled_quantity,remaining_quantity,
               requested_price,limit_price,average_fill_price,stop_loss_price,take_profit_price,fee_total,status,
               idempotency_key,reject_reason,created_at,updated_at,submitted_at,filled_at,cancelled_at,expires_at,note,metadata_json)
               VALUES ('o_bad',?,'EUR/USD','buy','market','1','0','1',NULL,NULL,NULL,NULL,NULL,'0','NEW','k-bad',NULL,'t','t',NULL,NULL,NULL,NULL,NULL,'{}')""",
            (acct.account_id,),
        )
        raise RuntimeError("boom")
    after_orders = len(store.list_orders(acct.account_id))
    assert after_orders == before_orders


def test_corrupted_db_detected(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    engine = PaperExecutionEngine(PaperStore(db))
    engine.create_account(initial_capital="1000", account_id="acct_x")
    # Corrupt file bytes
    db.write_bytes(b"not a sqlite db")
    with pytest.raises(sqlite3.DatabaseError):
        PaperExecutionEngine(PaperStore(db))


def test_paper_only_no_live_flags(tmp_path: Path) -> None:
    # Ensure no live-trading surface exists in paper package.
    import atlas.paper.engine as eng
    src = Path(eng.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ["ccxt", "alpaca", "binance", "coinbasepro", "place_real_order", "live_order", "api_key"]:
        assert forbidden not in src


def test_risk_gate_still_blocks_live_mode() -> None:
    from atlas.models import Side, TradeProposal, utc_now
    from atlas.risk import RiskConfig, RiskGate
    gate = RiskGate(RiskConfig())
    proposal = TradeProposal("EUR/USD", Side.BUY, 1.0, 0.99, 1.0, "test", utc_now())
    decision = gate.evaluate(proposal, current_equity=100.0, mode="live")
    assert not decision.approved
    assert "paper" in decision.reason.lower()


def test_sell_without_position_rejected_when_shorts_disabled(tmp_path: Path) -> None:
    engine = _engine(tmp_path, allow_short=False)
    acct = engine.create_account(initial_capital="1000")
    order = engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.SELL,
        order_type=OrderType.MARKET, quantity="1", reference_price="1.1", idempotency_key="short1",
    )
    assert order.status == OrderStatus.REJECTED
    assert "short" in (order.reject_reason or "").lower()


def test_reconcile_failure_blocks_new_orders(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    engine = PaperExecutionEngine(PaperStore(db))
    engine.create_account(initial_capital="1000", account_id="acct_block")
    # Force inconsistency
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE accounts SET total_equity='1.00000000' WHERE account_id='acct_block'")
    conn.commit()
    conn.close()
    report = engine.reconcile("acct_block")
    assert not report.ok
    order = engine.submit_order(
        account_id="acct_block", symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.MARKET, quantity="1", reference_price="1.0", idempotency_key="after-reconcile-fail",
    )
    assert order.status == OrderStatus.REJECTED
    assert "not active" in (order.reject_reason or "").lower()


def test_cancel_order(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000")
    # unmarketable limit stays accepted
    order = engine.submit_order(
        account_id=acct.account_id, symbol="EUR/USD", side=OrderSide.BUY,
        order_type=OrderType.LIMIT, quantity="1", limit_price="1.0", reference_price="2.0", idempotency_key="cancel-me",
    )
    assert order.status == OrderStatus.ACCEPTED
    cancelled = engine.cancel_order(acct.account_id, order.order_id)
    assert cancelled.status == OrderStatus.CANCELLED


def test_schema_init_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    PaperStore(db)
    PaperStore(db)  # should not fail
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT version FROM schema_version ORDER BY version").fetchall()
    conn.close()
    assert rows == [(1,), (2,)]

