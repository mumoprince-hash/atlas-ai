from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from atlas.paper import (
    OrderSide,
    OrderStatus,
    OrderType,
    PaperExecutionEngine,
    PaperStore,
    PositionStatus,
)


def _engine(tmp_path: Path, *, name: str = "paper.db") -> PaperExecutionEngine:
    store = PaperStore(tmp_path / name)
    return PaperExecutionEngine(store, allow_short=False)


def _d(v: str) -> Decimal:
    return Decimal(v)


def test_single_entry_full_exit_with_fees_accounting_identity(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct1")

    # Buy 2 @ reference 100.00
    buy = engine.submit_order(
        account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY, order_type=OrderType.MARKET,
        quantity="2", reference_price="100.00", idempotency_key="buy1",
    )
    assert buy.status == OrderStatus.FILLED
    # Adverse buy: 100 * 1.00015 = 100.015
    # notional = 200.03
    # entry fee = 200.03 * 0.0001 = 0.02000300
    # cash after buy = 1000 - 200.03 - 0.02000300 = 799.94999700
    acct_after_buy = engine.get_account(acct.account_id)
    assert buy.average_fill_price == _d("100.01500000")
    assert acct_after_buy.cash_balance == _d("799.94999700")

    pos = engine.store.get_open_position(acct.account_id, "AAA")
    assert pos is not None
    assert pos.entry_fee_total == _d("0.02000300")
    assert pos.entry_fee_remaining == _d("0.02000300")

    # Sell 2 @ reference 110.00
    sell = engine.submit_order(
        account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL, order_type=OrderType.MARKET,
        quantity="2", reference_price="110.00", idempotency_key="sell1",
    )
    assert sell.status == OrderStatus.FILLED
    # Adverse sell: 110 * 0.99985 = 109.9835
    # gross = (109.9835 - 100.015) * 2 = 9.9685 * 2 = 19.937
    # exit fee = (109.9835*2) * 0.0001 = 219.967 * 0.0001 = 0.02199670
    # allocated entry fee = 0.02000300
    # net = 19.937 - 0.02000300 - 0.02199670 = 19.89500030
    trade = engine.store.list_trades(acct.account_id)[0]
    assert trade.gross_pnl == _d("19.93700000")
    assert trade.exit_fee == _d("0.02199670")
    assert trade.entry_fee_allocated == _d("0.02000300")
    assert trade.fees == _d("0.04199970")
    assert trade.net_pnl == _d("19.89500030")

    acct_final = engine.get_account(acct.account_id)
    # cash = 799.94999700 + (109.9835*2) - 0.02199670 = 799.94999700 + 219.967 - 0.02199670 = 1019.89500030
    assert acct_final.cash_balance == _d("1019.89500030")
    assert acct_final.realized_pnl == _d("19.89500030")
    assert acct_final.total_equity == _d("1019.89500030")
    assert acct_final.unrealized_pnl == _d("0.00000000")

    closed = engine.store.get_position(pos.position_id)
    assert closed is not None
    assert closed.status == PositionStatus.CLOSED
    assert closed.entry_fee_remaining == _d("0.00000000")
    assert closed.realized_pnl == _d("19.89500030")


def test_partial_exit_allocates_entry_fee_proportionally(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct2")
    engine.submit_order(
        account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY, order_type=OrderType.MARKET,
        quantity="10", reference_price="10.00", idempotency_key="buy",
    )
    # buy fill 10.0015, notional 100.015, entry fee 0.01000150
    pos = engine.store.get_open_position(acct.account_id, "AAA")
    assert pos is not None
    assert pos.entry_fee_total == _d("0.01000150")

    # partial sell 4 @ 12.00
    sell1 = engine.submit_order(
        account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL, order_type=OrderType.MARKET,
        quantity="4", reference_price="12.00", idempotency_key="sell1",
    )
    assert sell1.status == OrderStatus.FILLED
    # sell fill 11.9982, close notional 47.9928, exit fee 0.00479928
    # gross = (11.9982 - 10.0015) * 4 = 1.9967 * 4 = 7.9868
    # allocated entry fee = 0.01000150 * (4/10) = 0.00400060
    # net = 7.9868 - 0.00400060 - 0.00479928 = 7.977999? Wait compute precisely
    t1 = engine.store.list_trades(acct.account_id)[0]
    assert t1.quantity == _d("4.00000000")
    assert t1.gross_pnl == _d("7.98680000")
    assert t1.entry_fee_allocated == _d("0.00400060")
    assert t1.exit_fee == _d("0.00479928")
    assert t1.fees == _d("0.00879988")
    assert t1.net_pnl == _d("7.97799982") or t1.net_pnl == _d("7.97800012")
    # precise: 7.98680000 - 0.00400060 - 0.00479928 = 7.97800012
    assert t1.net_pnl == _d("7.97800012")

    pos_mid = engine.store.get_open_position(acct.account_id, "AAA")
    assert pos_mid is not None
    assert pos_mid.quantity == _d("6.00000000")
    assert pos_mid.entry_fee_remaining == _d("0.00600090")
    assert pos_mid.realized_pnl == _d("7.97800012")


def test_multiple_partial_exits_then_final_close_reconciles(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct3")
    engine.submit_order(
        account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY, order_type=OrderType.MARKET,
        quantity="10", reference_price="10.00", idempotency_key="buy",
    )
    # entry fee total 0.01000150, cash after buy = 1000 - 100.015 - 0.01000150 = 899.97499850
    acct1 = engine.get_account(acct.account_id)
    assert acct1.cash_balance == _d("899.97499850")

    # sell 4 @ 12.00
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="4", reference_price="12.00", idempotency_key="s1")
    # sell 3 @ 11.00
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="3", reference_price="11.00", idempotency_key="s2")
    # sell 3 @ 9.00 (loss)
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="3", reference_price="9.00", idempotency_key="s3")

    trades = engine.store.list_trades(acct.account_id)
    assert len(trades) == 3
    assert sum((t.quantity for t in trades), Decimal(0)) == _d("10.00000000")
    # entry fee allocated must sum to total
    total_alloc = sum((t.entry_fee_allocated for t in trades), Decimal(0))
    assert total_alloc == _d("0.01000150")
    # exit fees per fill
    # s1: 11.9982*4=47.9928 fee 0.00479928
    # s2: 10.99835*3=32.99505 fee 0.00329951 (10.99835=11*0.99985; 32.99505*0.0001=0.003299505 -> quantized)
    # s3: 8.99865*3=26.99595 fee 0.00269960? (26.99595*0.0001=0.002699595)
    assert trades[0].exit_fee == _d("0.00479928")
    expected_s2_exit = (_d("10.99835000") * _d("3") * _d("0.0001")).quantize(_d("0.00000001"))
    expected_s3_exit = (_d("8.99865000") * _d("3") * _d("0.0001")).quantize(_d("0.00000001"))
    assert trades[1].exit_fee == expected_s2_exit
    assert trades[2].exit_fee == expected_s3_exit

    # manual expected net
    # s1 gross (11.9982-10.0015)*4=7.9868 net=7.9868-0.00400060-0.00479928=7.97800012
    assert trades[0].net_pnl == _d("7.97800012")
    # s2 alloc 0.01000150*3/10=0.00300045
    assert trades[1].entry_fee_allocated == _d("0.00300045")
    expected_s2_gross = (_d("10.99835000") - _d("10.00150000")) * _d("3")
    assert trades[1].gross_pnl == expected_s2_gross.quantize(_d("0.00000001"))
    expected_s2_net = (expected_s2_gross - trades[1].entry_fee_allocated - trades[1].exit_fee).quantize(_d("0.00000001"))
    assert trades[1].net_pnl == expected_s2_net
    # s3 is final close: gets remaining entry fee = 0.01000150 - 0.00400060 - 0.00300045 = 0.00300045
    assert trades[2].entry_fee_allocated == _d("0.00300045")
    expected_s3_gross = (_d("8.99865000") - _d("10.00150000")) * _d("3")
    assert trades[2].gross_pnl == expected_s3_gross.quantize(_d("0.00000001"))
    expected_s3_net = (expected_s3_gross - trades[2].entry_fee_allocated - trades[2].exit_fee).quantize(_d("0.00000001"))
    assert trades[2].net_pnl == expected_s3_net

    total_net = sum((t.net_pnl for t in trades), Decimal(0))
    acct_final = engine.get_account(acct.account_id)
    assert acct_final.realized_pnl == total_net
    assert acct_final.unrealized_pnl == _d("0.00000000")
    # cash identity: initial - entry_notional - entry_fee + sum(exit_notionals) - sum(exit_fees)
    expected_cash = _d("1000.00000000") - _d("100.01500000") - _d("0.01000150") + (_d("11.99820000")*_d("4")) - trades[0].exit_fee + (_d("10.99835000")*_d("3")) - trades[1].exit_fee + (_d("8.99865000")*_d("3")) - trades[2].exit_fee
    assert acct_final.cash_balance == expected_cash.quantize(_d("0.00000001"))
    assert acct_final.total_equity == acct_final.cash_balance

    # position closed, no remaining entry fee
    positions = engine.store.list_positions(acct.account_id)
    assert len(positions) == 1
    assert positions[0].status == PositionStatus.CLOSED
    assert positions[0].entry_fee_remaining == _d("0.00000000")
    assert positions[0].realized_pnl == total_net


def test_multiple_entry_fills_fee_attribution(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct4")
    # Two buys build one position
    b1 = engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                             order_type=OrderType.MARKET, quantity="5", reference_price="10.00", idempotency_key="b1")
    b2 = engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                             order_type=OrderType.MARKET, quantity="5", reference_price="20.00", idempotency_key="b2")
    assert b1.status == OrderStatus.FILLED and b2.status == OrderStatus.FILLED
    pos = engine.store.get_open_position(acct.account_id, "AAA")
    assert pos is not None
    # b1 fill 10.0015 fee 0.00500075
    # b2 fill 20.0030 fee 0.01000150
    assert pos.entry_fee_total == _d("0.01500225")
    assert pos.entry_fee_remaining == _d("0.01500225")
    # avg entry = (10.0015*5 + 20.0030*5) / 10 = (50.0075 + 100.015) / 10 = 15.00225
    assert pos.average_entry_price == _d("15.00225000")

    # close half
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="5", reference_price="30.00", idempotency_key="s1")
    t1 = engine.store.list_trades(acct.account_id)[-1]
    assert t1.entry_fee_allocated == _d("0.00750113") or t1.entry_fee_allocated == (_d("0.01500225") * _d("5") / _d("10")).quantize(_d("0.00000001"))
    expected_alloc1 = (_d("0.01500225") * _d("5") / _d("10")).quantize(_d("0.00000001"))
    assert t1.entry_fee_allocated == expected_alloc1
    # close rest
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="5", reference_price="30.00", idempotency_key="s2")
    trades = engine.store.list_trades(acct.account_id)
    total_alloc = sum((t.entry_fee_allocated for t in trades), Decimal(0))
    assert total_alloc == _d("0.01500225")
    # gross total = (29.9955 - 15.00225) * 10 = 14.99325 * 10 = 149.9325
    total_gross = sum((t.gross_pnl for t in trades), Decimal(0))
    assert total_gross == (_d("29.99550000") - _d("15.00225000")) * _d("10")
    total_fees = sum((t.fees for t in trades), Decimal(0))
    total_net = sum((t.net_pnl for t in trades), Decimal(0))
    assert total_net == (total_gross - total_fees).quantize(_d("0.00000001"))
    acct_final = engine.get_account(acct.account_id)
    assert acct_final.realized_pnl == total_net


def test_unrealized_pnl_open_position(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct5")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity="2", reference_price="100.00", idempotency_key="b1")
    # mark to 105
    pos = engine.mark_position(acct.account_id, "AAA", "105.00")
    assert pos is not None
    # unrealized = (105 - 100.015) * 2 = 4.985 * 2 = 9.97
    assert pos.unrealized_pnl == _d("9.97000000")
    acct2 = engine.get_account(acct.account_id)
    # cash = 1000 - 200.03 - 0.02000300 = 799.94999700
    # equity = cash + 105*2 = 799.94999700 + 210 = 1009.94999700
    assert acct2.cash_balance == _d("799.94999700")
    assert acct2.total_equity == _d("1009.94999700")
    assert acct2.unrealized_pnl == _d("9.97000000")


def test_stop_loss_take_profit_and_gap_pricing(tmp_path: Path) -> None:
    # Stop-loss gap through (long): open below stop -> fill at adverse(open)
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct6")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity="1", reference_price="100.00",
                        stop_loss_price="95.00", take_profit_price="110.00", idempotency_key="b1")
    # gap down open 90, low 89
    orders = engine.evaluate_stops(account_id=acct.account_id, symbol="AAA", candle_high="92.00", candle_low="89.00", candle_open="90.00", candle_close="91.00", bar_timestamp="2026-01-02T00:00:00+00:00")
    assert len(orders) == 1
    assert orders[0].status == OrderStatus.FILLED
    # should fill at adverse(open)=90 * 0.99985 = 89.9865 (NOT 95 trigger, NOT 90 raw)
    assert orders[0].average_fill_price == _d("89.98650000")
    trade = engine.store.list_trades(acct.account_id)[0]
    # gross = (89.9865 - 100.015) * 1 = -10.0285
    assert trade.gross_pnl == _d("-10.02850000")
    assert trade.exit_fee == (_d("89.98650000") * _d("1") * _d("0.0001")).quantize(_d("0.00000001"))
    assert trade.entry_fee_allocated == _d("0.01000150")
    assert trade.net_pnl == (trade.gross_pnl - trade.entry_fee_allocated - trade.exit_fee).quantize(_d("0.00000001"))

    # Take-profit gap through (long)
    engine2 = _engine(tmp_path, name="paper2.db")
    acct2 = engine2.create_account(initial_capital="1000.00", account_id="acct7")
    engine2.submit_order(account_id=acct2.account_id, symbol="AAA", side=OrderSide.BUY,
                         order_type=OrderType.MARKET, quantity="1", reference_price="100.00",
                         stop_loss_price="95.00", take_profit_price="110.00", idempotency_key="b1")
    orders2 = engine2.evaluate_stops(account_id=acct2.account_id, symbol="AAA", candle_high="120.00", candle_low="111.00", candle_open="115.00", candle_close="118.00", bar_timestamp="2026-01-02T00:00:00+00:00")
    assert len(orders2) == 1
    # gap up through TP: fill at adverse(open)=115*0.99985=114.98275
    assert orders2[0].average_fill_price == _d("114.98275000")
    trade2 = engine2.store.list_trades(acct2.account_id)[0]
    assert trade2.gross_pnl == (_d("114.98275000") - _d("100.01500000")) * _d("1")
    assert trade2.net_pnl == (trade2.gross_pnl - trade2.entry_fee_allocated - trade2.exit_fee).quantize(_d("0.00000001"))


def test_both_stop_and_target_same_candle_stop_first(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct8")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity="1", reference_price="100.00",
                        stop_loss_price="95.00", take_profit_price="110.00", idempotency_key="b1")
    # candle touches both
    orders = engine.evaluate_stops(account_id=acct.account_id, symbol="AAA", candle_high="111.00", candle_low="94.00", candle_open="100.00", candle_close="100.00", bar_timestamp="2026-01-02T00:00:00+00:00")
    assert len(orders) == 1
    # stop should trigger first at adverse(stop)=95*0.99985=94.98575
    assert orders[0].average_fill_price == _d("94.98575000")
    assert orders[0].metadata.get("trigger") == "stop_loss"
    trade = engine.store.list_trades(acct.account_id)[0]
    assert trade.gross_pnl == (_d("94.98575000") - _d("100.01500000"))
    assert trade.net_pnl < _d("0")


def test_stop_evaluation_idempotent_no_duplicate_exit(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct9")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity="1", reference_price="100.00",
                        stop_loss_price="95.00", idempotency_key="b1")
    o1 = engine.evaluate_stops(account_id=acct.account_id, symbol="AAA", candle_high="96.00", candle_low="94.00", candle_open="96.00", candle_close="94.50", bar_timestamp="2026-01-02T00:00:00+00:00")
    o2 = engine.evaluate_stops(account_id=acct.account_id, symbol="AAA", candle_high="96.00", candle_low="94.00", candle_open="96.00", candle_close="94.50", bar_timestamp="2026-01-02T00:00:00+00:00")
    assert len(o1) == 1
    # second call may return [] because position is already closed; critical invariant is no duplicates
    assert len(o2) <= 1
    trades = engine.store.list_trades(acct.account_id)
    assert len(trades) == 1
    orders = engine.store.list_orders(acct.account_id)
    # buy + one stop exit only
    assert len(orders) == 2
    fills = engine.store.list_fills(acct.account_id)
    # buy fill + exit fill only
    assert len(fills) == 2


def test_restart_preserves_accounting_values(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    engine = PaperExecutionEngine(PaperStore(db))
    acct = engine.create_account(initial_capital="1000.00", account_id="acct_restart")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity="10", reference_price="10.00", idempotency_key="b1")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="4", reference_price="12.00", idempotency_key="s1")
    before = engine.get_account(acct.account_id)
    before_pos = engine.store.get_open_position(acct.account_id, "AAA")
    before_trades = engine.store.list_trades(acct.account_id)
    assert before_pos is not None

    code = r"""
import json, sys
from atlas.paper import PaperStore, PaperExecutionEngine
engine = PaperExecutionEngine(PaperStore(sys.argv[1]))
acct = engine.get_account('acct_restart')
pos = engine.store.get_open_position('acct_restart', 'AAA')
trades = engine.store.list_trades('acct_restart')
print(json.dumps({
  'cash': str(acct.cash_balance),
  'equity': str(acct.total_equity),
  'realized': str(acct.realized_pnl),
  'unrealized': str(acct.unrealized_pnl),
  'pos_qty': str(pos.quantity) if pos else None,
  'pos_entry_fee_remaining': str(pos.entry_fee_remaining) if pos else None,
  'pos_realized': str(pos.realized_pnl) if pos else None,
  'trade_count': len(trades),
  'trade0_net': str(trades[0].net_pnl),
  'trade0_entry_fee_alloc': str(trades[0].entry_fee_allocated),
  'trade0_exit_fee': str(trades[0].exit_fee),
}))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(db)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Decimal(payload["cash"]) == before.cash_balance
    assert Decimal(payload["equity"]) == before.total_equity
    assert Decimal(payload["realized"]) == before.realized_pnl
    assert Decimal(payload["unrealized"]) == before.unrealized_pnl
    assert Decimal(payload["pos_qty"]) == before_pos.quantity
    assert Decimal(payload["pos_entry_fee_remaining"]) == before_pos.entry_fee_remaining
    assert Decimal(payload["pos_realized"]) == before_pos.realized_pnl
    assert payload["trade_count"] == 1
    assert Decimal(payload["trade0_net"]) == before_trades[0].net_pnl
    assert Decimal(payload["trade0_entry_fee_alloc"]) == before_trades[0].entry_fee_allocated
    assert Decimal(payload["trade0_exit_fee"]) == before_trades[0].exit_fee


def test_reconciliation_detects_corrupted_accounting(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    acct = engine.create_account(initial_capital="1000.00", account_id="acct_corrupt")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.BUY,
                        order_type=OrderType.MARKET, quantity="1", reference_price="100.00", idempotency_key="b1")
    engine.submit_order(account_id=acct.account_id, symbol="AAA", side=OrderSide.SELL,
                        order_type=OrderType.MARKET, quantity="1", reference_price="110.00", idempotency_key="s1")
    ok = engine.reconcile(acct.account_id)
    assert ok.ok is True

    # Corrupt trade net_pnl directly in DB
    conn = sqlite3.connect(str(tmp_path / "paper.db"))
    conn.execute("UPDATE trades SET net_pnl='999.00000000' WHERE account_id='acct_corrupt'")
    conn.commit()
    conn.close()

    report = engine.reconcile(acct.account_id)
    assert report.ok is False
    assert any("net_pnl" in issue for issue in report.issues)
    # account marked reconcile required (fail-safe), not silently repaired
    acct_after = engine.get_account(acct.account_id)
    assert acct_after.status == "RECONCILE_REQUIRED"


def test_paper_only_and_live_mode_invariants_intact() -> None:
    from atlas.risk import RiskConfig, RiskGate

    gate = RiskGate(RiskConfig())
    d = gate.evaluate({"symbol": "EUR/USD", "side": "buy", "qty": 1.0, "price": 1.0}, current_equity=1000.0, mode="live")
    assert d.approved is False
    assert "paper" in d.reason.lower()

    # Ensure paper engine module has no live execution hooks
    import atlas.paper.engine as eng
    src = Path(eng.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ["ccxt", "alpaca", "binance", "coinbase", "broker.live", "place_live", "submit_live"]:
        assert forbidden not in src
