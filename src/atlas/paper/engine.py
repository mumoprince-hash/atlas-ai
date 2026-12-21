from __future__ import annotations

import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from atlas.backtest.costs import CostModel

from .models import (
    TERMINAL_ORDER_STATUSES,
    AccountState,
    AccountStatus,
    FillRecord,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionRecord,
    PositionStatus,
    ReconciliationReport,
    TradeRecord,
    money,
    qty_decimal,
    to_decimal,
    utc_now_iso,
)
from .store import PaperStore, PaperStoreError


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True)
class FillSimulation:
    fillable: bool
    quantity: Decimal = Decimal(0)
    price: Decimal = Decimal(0)
    reason: str = ""


class PaperExecutionEngine:
    """Paper-only execution engine with persistent SQLite state.

    Safety invariants:
    - no live broker/exchange connectivity
    - no real-money transfers
    - no model-to-broker direct execution (engine accepts explicit order requests)
    - RiskGate remains external/authoritative; this engine does not bypass it
    """

    def __init__(
        self,
        store: PaperStore,
        *,
        cost_model: CostModel | None = None,
        allow_short: bool = False,
    ) -> None:
        self.store = store
        self.cost_model = cost_model or CostModel()
        self.allow_short = allow_short

    # ------------------------------------------------------------------
    # Accounts
    # ------------------------------------------------------------------
    def create_account(
        self,
        *,
        name: str = "default",
        account_id: str | None = None,
        initial_capital: Decimal | float | str = "0",
        base_currency: str = "USD",
        metadata: dict[str, Any] | None = None,
    ) -> AccountState:
        return self.store.create_account(
            account_id=account_id or _id("acct"),
            name=name,
            base_currency=base_currency,
            initial_capital=initial_capital,
            metadata=metadata,
        )

    def get_account(self, account_id: str) -> AccountState:
        account = self.store.get_account(account_id)
        if account is None:
            raise PaperStoreError(f"account not found: {account_id}")
        return account

    def list_accounts(self) -> list[AccountState]:
        return self.store.list_accounts()

    # ------------------------------------------------------------------
    # Order submission / cancellation
    # ------------------------------------------------------------------
    def submit_order(
        self,
        *,
        account_id: str,
        symbol: str,
        side: OrderSide | str,
        order_type: OrderType | str,
        quantity: Decimal | float | str,
        idempotency_key: str,
        limit_price: Decimal | float | str | None = None,
        stop_loss_price: Decimal | float | str | None = None,
        take_profit_price: Decimal | float | str | None = None,
        reference_price: Decimal | float | str | None = None,
        requested_price: Decimal | float | str | None = None,
        max_fill_quantity: Decimal | float | str | None = None,
        note: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> OrderRecord:
        side = OrderSide(side)
        order_type = OrderType(order_type)
        qty = qty_decimal(quantity, name="quantity")
        if qty <= 0:
            return self._reject_new(
                account_id=account_id, symbol=symbol, side=side, order_type=order_type,
                quantity=qty, idempotency_key=idempotency_key, requested_price=requested_price,
                limit_price=limit_price, stop_loss_price=stop_loss_price, take_profit_price=take_profit_price,
                reason="quantity must be positive", note=note, metadata=metadata,
            )
        if not idempotency_key or not idempotency_key.strip():
            raise ValueError("idempotency_key is required")

        existing = self.store.get_order_by_idempotency(account_id, idempotency_key)
        if existing is not None:
            return existing

        limit = money(limit_price, name="limit_price") if limit_price is not None else None
        ref = money(reference_price, name="reference_price") if reference_price is not None else None
        req = money(requested_price, name="requested_price") if requested_price is not None else (limit or ref)
        sl = money(stop_loss_price, name="stop_loss_price") if stop_loss_price is not None else None
        tp = money(take_profit_price, name="take_profit_price") if take_profit_price is not None else None
        max_fill = qty_decimal(max_fill_quantity, name="max_fill_quantity") if max_fill_quantity is not None else qty

        if order_type == OrderType.LIMIT and limit is None:
            return self._reject_new(
                account_id=account_id, symbol=symbol, side=side, order_type=order_type,
                quantity=qty, idempotency_key=idempotency_key, requested_price=req,
                limit_price=limit, stop_loss_price=sl, take_profit_price=tp,
                reason="limit_price is required for limit orders", note=note, metadata=metadata,
            )
        if order_type == OrderType.MARKET and ref is None:
            return self._reject_new(
                account_id=account_id, symbol=symbol, side=side, order_type=order_type,
                quantity=qty, idempotency_key=idempotency_key, requested_price=req,
                limit_price=limit, stop_loss_price=sl, take_profit_price=tp,
                reason="reference_price is required for market order simulation", note=note, metadata=metadata,
            )
        if ref is not None and ref <= 0:
            return self._reject_new(
                account_id=account_id, symbol=symbol, side=side, order_type=order_type,
                quantity=qty, idempotency_key=idempotency_key, requested_price=req,
                limit_price=limit, stop_loss_price=sl, take_profit_price=tp,
                reason="reference_price must be positive", note=note, metadata=metadata,
            )

        now = utc_now_iso()
        order = OrderRecord(
            order_id=_id("ord"),
            account_id=account_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=qty,
            filled_quantity=Decimal("0.00000000"),
            remaining_quantity=qty,
            requested_price=req,
            limit_price=limit,
            average_fill_price=None,
            stop_loss_price=sl,
            take_profit_price=tp,
            fee_total=Decimal("0.00000000"),
            status=OrderStatus.NEW,
            idempotency_key=idempotency_key,
            reject_reason=None,
            created_at=now,
            updated_at=now,
            submitted_at=now,
            note=note,
            metadata=metadata or {},
        )

        with self.store.transaction() as conn:
            # Recheck idempotency inside transaction.
            row = conn.execute(
                "SELECT order_id FROM orders WHERE account_id=? AND idempotency_key=?",
                (account_id, idempotency_key),
            ).fetchone()
            if row is not None:
                existing = self.store.get_order(str(row["order_id"]))
                assert existing is not None
                return existing

            account_row = conn.execute(
                "SELECT * FROM accounts WHERE account_id=?", (account_id,)
            ).fetchone()
            if account_row is None:
                raise PaperStoreError(f"account not found: {account_id}")
            account = self.store._account_from_row(account_row)
            if account.status != AccountStatus.ACTIVE.value:
                order = self._reject_record(order, "account is not active for new orders", now)
                self.store.insert_order(order, conn=conn)
                return order

            # Pre-trade validation.
            rejection = self._validate_order(account, order, ref, conn=conn)
            if rejection is not None:
                order = self._reject_record(order, rejection, now)
                self.store.insert_order(order, conn=conn)
                return order

            # Accept then attempt fill.
            order = self._with_status(order, OrderStatus.ACCEPTED, now)
            self.store.insert_order(order, conn=conn)
            order, account = self._attempt_fill(order, account, ref, max_fill, now, conn)
            self.store.save_account(account, conn=conn)
            return order

    def cancel_order(self, account_id: str, order_id: str, *, reason: str = "cancelled by user") -> OrderRecord:
        now = utc_now_iso()
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE account_id=? AND order_id=?",
                (account_id, order_id),
            ).fetchone()
            if row is None:
                raise PaperStoreError(f"order not found: {order_id}")
            order = self.store._order_from_row(row)
            if order.status in TERMINAL_ORDER_STATUSES:
                return order
            order = OrderRecord(
                **{**order.__dict__, "status": OrderStatus.CANCELLED, "updated_at": now, "cancelled_at": now, "reject_reason": reason}
            )
            self.store.update_order(order, conn=conn)
            return order

    # ------------------------------------------------------------------
    # Simulation helpers
    # ------------------------------------------------------------------
    def _validate_order(
        self,
        account: AccountState,
        order: OrderRecord,
        reference_price: Decimal | None,
        *,
        conn: Any,
    ) -> str | None:
        if order.quantity <= 0:
            return "quantity must be positive"
        if order.order_type == OrderType.LIMIT and (order.limit_price is None or order.limit_price <= 0):
            return "limit_price must be positive"
        if order.order_type == OrderType.MARKET and (reference_price is None or reference_price <= 0):
            return "reference_price must be positive"

        # Determine effective price for affordability check.
        price = reference_price if reference_price is not None else order.limit_price
        if price is None or price <= 0:
            return "unable to determine price for validation"
        adverse = self._adverse_price(order.side, price)
        notional = adverse * order.quantity
        fee = money(Decimal(str(self.cost_model.fee(float(notional)))), name="fee")
        total = notional + fee

        # Position-aware checks (single net position per symbol).
        pos_row = conn.execute(
            """
            SELECT * FROM positions WHERE account_id=? AND symbol=? AND status=?
            ORDER BY opened_at DESC LIMIT 1
            """,
            (account.account_id, order.symbol, PositionStatus.OPEN.value),
        ).fetchone()
        pos = self.store._position_from_row(pos_row) if pos_row else None

        if order.side == OrderSide.BUY:
            # Buying can close/reduce an open short, or open/increase a long.
            if pos is None or pos.side == OrderSide.BUY:
                if total > account.available_balance:
                    return "insufficient available balance"
            elif pos.side == OrderSide.SELL:
                # Closing short: require enough cash to cover worst-case close cost.
                close_qty = min(order.quantity, pos.quantity)
                close_notional = adverse * close_qty
                close_fee = money(Decimal(str(self.cost_model.fee(float(close_notional)))), name="fee")
                # For short, proceeds were already credited at open; closing buys back.
                if close_notional + close_fee > account.available_balance + (pos.average_entry_price * close_qty):
                    return "insufficient balance to close short position"
                if order.quantity > pos.quantity and not self.allow_short:
                    # Would flip to long; require funds for remaining.
                    remaining = order.quantity - pos.quantity
                    rem_total = (adverse * remaining) + money(Decimal(str(self.cost_model.fee(float(adverse * remaining)))), name="fee")
                    if rem_total > account.available_balance:
                        return "insufficient available balance for long remainder"
        else:  # SELL
            if pos is not None and pos.side == OrderSide.BUY:
                # Selling long is allowed up to position size; no cash needed except fees covered by proceeds.
                # If selling more than position (flip short), reject unless shorting allowed.
                if order.quantity > pos.quantity and not self.allow_short:
                    return "short selling is disabled"
                if order.quantity > pos.quantity and self.allow_short:
                    # require margin-like available balance for short excess (conservative: full notional)
                    excess = order.quantity - pos.quantity
                    excess_total = (adverse * excess) + money(Decimal(str(self.cost_model.fee(float(adverse * excess)))), name="fee")
                    if excess_total > account.available_balance:
                        return "insufficient available balance for short exposure"
            else:
                if not self.allow_short:
                    return "short selling is disabled"
                if total > account.available_balance:
                    return "insufficient available balance for short exposure"
        return None

    def _adverse_price(self, side: OrderSide, reference_price: Decimal) -> Decimal:
        # Use float cost model for consistency with backtester, then convert back to Decimal money.
        px = float(reference_price)
        if side == OrderSide.BUY:
            filled = self.cost_model.buy_fill(px)
        else:
            filled = self.cost_model.sell_fill(px)
        return money(Decimal(str(filled)), name="fill_price")

    def _simulate_fill(
        self,
        order: OrderRecord,
        reference_price: Decimal | None,
        max_fill_quantity: Decimal,
    ) -> FillSimulation:
        if reference_price is None:
            if order.order_type == OrderType.LIMIT and order.limit_price is not None:
                reference_price = order.limit_price
            else:
                return FillSimulation(False, reason="no reference price")
        if reference_price <= 0:
            return FillSimulation(False, reason="invalid reference price")

        if order.order_type == OrderType.LIMIT:
            assert order.limit_price is not None
            if order.side == OrderSide.BUY and reference_price > order.limit_price:
                return FillSimulation(False, reason="limit price not marketable")
            if order.side == OrderSide.SELL and reference_price < order.limit_price:
                return FillSimulation(False, reason="limit price not marketable")
            # Conservative fill: adverse price bounded by limit.
            adverse = self._adverse_price(order.side, reference_price)
            if order.side == OrderSide.BUY:
                price = min(adverse, order.limit_price)
            else:
                price = max(adverse, order.limit_price)
        else:
            price = self._adverse_price(order.side, reference_price)

        qty = min(order.remaining_quantity, max_fill_quantity)
        if qty <= 0:
            return FillSimulation(False, reason="no fill quantity")
        return FillSimulation(True, quantity=qty, price=money(price, name="fill_price"))

    def _attempt_fill(
        self,
        order: OrderRecord,
        account: AccountState,
        reference_price: Decimal | None,
        max_fill_quantity: Decimal,
        now: str,
        conn: Any,
    ) -> tuple[OrderRecord, AccountState]:
        sim = self._simulate_fill(order, reference_price, max_fill_quantity)
        if not sim.fillable:
            # Limit order can rest as accepted (no fill). Market order with no fill is rejected.
            if order.order_type == OrderType.MARKET:
                order = self._reject_record(order, sim.reason or "market order not fillable", now)
                self.store.update_order(order, conn=conn)
            return order, account

        fill_qty = sim.quantity
        fill_price = sim.price
        notional = money(fill_qty * fill_price, name="notional")
        fee = money(Decimal(str(self.cost_model.fee(float(notional)))), name="fee")
        fill = FillRecord(
            fill_id=_id("fill"),
            order_id=order.order_id,
            account_id=order.account_id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            price=fill_price,
            fee=fee,
            slippage_bps=to_decimal(self.cost_model.slippage_bps, name="slippage_bps"),
            spread_bps=to_decimal(self.cost_model.spread_bps, name="spread_bps"),
            notional=notional,
            realized_pnl=Decimal("0.00000000"),
            timestamp=now,
            note="paper simulated fill",
            metadata={"reference_price": str(reference_price) if reference_price is not None else None},
        )

        # Apply fill to position/account.
        account, realized = self._apply_fill_to_account_and_position(account, order, fill, now, conn)
        fill = FillRecord(**{**fill.__dict__, "realized_pnl": realized})
        self.store.insert_fill(fill, conn=conn)

        new_filled = money(order.filled_quantity + fill_qty, name="filled_quantity")
        remaining = money(order.quantity - new_filled, name="remaining_quantity")
        if remaining < 0:
            remaining = Decimal("0.00000000")
        avg = fill_price
        if order.average_fill_price is not None and order.filled_quantity > 0:
            total_notional = (order.average_fill_price * order.filled_quantity) + (fill_price * fill_qty)
            avg = money(total_notional / new_filled, name="average_fill_price")
        status = OrderStatus.FILLED if remaining == 0 else OrderStatus.PARTIALLY_FILLED
        order = OrderRecord(
            **{
                **order.__dict__,
                "filled_quantity": new_filled,
                "remaining_quantity": remaining,
                "average_fill_price": avg,
                "fee_total": money(order.fee_total + fee, name="fee_total"),
                "status": status,
                "updated_at": now,
                "filled_at": now if status == OrderStatus.FILLED else order.filled_at,
            }
        )
        self.store.update_order(order, conn=conn)
        return order, account

    # ------------------------------------------------------------------
    # Position / account application
    # ------------------------------------------------------------------
    def _apply_fill_to_account_and_position(
        self,
        account: AccountState,
        order: OrderRecord,
        fill: FillRecord,
        now: str,
        conn: Any,
    ) -> tuple[AccountState, Decimal]:
        """Apply one fill. Returns (updated_account, realized_pnl_for_fill)."""
        pos_row = conn.execute(
            """
            SELECT * FROM positions WHERE account_id=? AND symbol=? AND status=?
            ORDER BY opened_at DESC LIMIT 1
            """,
            (account.account_id, order.symbol, PositionStatus.OPEN.value),
        ).fetchone()
        pos = self.store._position_from_row(pos_row) if pos_row else None

        cash = account.cash_balance
        realized_total = account.realized_pnl
        realized_for_fill = Decimal("0.00000000")

        if pos is None:
            if order.side == OrderSide.SELL and not self.allow_short:
                raise PaperStoreError("short selling is disabled")
            if order.side == OrderSide.BUY:
                cash = money(cash - fill.notional - fill.fee, name="cash_balance")
            else:
                # Short open: receive notional, pay fee.
                cash = money(cash + fill.notional - fill.fee, name="cash_balance")
            new_pos = PositionRecord(
                position_id=_id("pos"),
                account_id=account.account_id,
                symbol=order.symbol,
                side=order.side,
                quantity=fill.quantity,
                average_entry_price=fill.price,
                current_mark_price=fill.price,
                stop_loss_price=order.stop_loss_price,
                take_profit_price=order.take_profit_price,
                unrealized_pnl=Decimal("0.00000000"),
                realized_pnl=Decimal("0.00000000"),
                status=PositionStatus.OPEN,
                opened_at=now,
                updated_at=now,
                opening_order_id=order.order_id,
                last_order_id=order.order_id,
                entry_fee_total=money(fill.fee, name="fee"),
                entry_fee_remaining=money(fill.fee, name="fee"),
                metadata={"source": "paper_engine"},
            )
            self.store.insert_position(new_pos, conn=conn)
        elif pos.side == order.side:
            if order.side == OrderSide.BUY:
                cash = money(cash - fill.notional - fill.fee, name="cash_balance")
            else:
                cash = money(cash + fill.notional - fill.fee, name="cash_balance")
            new_qty = money(pos.quantity + fill.quantity, name="quantity")
            new_avg = money(
                ((pos.average_entry_price * pos.quantity) + (fill.price * fill.quantity)) / new_qty,
                name="average_entry_price",
            )
            pos = PositionRecord(
                **{**pos.__dict__,
                   "quantity": new_qty,
                   "average_entry_price": new_avg,
                   "current_mark_price": fill.price,
                   "updated_at": now,
                   "last_order_id": order.order_id,
                   "stop_loss_price": order.stop_loss_price or pos.stop_loss_price,
                   "take_profit_price": order.take_profit_price or pos.take_profit_price,
                   "unrealized_pnl": self._unrealized(pos.side, new_avg, fill.price, new_qty),
                   "entry_fee_total": money(pos.entry_fee_total + fill.fee, name="fee"),
                   "entry_fee_remaining": money(pos.entry_fee_remaining + fill.fee, name="fee"),
                }
            )
            self.store.update_position(pos, conn=conn)
        else:
            close_qty = min(fill.quantity, pos.quantity)
            if close_qty <= 0:
                raise PaperStoreError("invalid close quantity")
            realized_for_fill = self._realized_pnl(pos.side, pos.average_entry_price, fill.price, close_qty)
            close_fee = money(fill.fee * (close_qty / fill.quantity), name="fee") if fill.quantity > 0 else fill.fee
            # Allocate entry fee proportionally to the closed portion of the remaining position.
            # This preserves net P&L across partial closes without double-counting (entry fee
            # was already deducted from cash at open; we attribute it here to realized P&L only).
            allocated_entry_fee = money(pos.entry_fee_remaining * (close_qty / pos.quantity), name="fee")
            if close_qty == pos.quantity:
                # Final close: consume any residual rounding dust to keep identities exact.
                allocated_entry_fee = money(pos.entry_fee_remaining, name="fee")
            realized_for_fill_net = money(realized_for_fill - allocated_entry_fee - close_fee, name="realized_pnl")

            if order.side == OrderSide.SELL:
                cash = money(cash + (fill.price * close_qty) - close_fee, name="cash_balance")
            else:
                cash = money(cash - (fill.price * close_qty) - close_fee, name="cash_balance")

            realized_total = money(realized_total + realized_for_fill_net, name="realized_pnl")
            remaining_pos_qty = money(pos.quantity - close_qty, name="quantity")
            remaining_entry_fee = money(pos.entry_fee_remaining - allocated_entry_fee, name="fee")
            remaining_entry_fee = max(remaining_entry_fee, Decimal("0.00000000"))

            trade = TradeRecord(
                trade_id=_id("trd"),
                account_id=account.account_id,
                symbol=pos.symbol,
                side=pos.side,
                quantity=close_qty,
                entry_price=pos.average_entry_price,
                exit_price=fill.price,
                gross_pnl=money(realized_for_fill, name="gross_pnl"),
                fees=money(allocated_entry_fee + close_fee, name="fee"),
                net_pnl=realized_for_fill_net,
                opened_at=pos.opened_at,
                closed_at=now,
                entry_order_id=pos.opening_order_id,
                exit_order_id=order.order_id,
                position_id=pos.position_id,
                note="position closed" if remaining_pos_qty == 0 else "position partially closed",
                entry_fee_allocated=allocated_entry_fee,
                exit_fee=close_fee,
                metadata={},
            )
            self.store.insert_trade(trade, conn=conn)

            if remaining_pos_qty == 0:
                closed_pos = PositionRecord(
                    **{**pos.__dict__,
                       "quantity": Decimal("0.00000000"),
                       "current_mark_price": fill.price,
                       "unrealized_pnl": Decimal("0.00000000"),
                       "realized_pnl": money(pos.realized_pnl + realized_for_fill_net, name="realized_pnl"),
                       "status": PositionStatus.CLOSED,
                       "updated_at": now,
                       "closed_at": now,
                       "last_order_id": order.order_id,
                       "entry_fee_remaining": Decimal("0.00000000"),
                    }
                )
                self.store.update_position(closed_pos, conn=conn)
            else:
                reduced_pos = PositionRecord(
                    **{**pos.__dict__,
                       "quantity": remaining_pos_qty,
                       "current_mark_price": fill.price,
                       "unrealized_pnl": self._unrealized(pos.side, pos.average_entry_price, fill.price, remaining_pos_qty),
                       "realized_pnl": money(pos.realized_pnl + realized_for_fill_net, name="realized_pnl"),
                       "updated_at": now,
                       "last_order_id": order.order_id,
                       "entry_fee_remaining": remaining_entry_fee,
                    }
                )
                self.store.update_position(reduced_pos, conn=conn)

            flip_qty = money(fill.quantity - close_qty, name="quantity")
            if flip_qty > 0:
                if not self.allow_short and order.side == OrderSide.SELL:
                    raise PaperStoreError("short selling is disabled")
                open_fee = money(fill.fee - close_fee, name="fee")
                if order.side == OrderSide.BUY:
                    cash = money(cash - (fill.price * flip_qty) - open_fee, name="cash_balance")
                else:
                    cash = money(cash + (fill.price * flip_qty) - open_fee, name="cash_balance")
                new_pos = PositionRecord(
                    position_id=_id("pos"),
                    account_id=account.account_id,
                    symbol=order.symbol,
                    side=order.side,
                    quantity=flip_qty,
                    average_entry_price=fill.price,
                    current_mark_price=fill.price,
                    stop_loss_price=order.stop_loss_price,
                    take_profit_price=order.take_profit_price,
                    unrealized_pnl=Decimal("0.00000000"),
                    realized_pnl=Decimal("0.00000000"),
                    status=PositionStatus.OPEN,
                    opened_at=now,
                    updated_at=now,
                    opening_order_id=order.order_id,
                    last_order_id=order.order_id,
                    entry_fee_total=money(open_fee, name="fee"),
                    entry_fee_remaining=money(open_fee, name="fee"),
                    metadata={"source": "flip"},
                )
                self.store.insert_position(new_pos, conn=conn)

            realized_for_fill = realized_for_fill_net

        account = self._refresh_account_snapshot(account.account_id, conn, cash_override=cash, realized_override=realized_total)
        return account, realized_for_fill

    def _refresh_account_snapshot(
        self,
        account_id: str,
        conn: Any,
        *,
        cash_override: Decimal | None = None,
        realized_override: Decimal | None = None,
    ) -> AccountState:
        row = conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
        if row is None:
            raise PaperStoreError(f"account not found: {account_id}")
        account = self.store._account_from_row(row)
        cash = money(cash_override if cash_override is not None else account.cash_balance, name="cash_balance")
        realized = money(realized_override if realized_override is not None else account.realized_pnl, name="realized_pnl")
        pos_rows = conn.execute(
            "SELECT * FROM positions WHERE account_id=? AND status=?",
            (account_id, PositionStatus.OPEN.value),
        ).fetchall()
        unrealized = Decimal("0.00000000")
        long_value = Decimal("0.00000000")
        short_value = Decimal("0.00000000")
        for r in pos_rows:
            p = self.store._position_from_row(r)
            unrealized += p.unrealized_pnl
            # Cash already holds the proceeds of an open short, so the short's
            # current mark is a liability: subtract it to keep equity honest.
            value = money(p.current_mark_price * p.quantity, name="position_value")
            if p.side == OrderSide.BUY:
                long_value += value
            else:
                short_value += value
        unrealized = money(unrealized, name="unrealized_pnl")
        equity = money(cash + long_value - short_value, name="total_equity")
        # Short exposure is fully margined: the proceeds in cash cannot be reused.
        available = money(cash - short_value, name="available_balance")
        return AccountState(
            **{**account.__dict__,
               "cash_balance": cash,
               "available_balance": available,
               "reserved_margin": Decimal("0.00000000"),
               "realized_pnl": realized,
               "unrealized_pnl": unrealized,
               "total_equity": equity,
               "updated_at": utc_now_iso(),
            }
        )

    @staticmethod
    def _unrealized(side: OrderSide, avg_entry: Decimal, mark: Decimal, qty: Decimal) -> Decimal:
        if side == OrderSide.BUY:
            pnl = (mark - avg_entry) * qty
        else:
            pnl = (avg_entry - mark) * qty
        return money(pnl, name="unrealized_pnl")

    @staticmethod
    def _realized_pnl(side: OrderSide, avg_entry: Decimal, exit_price: Decimal, qty: Decimal) -> Decimal:
        if side == OrderSide.BUY:
            pnl = (exit_price - avg_entry) * qty
        else:
            pnl = (avg_entry - exit_price) * qty
        return money(pnl, name="realized_pnl")

    # ------------------------------------------------------------------
    # Marking / stop-loss / take-profit
    # ------------------------------------------------------------------
    def mark_position(self, account_id: str, symbol: str, mark_price: Decimal | float | str) -> PositionRecord | None:
        mark = money(mark_price, name="mark_price")
        if mark <= 0:
            raise ValueError("mark_price must be positive")
        now = utc_now_iso()
        with self.store.transaction() as conn:
            row = conn.execute(
                """SELECT * FROM positions WHERE account_id=? AND symbol=? AND status=?
                   ORDER BY opened_at DESC LIMIT 1""",
                (account_id, symbol, PositionStatus.OPEN.value),
            ).fetchone()
            if row is None:
                return None
            pos = self.store._position_from_row(row)
            pos = PositionRecord(
                **{**pos.__dict__,
                   "current_mark_price": mark,
                   "unrealized_pnl": self._unrealized(pos.side, pos.average_entry_price, mark, pos.quantity),
                   "updated_at": now}
            )
            self.store.update_position(pos, conn=conn)
            account = self._refresh_account_snapshot(account_id, conn)
            self.store.save_account(account, conn=conn)
            return pos

    def refresh_account(self, account_id: str) -> AccountState:
        """Recompute and persist equity/available balance from the stored marks."""
        with self.store.transaction() as conn:
            return self._refresh_account_snapshot(account_id, conn)

    def evaluate_stops(
        self,
        *,
        account_id: str,
        symbol: str,
        candle_high: Decimal | float | str,
        candle_low: Decimal | float | str,
        candle_open: Decimal | float | str | None = None,
        candle_close: Decimal | float | str | None = None,
        bar_timestamp: str | None = None,
    ) -> list[OrderRecord]:
        """Evaluate stop-loss/take-profit for an open position.

        Fill rules (explicit, conservative):
        - Long: stop triggers when low <= stop; take-profit triggers when high >= tp.
        - Short: stop triggers when high >= stop; take-profit triggers when low <= tp.
        - If both trigger on same bar, STOP triggers first (conservative).
        - Gap-through: if open is already beyond stop/tp, fill at adverse(open) (not stop/tp).
        - Otherwise fill at adverse(trigger level).
        - Duplicate exits prevented by deterministic idempotency key:
          exit:{position_id}:{reason}:{bar_timestamp}.
        """
        high = money(candle_high, name="candle_high")
        low = money(candle_low, name="candle_low")
        opn = money(candle_open, name="candle_open") if candle_open is not None else None
        close = money(candle_close, name="candle_close") if candle_close is not None else None
        if high < low:
            raise ValueError("candle_high must be >= candle_low")
        ts = bar_timestamp or utc_now_iso()
        results: list[OrderRecord] = []
        with self.store.transaction() as conn:
            row = conn.execute(
                """SELECT * FROM positions WHERE account_id=? AND symbol=? AND status=?
                   ORDER BY opened_at DESC LIMIT 1""",
                (account_id, symbol, PositionStatus.OPEN.value),
            ).fetchone()
            if row is None:
                return []
            pos = self.store._position_from_row(row)
            if close is not None:
                pos = PositionRecord(
                    **{**pos.__dict__,
                       "current_mark_price": close,
                       "unrealized_pnl": self._unrealized(pos.side, pos.average_entry_price, close, pos.quantity),
                       "updated_at": utc_now_iso()}
                )
                self.store.update_position(pos, conn=conn)

            triggers: list[tuple[str, Decimal]] = []
            if pos.side == OrderSide.BUY:
                stop_hit = pos.stop_loss_price is not None and low <= pos.stop_loss_price
                tp_hit = pos.take_profit_price is not None and high >= pos.take_profit_price
                if stop_hit and tp_hit or stop_hit:
                    triggers = [("stop_loss", pos.stop_loss_price)]  # type: ignore[list-item]
                elif tp_hit:
                    triggers = [("take_profit", pos.take_profit_price)]  # type: ignore[list-item]
            else:
                stop_hit = pos.stop_loss_price is not None and high >= pos.stop_loss_price
                tp_hit = pos.take_profit_price is not None and low <= pos.take_profit_price
                if stop_hit and tp_hit or stop_hit:
                    triggers = [("stop_loss", pos.stop_loss_price)]  # type: ignore[list-item]
                elif tp_hit:
                    triggers = [("take_profit", pos.take_profit_price)]  # type: ignore[list-item]

            for reason, trigger_price in triggers:
                ref = trigger_price
                if opn is not None:
                    gap_through = (
                        (pos.side == OrderSide.BUY and reason == "stop_loss" and opn <= trigger_price)
                        or (pos.side == OrderSide.BUY and reason == "take_profit" and opn >= trigger_price)
                        or (pos.side == OrderSide.SELL and reason == "stop_loss" and opn >= trigger_price)
                        or (pos.side == OrderSide.SELL and reason == "take_profit" and opn <= trigger_price)
                    )
                    if gap_through:
                        ref = opn
                exit_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
                idem = f"exit:{pos.position_id}:{reason}:{ts}"
                existing = conn.execute(
                    "SELECT * FROM orders WHERE account_id=? AND idempotency_key=?",
                    (account_id, idem),
                ).fetchone()
                if existing is not None:
                    existing_row = conn.execute("SELECT * FROM orders WHERE order_id=?", (existing["order_id"],)).fetchone()
                    results.append(self.store._order_from_row(existing_row))
                    continue

                now = utc_now_iso()
                order = OrderRecord(
                    order_id=_id("ord"),
                    account_id=account_id,
                    symbol=symbol,
                    side=exit_side,
                    order_type=OrderType.MARKET,
                    quantity=pos.quantity,
                    filled_quantity=Decimal("0.00000000"),
                    remaining_quantity=pos.quantity,
                    requested_price=ref,
                    limit_price=None,
                    average_fill_price=None,
                    stop_loss_price=None,
                    take_profit_price=None,
                    fee_total=Decimal("0.00000000"),
                    status=OrderStatus.ACCEPTED,
                    idempotency_key=idem,
                    reject_reason=None,
                    created_at=now,
                    updated_at=now,
                    submitted_at=now,
                    note=f"auto exit: {reason}",
                    metadata={"trigger": reason, "trigger_price": str(trigger_price), "position_id": pos.position_id},
                )
                self.store.insert_order(order, conn=conn)
                account_row = conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
                account = self.store._account_from_row(account_row)
                order, account = self._attempt_fill(order, account, ref, pos.quantity, now, conn)
                self.store.save_account(account, conn=conn)
                results.append(order)

                pos_row2 = conn.execute("SELECT * FROM positions WHERE position_id=?", (pos.position_id,)).fetchone()
                if pos_row2 is not None:
                    pos = self.store._position_from_row(pos_row2)
                    if pos.status == PositionStatus.CLOSED:
                        break

            account_row = conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
            if account_row is not None:
                account = self._refresh_account_snapshot(account_id, conn)
                self.store.save_account(account, conn=conn)
        return results

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------
    def reconcile(self, account_id: str) -> ReconciliationReport:
        issues: list[str] = []
        details: dict[str, Any] = {}
        checked_at = utc_now_iso()
        with self.store.transaction() as conn:
            acct_row = conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
            if acct_row is None:
                return ReconciliationReport(False, account_id, checked_at, ("account not found",), {})
            account = self.store._account_from_row(acct_row)

            # Integrity checks
            integrity = conn.execute("PRAGMA integrity_check").fetchall()
            integrity_results = [str(r[0]) for r in integrity]
            if integrity_results != ["ok"]:
                issues.append(f"sqlite integrity_check failed: {integrity_results}")
            fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_rows:
                issues.append(f"foreign_key_check failed: {len(fk_rows)} row(s)")

            orders = [self.store._order_from_row(r) for r in conn.execute(
                "SELECT * FROM orders WHERE account_id=? ORDER BY created_at ASC", (account_id,)
            ).fetchall()]
            fills = [self.store._fill_from_row(r) for r in conn.execute(
                "SELECT * FROM fills WHERE account_id=? ORDER BY timestamp ASC", (account_id,)
            ).fetchall()]
            positions = [self.store._position_from_row(r) for r in conn.execute(
                "SELECT * FROM positions WHERE account_id=? ORDER BY opened_at ASC", (account_id,)
            ).fetchall()]
            trades = [self.store._trade_from_row(r) for r in conn.execute(
                "SELECT * FROM trades WHERE account_id=? ORDER BY closed_at ASC", (account_id,)
            ).fetchall()]

            # Order/fill consistency
            fills_by_order: dict[str, list[FillRecord]] = {}
            for f in fills:
                fills_by_order.setdefault(f.order_id, []).append(f)
            for o in orders:
                ofs = fills_by_order.get(o.order_id, [])
                filled_qty = sum((f.quantity for f in ofs), Decimal(0))
                fee_sum = sum((f.fee for f in ofs), Decimal(0))
                if money(filled_qty) != money(o.filled_quantity):
                    issues.append(f"order {o.order_id} filled_quantity mismatch: order={o.filled_quantity} fills={filled_qty}")
                if money(fee_sum) != money(o.fee_total):
                    issues.append(f"order {o.order_id} fee_total mismatch: order={o.fee_total} fills={fee_sum}")
                if o.status == OrderStatus.FILLED and money(o.remaining_quantity) != Decimal("0.00000000"):
                    issues.append(f"order {o.order_id} FILLED but remaining_quantity={o.remaining_quantity}")
                if o.status == OrderStatus.NEW and ofs:
                    issues.append(f"order {o.order_id} has fills but status NEW")

            # Position sanity
            open_symbols: dict[str, int] = {}
            for p in positions:
                if p.status == PositionStatus.OPEN:
                    open_symbols[p.symbol] = open_symbols.get(p.symbol, 0) + 1
                    if p.quantity <= 0:
                        issues.append(f"open position {p.position_id} has non-positive quantity")
                if p.status == PositionStatus.CLOSED and p.quantity != Decimal("0.00000000"):
                    issues.append(f"closed position {p.position_id} has non-zero quantity")
                expected_unreal = self._unrealized(p.side, p.average_entry_price, p.current_mark_price, p.quantity) if p.status == PositionStatus.OPEN else Decimal("0.00000000")
                if money(expected_unreal) != money(p.unrealized_pnl):
                    issues.append(f"position {p.position_id} unrealized_pnl mismatch")
            for sym, count in open_symbols.items():
                if count > 1:
                    issues.append(f"multiple open positions for symbol {sym} ({count})")

            # Trade sanity
            for t in trades:
                if money(t.gross_pnl - t.fees) != money(t.net_pnl):
                    issues.append(f"trade {t.trade_id} net_pnl mismatch")
                if money(t.entry_fee_allocated + t.exit_fee) != money(t.fees):
                    issues.append(
                        f"trade {t.trade_id} fee breakdown mismatch: entry_alloc={t.entry_fee_allocated} exit={t.exit_fee} total={t.fees}"
                    )
                if t.entry_fee_allocated < 0 or t.exit_fee < 0:
                    issues.append(f"trade {t.trade_id} has negative fee component")

            # Position fee attribution sanity
            trades_by_position: dict[str, list[TradeRecord]] = {}
            for t in trades:
                if t.position_id:
                    trades_by_position.setdefault(t.position_id, []).append(t)
            for p in positions:
                if p.entry_fee_remaining < 0:
                    issues.append(f"position {p.position_id} has negative entry_fee_remaining")
                if p.entry_fee_total < 0:
                    issues.append(f"position {p.position_id} has negative entry_fee_total")
                if p.entry_fee_remaining > p.entry_fee_total:
                    issues.append(f"position {p.position_id} entry_fee_remaining exceeds total")
                pos_trades = trades_by_position.get(p.position_id, [])
                allocated = sum((t.entry_fee_allocated for t in pos_trades), Decimal("0.00000000"))
                expected_remaining = money(p.entry_fee_total - allocated)
                if money(p.entry_fee_remaining) != expected_remaining:
                    issues.append(
                        f"position {p.position_id} entry-fee attribution mismatch: total={p.entry_fee_total} allocated={allocated} remaining={p.entry_fee_remaining}"
                    )
                if p.status == PositionStatus.CLOSED and money(p.entry_fee_remaining) != Decimal("0.00000000"):
                    issues.append(f"closed position {p.position_id} has non-zero entry_fee_remaining={p.entry_fee_remaining}")
                # Detect legacy pre-v2 positions/fills where entry fees were charged to cash but not attributed.
                if p.entry_fee_total == Decimal("0.00000000"):
                    open_fills = [f for f in fills if f.order_id == p.opening_order_id]
                    open_fee_sum = sum((f.fee for f in open_fills), Decimal("0.00000000"))
                    if open_fee_sum > 0:
                        issues.append(
                            f"position {p.position_id} missing entry-fee attribution (legacy/pre-v2 or corrupted): opening_fee={open_fee_sum}"
                        )

            # Account recomputation
            recomputed_realized = sum((t.net_pnl for t in trades), Decimal("0.00000000"))
            # Also include realized from positions? trades already capture closes; open position realized_pnl is partial closes.
            open_positions = [p for p in positions if p.status == PositionStatus.OPEN]
            partial_realized = sum((p.realized_pnl for p in open_positions), Decimal("0.00000000"))
            closed_realized = sum((p.realized_pnl for p in positions if p.status == PositionStatus.CLOSED), Decimal("0.00000000"))
            # Use position realized_pnl as source of truth (includes partial closes); trades should sum to same.
            position_realized = money(partial_realized + closed_realized)
            trade_realized = money(recomputed_realized)
            if position_realized != trade_realized:
                issues.append(
                    f"realized pnl mismatch positions={position_realized} trades={trade_realized}"
                )

            unrealized = sum((p.unrealized_pnl for p in open_positions), Decimal("0.00000000"))
            # Recompute cash from initial + trade/fill effects is complex; instead verify equity identity:
            # equity = cash + long market value - short market value (short proceeds sit in cash).
            long_value = sum((p.current_mark_price * p.quantity for p in open_positions if p.side == OrderSide.BUY), Decimal("0.00000000"))
            short_value = sum((p.current_mark_price * p.quantity for p in open_positions if p.side == OrderSide.SELL), Decimal("0.00000000"))
            expected_equity = money(account.cash_balance + long_value - short_value)
            if money(account.total_equity) != expected_equity:
                issues.append(
                    f"equity mismatch stored={account.total_equity} expected={expected_equity}"
                )
            if money(account.unrealized_pnl) != money(unrealized):
                issues.append("account unrealized_pnl mismatch")
            if money(account.realized_pnl) != position_realized:
                issues.append("account realized_pnl mismatch vs positions")

            details = {
                "orders": len(orders),
                "fills": len(fills),
                "positions": len(positions),
                "open_positions": len(open_positions),
                "trades": len(trades),
                "stored_equity": str(account.total_equity),
                "expected_equity": str(expected_equity),
            }

            # Fail safe: mark account as reconcile required.
            if issues:
                updated = AccountState(
                    **{**account.__dict__,
                       "status": AccountStatus.RECONCILE_REQUIRED.value,
                       "updated_at": checked_at}
                )
                self.store.save_account(updated, conn=conn)
            else:
                # Refresh snapshot to keep consistent.
                refreshed = self._refresh_account_snapshot(account_id, conn)
                if account.status == AccountStatus.RECONCILE_REQUIRED.value:
                    refreshed = AccountState(**{**refreshed.__dict__, "status": AccountStatus.ACTIVE.value})
                self.store.save_account(refreshed, conn=conn)

        return ReconciliationReport(ok=len(issues) == 0, account_id=account_id, checked_at=checked_at, issues=tuple(issues), details=details)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _reject_new(self, **kwargs: Any) -> OrderRecord:
        now = utc_now_iso()
        # If account doesn't exist, raise (can't persist order without FK). Otherwise persist rejection.
        account_id = kwargs["account_id"]
        account = self.store.get_account(account_id)
        if account is None:
            raise PaperStoreError(f"account not found: {account_id}")
        existing = self.store.get_order_by_idempotency(account_id, kwargs["idempotency_key"])
        if existing is not None:
            return existing
        order = OrderRecord(
            order_id=_id("ord"),
            account_id=account_id,
            symbol=kwargs["symbol"],
            side=kwargs["side"],
            order_type=kwargs["order_type"],
            quantity=kwargs["quantity"],
            filled_quantity=Decimal("0.00000000"),
            remaining_quantity=kwargs["quantity"],
            requested_price=money(kwargs["requested_price"], name="requested_price") if kwargs.get("requested_price") is not None else None,
            limit_price=money(kwargs["limit_price"], name="limit_price") if kwargs.get("limit_price") is not None else None,
            average_fill_price=None,
            stop_loss_price=money(kwargs["stop_loss_price"], name="stop_loss_price") if kwargs.get("stop_loss_price") is not None else None,
            take_profit_price=money(kwargs["take_profit_price"], name="take_profit_price") if kwargs.get("take_profit_price") is not None else None,
            fee_total=Decimal("0.00000000"),
            status=OrderStatus.REJECTED,
            idempotency_key=kwargs["idempotency_key"],
            reject_reason=kwargs["reason"],
            created_at=now,
            updated_at=now,
            submitted_at=now,
            note=kwargs.get("note"),
            metadata=kwargs.get("metadata") or {},
        )
        with self.store.transaction() as conn:
            # idempotency race check
            row = conn.execute(
                "SELECT order_id FROM orders WHERE account_id=? AND idempotency_key=?",
                (account_id, order.idempotency_key),
            ).fetchone()
            if row is not None:
                existing = self.store.get_order(str(row["order_id"]))
                assert existing is not None
                return existing
            self.store.insert_order(order, conn=conn)
        return order

    @staticmethod
    def _reject_record(order: OrderRecord, reason: str, now: str) -> OrderRecord:
        return OrderRecord(
            **{**order.__dict__, "status": OrderStatus.REJECTED, "reject_reason": reason, "updated_at": now}
        )

    @staticmethod
    def _with_status(order: OrderRecord, status: OrderStatus, now: str) -> OrderRecord:
        return OrderRecord(**{**order.__dict__, "status": status, "updated_at": now})

