from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def to_decimal(value: Decimal | float | str, *, name: str = "value") -> Decimal:
    """Convert to Decimal using string form for floats to avoid binary drift."""
    try:
        if isinstance(value, Decimal):
            dec = value
        elif isinstance(value, int):
            dec = Decimal(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            dec = Decimal(str(value))
        elif isinstance(value, str):
            dec = Decimal(value)
        else:
            raise TypeError(f"{name} must be Decimal/int/float/str")
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from exc
    return dec


def money(value: Decimal | float | str, *, name: str = "value") -> Decimal:
    dec = to_decimal(value, name=name)
    # Quantize to 8 decimal places for crypto-friendly precision while keeping exact decimal math.
    return dec.quantize(Decimal("0.00000001"))


def qty_decimal(value: Decimal | float | str, *, name: str = "quantity") -> Decimal:
    dec = to_decimal(value, name=name)
    return dec.quantize(Decimal("0.00000001"))


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(str, Enum):
    NEW = "NEW"
    ACCEPTED = "ACCEPTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


TERMINAL_ORDER_STATUSES = {
    OrderStatus.FILLED,
    OrderStatus.REJECTED,
    OrderStatus.CANCELLED,
    OrderStatus.EXPIRED,
}


class PositionStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class AccountStatus(str, Enum):
    ACTIVE = "ACTIVE"
    HALTED = "HALTED"
    RECONCILE_REQUIRED = "RECONCILE_REQUIRED"


@dataclass(frozen=True)
class AccountState:
    account_id: str
    name: str
    base_currency: str
    initial_capital: Decimal
    cash_balance: Decimal
    available_balance: Decimal
    reserved_margin: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    total_equity: Decimal
    status: str
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OrderRecord:
    order_id: str
    account_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    filled_quantity: Decimal
    remaining_quantity: Decimal
    requested_price: Decimal | None
    limit_price: Decimal | None
    average_fill_price: Decimal | None
    stop_loss_price: Decimal | None
    take_profit_price: Decimal | None
    fee_total: Decimal
    status: OrderStatus
    idempotency_key: str
    reject_reason: str | None
    created_at: str
    updated_at: str
    submitted_at: str | None = None
    filled_at: str | None = None
    cancelled_at: str | None = None
    expires_at: str | None = None
    note: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FillRecord:
    fill_id: str
    order_id: str
    account_id: str
    symbol: str
    side: OrderSide
    quantity: Decimal
    price: Decimal
    fee: Decimal
    slippage_bps: Decimal
    spread_bps: Decimal
    notional: Decimal
    realized_pnl: Decimal
    timestamp: str
    liquidity: str = "simulated"
    note: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PositionRecord:
    position_id: str
    account_id: str
    symbol: str
    side: OrderSide
    quantity: Decimal
    average_entry_price: Decimal
    current_mark_price: Decimal
    stop_loss_price: Decimal | None
    take_profit_price: Decimal | None
    unrealized_pnl: Decimal
    realized_pnl: Decimal
    status: PositionStatus
    opened_at: str
    updated_at: str
    closed_at: str | None = None
    opening_order_id: str | None = None
    last_order_id: str | None = None
    entry_fee_total: Decimal = Decimal("0.00000000")
    entry_fee_remaining: Decimal = Decimal("0.00000000")
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TradeRecord:
    trade_id: str
    account_id: str
    symbol: str
    side: OrderSide
    quantity: Decimal
    entry_price: Decimal
    exit_price: Decimal
    gross_pnl: Decimal
    fees: Decimal
    net_pnl: Decimal
    opened_at: str
    closed_at: str
    entry_order_id: str | None
    exit_order_id: str | None
    position_id: str | None
    note: str | None = None
    entry_fee_allocated: Decimal = Decimal("0.00000000")
    exit_fee: Decimal = Decimal("0.00000000")
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReconciliationReport:
    ok: bool
    account_id: str
    checked_at: str
    issues: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)
