"""Normalized, provider-agnostic broker data models.

Every concrete broker adapter maps its provider-specific REST payloads into
these frozen dataclasses so the rest of ATLAS (RiskGate, reconciliation, the
Trade Desk UI) can treat every broker identically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BrokerSide:
    BUY = "buy"
    SELL = "sell"
    ALL = (BUY, SELL)


class BrokerOrderType:
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    ALL = (MARKET, LIMIT, STOP)


class BrokerOrderStatus:
    NEW = "new"
    OPEN = "open"
    PENDING = "pending"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CLOSED = "closed"


@dataclass(frozen=True)
class BrokerBalance:
    currency: str
    available: float
    reserved: float = 0.0
    total: float | None = None
    usd_value: float | None = None
    raw: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.total is None:
            object.__setattr__(self, "total", self.available + self.reserved)


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    quantity: float
    side: str = BrokerSide.BUY
    entry_price: float | None = None
    mark_price: float | None = None
    unrealized_pnl: float | None = None
    raw: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BrokerOrder:
    id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    filled_quantity: float = 0.0
    status: str = BrokerOrderStatus.NEW
    limit_price: float | None = None
    stop_price: float | None = None
    created_at: str | None = None
    raw: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BrokerFill:
    id: str
    order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    fee: float | None = None
    fee_currency: str | None = None
    timestamp: str | None = None
    raw: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BrokerOrderRequest:
    """Input passed to :meth:`BrokerAdapter.place_order`."""

    symbol: str
    side: str
    order_type: str
    quantity: float
    limit_price: float | None = None
    stop_price: float | None = None
    client_order_id: str | None = None
    # Venue-specific fields used by the Whop adapter without affecting other brokers.
    account_id: str | None = None
    instrument_type: str | None = None
    market: str | None = None
    notional: float | str | None = None
    size: float | str | None = None
    leverage: int | None = None
    reduce_only: bool | None = None
    idempotency_key: str | None = None
