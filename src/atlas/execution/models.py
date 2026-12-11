from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ExecutionStatus(str, Enum):
    RECEIVED = "RECEIVED"
    VALIDATING = "VALIDATING"
    DATA_REJECTED = "DATA_REJECTED"
    PREDICTION_REJECTED = "PREDICTION_REJECTED"
    RISK_REJECTED = "RISK_REJECTED"
    ACCOUNT_REJECTED = "ACCOUNT_REJECTED"
    APPROVED = "APPROVED"
    SUBMISSION_FAILED = "SUBMISSION_FAILED"
    ORDER_ACCEPTED = "ORDER_ACCEPTED"
    ORDER_PARTIALLY_FILLED = "ORDER_PARTIALLY_FILLED"
    ORDER_FILLED = "ORDER_FILLED"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"


TERMINAL_STATUSES = {
    ExecutionStatus.DATA_REJECTED,
    ExecutionStatus.PREDICTION_REJECTED,
    ExecutionStatus.RISK_REJECTED,
    ExecutionStatus.ACCOUNT_REJECTED,
    ExecutionStatus.SUBMISSION_FAILED,
    ExecutionStatus.ORDER_ACCEPTED,
    ExecutionStatus.ORDER_PARTIALLY_FILLED,
    ExecutionStatus.ORDER_FILLED,
    ExecutionStatus.ORDER_CANCELLED,
    ExecutionStatus.RECONCILIATION_REQUIRED,
}


@dataclass(frozen=True)
class ExecutionProposal:
    """Controlled proposal for paper execution. Not a model order."""

    proposal_id: str
    prediction_id: str
    account_id: str
    symbol: str
    side: str  # buy/sell
    quantity: float
    order_type: str = "market"  # market|limit
    limit_price: float | None = None
    reference_price: float | None = None
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    rationale: str = ""
    requested_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionRecord:
    execution_id: str
    proposal_id: str
    prediction_id: str
    account_id: str
    symbol: str
    side: str
    quantity: float
    order_type: str
    status: ExecutionStatus
    idempotency_key: str
    risk_decision_id: str | None = None
    risk_approved: bool | None = None
    risk_reason: str | None = None
    order_id: str | None = None
    fill_ids: tuple[str, ...] = ()
    position_id: str | None = None
    closed_trade_ids: tuple[str, ...] = ()
    rejection_reason: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionEvent:
    event_id: str
    execution_id: str
    event_type: str
    timestamp: str
    payload: dict[str, Any] = field(default_factory=dict)
