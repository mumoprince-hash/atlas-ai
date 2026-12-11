"""Persistent paper-trading account and order-management engine (M6.9).

This package provides paper-only infrastructure:
- SQLite-backed persistent account state
- order lifecycle with idempotency
- deterministic fill simulation
- position tracking and P&L
- reconciliation and recovery

No live broker integrations. No real-money execution.
"""

from .engine import PaperExecutionEngine
from .models import (
    AccountState,
    FillRecord,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionRecord,
    PositionStatus,
    ReconciliationReport,
    TradeRecord,
)
from .store import PaperStore, PaperStoreError

__all__ = [
    "AccountState",
    "FillRecord",
    "OrderRecord",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "PaperExecutionEngine",
    "PaperStore",
    "PaperStoreError",
    "PositionRecord",
    "PositionStatus",
    "ReconciliationReport",
    "TradeRecord",
]
