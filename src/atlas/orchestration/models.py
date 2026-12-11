from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class SessionStatus(str, Enum):
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class CycleStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class SessionConfig:
    account_id: str
    symbols: tuple[str, ...]
    timeframe: str = "1d"
    bars: int = 200
    interval_seconds: int = 300
    max_cycles: int | None = None
    max_staleness_seconds: int | None = 86400
    min_confidence: float = 0.15
    min_probability_edge: float = 0.03
    risk_per_trade_pct: float = 0.005
    max_daily_loss_pct: float = 0.02
    take_profit_r_multiple: float = 2.0
    stop_atr_lookback: int = 14
    stop_atr_mult: float = 1.5
    horizon_bars: int = 1
    data_source: str = "market_data_service"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    account_id: str
    status: SessionStatus
    config: dict[str, Any]
    created_at: str
    updated_at: str
    started_at: str | None = None
    stopped_at: str | None = None
    last_cycle_id: str | None = None
    cycle_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CycleRecord:
    cycle_id: str
    session_id: str
    account_id: str
    symbol: str
    timeframe: str
    status: CycleStatus
    started_at: str
    completed_at: str | None = None
    duration_ms: int | None = None
    prediction_id: str | None = None
    proposal_id: str | None = None
    execution_id: str | None = None
    order_id: str | None = None
    risk_decision_id: str | None = None
    reason: str | None = None
    data_source: str | None = None
    decision_timestamp: str | None = None
    decision_candle_timestamp: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CycleEvent:
    event_id: str
    cycle_id: str
    event_type: str
    timestamp: str
    payload: dict[str, Any] = field(default_factory=dict)
