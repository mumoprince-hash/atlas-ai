"""M6.14 Validation Models.

Data classes for validation results, cycles, and instrumentation.
All results are derived from actual persisted ATLAS service records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass
class CycleResult:
    """Result of a single validation cycle for one instrument."""

    cycle_num: int
    symbol: str
    completed: bool
    prediction_generated: bool
    outcome_matured: bool
    order_submitted: bool
    order_filled: bool
    order_rejected: bool
    failure_event: str | None = None
    prediction_id: str | None = None
    execution_id: str | None = None
    order_id: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


@dataclass
class InstrumentResult:
    """Result of a validation instrument session."""

    instrument: str
    cycles_completed: int = 0
    predictions_generated: int = 0
    outcomes_matured: int = 0
    orders_submitted: int = 0
    orders_filled: int = 0
    orders_rejected: int = 0
    failure_events: list[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Result of a full validation session."""

    session_id: str
    name: str
    start_time: datetime | None
    end_time: datetime | None
    cycles_completed: int
    predictions_generated: int
    outcomes_matured: int
    orders_submitted: int
    orders_filled: int
    orders_rejected: int
    instrument_results: dict[str, InstrumentResult] = field(default_factory=dict)

    @property
    def total_instruments(self) -> int:
        return len(self.instrument_results)
