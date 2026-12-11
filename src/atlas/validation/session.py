"""M6.14 Validation Session Management.

Manages orchestration cycles, prediction tracking, and persistent records
for a single validation session across multiple instruments.

All cycle execution routes through the real ATLAS OrchestratorService (see
ValidationRunner). This module provides lightweight result-tracking wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from atlas.validation.models import InstrumentResult, ValidationResult


@dataclass
class InstrumentSession:
    """Tracks state and results for a single instrument within a validation session."""

    symbol: str
    cycles_completed: int = 0
    predictions_generated: int = 0
    outcomes_matured: int = 0
    orders_submitted: int = 0
    orders_filled: int = 0
    orders_rejected: int = 0
    failure_events: list[str] = field(default_factory=list)

    def record_cycle(
        self,
        cycle_completed: bool,
        prediction_generated: bool,
        outcome_matured: bool,
        order_submitted: bool,
        order_filled: bool,
        order_rejected: bool,
        failure_event: str | None = None,
    ) -> None:
        """Record the result of a single cycle."""
        self.cycles_completed += 1
        if prediction_generated:
            self.predictions_generated += 1
        if outcome_matured:
            self.outcomes_matured += 1
        if order_submitted:
            self.orders_submitted += 1
        if order_filled:
            self.orders_filled += 1
        if order_rejected:
            self.orders_rejected += 1
        if failure_event:
            self.failure_events.append(failure_event)

    @property
    def result(self) -> InstrumentResult:
        """Return the instrument result snapshot."""
        return InstrumentResult(
            instrument=self.symbol,
            cycles_completed=self.cycles_completed,
            predictions_generated=self.predictions_generated,
            outcomes_matured=self.outcomes_matured,
            orders_submitted=self.orders_submitted,
            orders_filled=self.orders_filled,
            orders_rejected=self.orders_rejected,
            failure_events=self.failure_events.copy(),
        )


@dataclass
class ValidationSession:
    """Tracks the state and results of a validation session.

    This is a lightweight result-tracking wrapper. Actual cycle execution
    is performed by the real OrchestratorService (see ValidationRunner).
    """

    session_id: str
    name: str
    config: Any
    start_time: datetime | None = None
    end_time: datetime | None = None
    cycles_completed: int = 0
    predictions_generated: int = 0
    outcomes_matured: int = 0
    orders_submitted: int = 0
    orders_filled: int = 0
    orders_rejected: int = 0
    failure_events: list[str] = field(default_factory=list)
    instrument_sessions: dict[str, InstrumentSession] = field(default_factory=dict)

    def start(self) -> None:
        """Mark the session as started."""
        self.start_time = datetime.now(UTC)

    def stop(self) -> ValidationResult:
        """Mark the session as stopped and produce results."""
        self.end_time = datetime.now(UTC)

        result = ValidationResult(
            session_id=self.session_id,
            name=self.name,
            start_time=self.start_time,
            end_time=self.end_time,
            cycles_completed=self.cycles_completed,
            predictions_generated=self.predictions_generated,
            outcomes_matured=self.outcomes_matured,
            orders_submitted=self.orders_submitted,
            orders_filled=self.orders_filled,
            orders_rejected=self.orders_rejected,
            instrument_results={
                symbol: inst.result
                for symbol, inst in self.instrument_sessions.items()
            },
        )
        return result

    def record_cycle_result(
        self,
        symbol: str,
        cycle_completed: bool,
        prediction_generated: bool,
        outcome_matured: bool,
        order_submitted: bool,
        order_filled: bool,
        order_rejected: bool,
        failure_event: str | None = None,
    ) -> None:
        """Record the result of a single cycle for an instrument."""
        self.cycles_completed += 1
        if prediction_generated:
            self.predictions_generated += 1
        if outcome_matured:
            self.outcomes_matured += 1
        if order_submitted:
            self.orders_submitted += 1
        if order_filled:
            self.orders_filled += 1
        if order_rejected:
            self.orders_rejected += 1
        if failure_event:
            self.failure_events.append(failure_event)

        inst = self.instrument_sessions.get(symbol)
        if inst is None:
            inst = InstrumentSession(symbol=symbol)
            self.instrument_sessions[symbol] = inst
        inst.record_cycle(
            cycle_completed=cycle_completed,
            prediction_generated=prediction_generated,
            outcome_matured=outcome_matured,
            order_submitted=order_submitted,
            order_filled=order_filled,
            order_rejected=order_rejected,
            failure_event=failure_event,
        )
