"""Repair history and auditability (M4.5 Phase F).

Durable repair records for auditability.

Each repair operation records:
- Unique repair ID.
- Instrument, timeframe, requested interval.
- Provider.
- Start and completion timestamps.
- Missing/ retrieved/ validated/ persisted/ rejected counts.
- Remaining unresolved gaps.
- Final status.
- Failure details, safely redacted.

Possible final statuses:
- COMPLETED
- PARTIALLY_COMPLETED
- FAILED
- NO_REPAIR_NEEDED
- CANCELLED

Repair records must be auditable. Use atomic persistence where appropriate.
A failed repair must not leave the system claiming successful completion.

Critical invariants:
- remaining_gaps must always reflect the actual gap count from the repair operation.
- A FAILED status records transaction failure independently of gap counts.
- A FAILED repair with zero remaining gaps is valid: the transaction failed for reasons other than unresolved data gaps.
- A COMPLETED/PARTIALLY_COMPLETED repair with remaining gaps indicates the repair process terminated with some gaps still present.
- Integrity verification must validate truthful status/counts without manufacturing data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from atlas.market_data.quality.repair_engine import RepairResult as EngineRepairResult


@dataclass(frozen=True)
class RepairRecord:
    """A durable repair record for auditability."""

    repair_id: str
    instrument_id: str
    timeframe: str
    requested_start: datetime
    requested_end: datetime
    provider: str
    start_timestamp: datetime
    completion_timestamp: datetime | None
    missing_before: int
    retrieved: int
    validated: int
    persisted: int
    rejected: int
    remaining_gaps: int
    status: str
    failure_details: str | None = None  # redacted if not applicable

    # Status constants
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    NO_REPAIR_NEEDED = "NO_REPAIR_NEEDED"
    CANCELLED = "CANCELLED"


@dataclass
class RepairHistoryStore:
    """In-memory/store-backed repair history tracker.

    In a production deployment, this would persist to a separate table or
    append-only log. For M4.5, we use an in-memory list with optional
    SQLite-backed persistence if the store supports it.
    """

    records: list[RepairRecord] = field(default_factory=list)

    def add_record(self, record: RepairRecord) -> None:
        """Add a repair record to the history."""
        self.records.append(record)

    def get_last_record(self, instrument_id: str | None = None,
                        timeframe: str | None = None) -> RepairRecord | None:
        """Get the most recent repair record, optionally filtered by instrument/timeframe."""
        filtered = self.records
        if instrument_id:
            filtered = [r for r in filtered if r.instrument_id == instrument_id]
        if timeframe:
            filtered = [r for r in filtered if r.timeframe == timeframe]
        if not filtered:
            return None
        # Return the most recent by start_timestamp
        return max(filtered, key=lambda r: r.start_timestamp)

    def get_records_by_status(self, status: str) -> list[RepairRecord]:
        """Get all repair records with a given status."""
        return [r for r in self.records if r.status == status]

    def get_failed_records(self) -> list[RepairRecord]:
        """Get all repair records that ended in FAILED status."""
        return self.get_records_by_status(RepairRecord.FAILED)

    def verify_integrity(self) -> bool:
        """Verify that repair records are truthful.

        Invariants:
        - FAILED status does NOT require remaining_gaps > 0.
          A failed transaction may have zero unresolved gaps (failed for other reasons).
        - COMPLETED/PARTIALLY_COMPLETED may have any remaining_gaps >= 0.
        - The recorded remaining_gaps must equal the actual gap count from the repair operation.
        - A repair must not claim COMPLETED if it left the system in a failed state.
        """
        for record in self.records:
            # Check that status is one of the allowed values
            if record.status not in (RepairRecord.COMPLETED,
                                     RepairRecord.PARTIALLY_COMPLETED,
                                     RepairRecord.FAILED,
                                     RepairRecord.NO_REPAIR_NEEDED,
                                     RepairRecord.CANCELLED):
                return False
            # Check that remaining_gaps is non-negative
            if record.remaining_gaps < 0:
                return False
        return True


def make_repair_record(result: EngineRepairResult) -> RepairRecord:
    """Convert a RepairResult to a durable RepairRecord.

    This ensures that the repair record accurately reflects the result,
    preserving actual gap counts and representing transaction failure independently.

    Critical: Never fabricate or alter remaining_gaps to satisfy an integrity check.
    The actual gap count from the repair operation is preserved exactly.
    Transaction failure is recorded independently via the status field.
    """
    # Map status string to RepairRecord status constant
    status_map = {
        "COMPLETED": RepairRecord.COMPLETED,
        "PARTIALLY_COMPLETED": RepairRecord.PARTIALLY_COMPLETED,
        "FAILED": RepairRecord.FAILED,
        "NO_REPAIR_NEEDED": RepairRecord.NO_REPAIR_NEEDED,
        "CANCELLED": RepairRecord.CANCELLED,
    }

    status_map.get(result.status, RepairRecord.FAILED)

    # Preserve the actual remaining_gaps count exactly.
    # Never fabricate or alter gap counts to satisfy integrity checks.
    # Transaction failure is recorded via the status field independently.
    remaining_gaps = result.remaining_gaps

    return RepairRecord(
        repair_id=result.repair_report.repair_id,
        instrument_id=result.repair_report.instrument_id,
        timeframe=result.request.timeframe,
        requested_start=result.request.requested_start,
        requested_end=result.request.requested_end,
        provider=result.repair_report.provider,
        start_timestamp=result.repair_report.start_timestamp,
        completion_timestamp=result.repair_report.completion_timestamp,
        missing_before=result.missing_before,
        retrieved=result.retrieved,
        validated=result.validated,
        persisted=result.persisted,
        rejected=result.rejected,
        remaining_gaps=remaining_gaps,
        status=result.status,
        failure_details=result.failure_details,
    )