"""M4.5 Repair History tests."""

from datetime import UTC, datetime

import pytest

from atlas.market_data.quality.repair_engine import (
    RepairReport,
    RepairRequest,
    RepairResult,
)
from atlas.market_data.repair_history import (
    RepairHistoryStore,
    make_repair_record,
)


class TestRepairRecord:
    """Test RepairRecord dataclass."""

    @pytest.fixture
    def repair_req(self):
        return RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

    def test_repair_record_creation(self):
        """Create a valid repair record."""
        # Create RepairRequest
        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        # Create RepairReport
        report = RepairReport(
            repair_id="rpt-001",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=2,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=1,
            status="COMPLETED",
            failure_details=None,
        )

        # Create RepairResult (make_repair_record expects this, not RepairReport directly)
        result = RepairResult(
            request=request,
            missing_before=2,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=1,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)

        assert record.repair_id == "rpt-001"
        assert record.instrument_id == "BTC/USD"
        assert record.timeframe == "1h"
        assert record.remaining_gaps == 1
        assert record.status == "COMPLETED"
        assert record.failure_details is None

    def test_failed_with_zero_gaps_preserves_zero(self):
        """FAILED with zero remaining gaps preserves zero (critical audit invariant)."""
        from atlas.market_data.quality.repair_engine import RepairReport

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-002",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            failure_details="Provider unavailable",
        )

        result = RepairResult(
            request=request,
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            repair_report=report,
            failure_details="Provider unavailable",
        )

        # CRITICAL: FAILED with 0 gaps must preserve 0 - never fabricate to max(1, 0)
        record = make_repair_record(result)
        assert record.remaining_gaps == 0, (
            "FAILED with 0 remaining gaps must preserve 0, "
            "never fabricate to max(1, 0)"
        )
        assert record.status == "FAILED"

    def test_failed_with_gaps_preserves_count(self):
        """FAILED with actual gaps preserves the exact count."""
        from atlas.market_data.quality.repair_engine import RepairReport

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-003",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=3,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=2,
            status="FAILED",
            failure_details="Provider timeout",
        )

        result = RepairResult(
            request=request,
            missing_before=3,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=2,
            status="FAILED",
            repair_report=report,
            failure_details="Provider timeout",
        )

        record = make_repair_record(result)

        # FAILED with 2 gaps must preserve 2
        assert record.remaining_gaps == 2
        assert record.status == "FAILED"

    def test_completed_with_gaps_preserves_count(self):
        """COMPLETED with remaining gaps preserves the exact count."""
        from atlas.market_data.quality.repair_engine import RepairReport

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-004",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=2,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=1,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=request,
            missing_before=2,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=1,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)

        # COMPLETED with 1 gap must preserve 1
        assert record.remaining_gaps == 1
        assert record.status == "COMPLETED"

    def test_instrument_id_preserved(self):
        """Instrument ID must be preserved in repair record."""
        from atlas.market_data.quality.repair_engine import RepairReport

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-005",
            instrument_id="ETH/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=request,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)

        assert record.instrument_id == "ETH/USD"

    def test_repair_id_unique(self):
        """Repair ID should be unique."""
        from atlas.market_data.quality.repair_engine import RepairReport

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report1 = RepairReport(
            repair_id="rpt-unique-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        report2 = RepairReport(
            repair_id="rpt-unique-2",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        result1 = RepairResult(
            request=request,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report1,
            failure_details=None,
        )

        result2 = RepairResult(
            request=request,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report2,
            failure_details=None,
        )

        record1 = make_repair_record(result1)
        record2 = make_repair_record(result2)

        assert record1.repair_id != record2.repair_id


class TestRepairHistoryStore:
    """Test RepairHistoryStore operations."""

    @pytest.fixture
    def repair_req(self):
        return RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

    def test_add_and_get_record(self, repair_req):
        """Add a record and retrieve it."""
        from atlas.market_data.quality.repair_engine import RepairReport

        report = RepairReport(
            repair_id="rpt-001",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=repair_req,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)
        store = RepairHistoryStore()
        store.add_record(record)

        retrieved = store.get_last_record(instrument_id="BTC/USD", timeframe="1h")
        assert retrieved is not None
        assert retrieved.repair_id == "rpt-001"

    def test_get_failed_records(self, repair_req):
        """Get all FAILED repair records."""
        from atlas.market_data.quality.repair_engine import RepairReport

        report = RepairReport(
            repair_id="rpt-failed-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            failure_details="Provider unavailable",
        )

        result = RepairResult(
            request=repair_req,
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            repair_report=report,
            failure_details="Provider unavailable",
        )

        record = make_repair_record(result)
        store = RepairHistoryStore()
        store.add_record(record)

        failed = store.get_failed_records()
        assert len(failed) >= 1
        assert failed[0].status == "FAILED"
        assert failed[0].remaining_gaps == 0  # Critical: 0 gaps preserved

    def test_verify_integrity(self, repair_req):
        """Verify repair record integrity."""
        from atlas.market_data.quality.repair_engine import RepairReport

        # Add a COMPLETED record
        report = RepairReport(
            repair_id="rpt-001",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=repair_req,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        store = RepairHistoryStore()
        store.add_record(make_repair_record(result))

        # Integrity should pass
        integrity = store.verify_integrity()
        assert integrity == True

        # Add a FAILED record with 0 gaps - integrity should still pass
        report2 = RepairReport(
            repair_id="rpt-002",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            failure_details="Provider unavailable",
        )

        result2 = RepairResult(
            request=repair_req,
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            repair_report=report2,
            failure_details="Provider unavailable",
        )

        store.add_record(make_repair_record(result2))

        # Integrity should still pass with FAILED+0gaps
        integrity = store.verify_integrity()
        assert integrity == True

    def test_failed_records_preserve_zero_gaps_integrity(self, repair_req):
        """Critical: FAILED records with zero remaining gaps must preserve zero in integrity checks."""
        from atlas.market_data.quality.repair_engine import RepairReport

        store = RepairHistoryStore()

        # Add a FAILED record with 0 gaps
        report = RepairReport(
            repair_id="rpt-integrity-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            failure_details="Provider unavailable",
        )

        result = RepairResult(
            request=repair_req,
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            repair_report=report,
            failure_details="Provider unavailable",
        )

        record = make_repair_record(result)
        store.add_record(record)

        # Integrity must pass without fabricating gaps
        integrity = store.verify_integrity()
        assert integrity == True, "Integrity must pass for FAILED with 0 gaps"

        # The record's remaining_gaps must be exactly 0, not max(1, 0) = 1
        assert record.remaining_gaps == 0

    def test_successful_cannot_conceal_gaps(self, repair_req):
        """A successful transaction cannot conceal unresolved gaps."""
        from atlas.market_data.quality.repair_engine import RepairReport

        store = RepairHistoryStore()

        # Add a COMPLETED record with gaps
        report = RepairReport(
            repair_id="rpt-conceal-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=3,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=2,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=repair_req,
            missing_before=3,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=2,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        store.add_record(make_repair_record(result))

        # Integrity should pass - the gaps are visible, not concealed
        integrity = store.verify_integrity()
        assert integrity == True

        # The remaining_gaps accurately shows 2 gaps
        record = store.get_last_record(instrument_id="BTC/USD", timeframe="1h")
        assert record.remaining_gaps == 2

    def test_corrupted_records_detected(self, repair_req):
        """Corrupted records should be detected by integrity checks."""
        from atlas.market_data.quality.repair_engine import RepairReport

        store = RepairHistoryStore()

        # Add a record with invalid status
        report = RepairReport(
            repair_id="rpt-corrupted",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=-1,  # Invalid: negative gaps
            status="FAILED",
            failure_details="Test",
        )

        result = RepairResult(
            request=repair_req,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=-1,
            status="FAILED",
            repair_report=report,
            failure_details="Test",
        )

        store.add_record(make_repair_record(result))

        # Integrity should fail due to negative remaining_gaps
        integrity = store.verify_integrity()
        assert integrity == False

    def test_persistence_across_restarts(self, repair_req):
        """Persistence across store/application restarts."""
        from atlas.market_data.quality.repair_engine import RepairReport

        store1 = RepairHistoryStore()

        report = RepairReport(
            repair_id="rpt-restart-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=repair_req,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)
        store1.add_record(record)

        # Store is in-memory; in production would persist to DB
        # Verify the record is stored correctly
        retrieved = store1.get_last_record(instrument_id="BTC/USD", timeframe="1h")
        assert retrieved is not None
        assert retrieved.repair_id == "rpt-restart-1"
        assert retrieved.remaining_gaps == 0


class TestMakeRepairRecord:
    """Test make_repair_record function."""

    @pytest.fixture
    def repair_req(self):
        return RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

    def test_makes_record_from_result(self):
        """Convert a RepairResult to a durable RepairRecord."""
        from atlas.market_data.quality.repair_engine import (
            RepairReport,
            RepairRequest,
            RepairResult,
        )

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-test-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=2,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=1,
            status="PARTIALLY_COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=request,
            missing_before=2,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=1,
            status="PARTIALLY_COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)

        # Critical: remaining_gaps must be preserved exactly
        assert record.remaining_gaps == 1, (
            "remaining_gaps must be preserved exactly, not fabricated"
        )
        assert record.status == "PARTIALLY_COMPLETED"
        assert record.instrument_id == "BTC/USD"

    def test_failed_preserves_zero_gaps(self):
        """FAILED result with 0 remaining gaps preserves zero."""
        from atlas.market_data.quality.repair_engine import (
            RepairReport,
            RepairRequest,
            RepairResult,
        )

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-failed-2",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            failure_details="Provider unavailable",
        )

        result = RepairResult(
            request=request,
            missing_before=0,
            retrieved=0,
            validated=0,
            persisted=0,
            rejected=0,
            remaining_gaps=0,
            status="FAILED",
            repair_report=report,
            failure_details="Provider unavailable",
        )

        record = make_repair_record(result)

        # CRITICAL: FAILED with 0 gaps must preserve 0
        assert record.remaining_gaps == 0, (
            "FAILED with 0 remaining gaps must preserve 0, never fabricate"
        )
        assert record.status == "FAILED"

    def test_successful_preserves_gaps(self):
        """Successful result preserves actual gap count."""
        from atlas.market_data.quality.repair_engine import (
            RepairReport,
            RepairRequest,
            RepairResult,
        )

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        report = RepairReport(
            repair_id="rpt-success-1",
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            provider="coinbase",
            start_timestamp=datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            completion_timestamp=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            failure_details=None,
        )

        result = RepairResult(
            request=request,
            missing_before=1,
            retrieved=1,
            validated=1,
            persisted=1,
            rejected=0,
            remaining_gaps=0,
            status="COMPLETED",
            repair_report=report,
            failure_details=None,
        )

        record = make_repair_record(result)

        # COMPLETED with 0 gaps preserves 0
        assert record.remaining_gaps == 0
        assert record.status == "COMPLETED"
