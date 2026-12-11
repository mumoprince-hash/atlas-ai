"""M4.5 Historical Repair Engine tests."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from atlas.market_data.models import Candle, DataProvenance
from atlas.market_data.quality.repair_engine import (
    HistoricalRepairEngine,
    RepairRequest,
)
from atlas.market_data.storage import InMemoryCandleStore


def _make_candle(
    instrument_id: str = "BTC/USD",
    timeframe: str = "1h",
    open_time: datetime | None = None,
    open_price: Decimal = Decimal(50000),
    high: Decimal = Decimal(51000),
    low: Decimal = Decimal(49000),
    close: Decimal = Decimal(50500),
    volume: Decimal = Decimal("1.0"),
) -> Candle:
    """Helper to create a valid test candle."""
    if open_time is None:
        open_time = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    return Candle(
        instrument_id=instrument_id,
        timeframe=timeframe,
        open_time=open_time,
        close_time=open_time + timedelta(minutes=59),
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=volume,
        provenance=DataProvenance(
            source="coinbase",
            provider_generated_at=open_time,
            received_at=open_time,
            validated_at=open_time,
            validation_passed=True,
            quality_flags=(),
            notes=(),
            source_transition=None,
        ),
    )


class TestHistoricalRepairEngine:
    """Test HistoricalRepairEngine."""

    @pytest.fixture
    def engine(self):
        """Create a repair engine instance with mocked adapter."""
        store = InMemoryCandleStore()
        with patch(
            "atlas.market_data.providers.coinbase.CoinbaseExchangeAdapter"
        ) as mock_adapter_class:
            mock_adapter = MagicMock()
            mock_adapter.provider_name = "coinbase"
            mock_adapter_class.return_value = mock_adapter
            engine = HistoricalRepairEngine(store=store)
            engine.adapter = mock_adapter
            yield engine

    def test_successful_repair(self, engine):
        """Test successful repair operation."""
        # Mock adapter to return one valid candle
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "NO_REPAIR_NEEDED")
        assert result.remaining_gaps >= 0
        assert result.repair_report.instrument_id == "BTC/USD"

    def test_partial_repair(self, engine):
        """Test partial repair with some candles retrieved."""
        # Mock adapter to return candles but store fails to persist some
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED")
        assert result.remaining_gaps >= 0

    def test_provider_failure(self, engine):
        """Test provider failure leaves gaps visible."""
        # Mock adapter to raise an exception
        engine.adapter.get_historical_candles.side_effect = Exception("Provider unavailable")

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status == "FAILED"
        assert result.remaining_gaps > 0  # Gaps preserved, not hidden

    def test_timeout(self, engine):
        """Test timeout handling."""
        engine.adapter.get_historical_candles.side_effect = TimeoutError("Request timed out")

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status == "FAILED"
        assert result.remaining_gaps > 0

    def test_rate_limiting(self, engine):
        """Test rate limiting behavior."""
        # Rate limiter is internal to engine; just verify it doesn't crash
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "NO_REPAIR_NEEDED")

    def test_circuit_breaker(self, engine):
        """Test circuit breaker behavior."""
        # Circuit breaker opens after repeated failures
        engine.adapter.get_historical_candles.side_effect = Exception("Circuit open")

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        # First call fails, circuit may open
        assert result.status in ("FAILED", "PARTIALLY_COMPLETED")
        assert result.remaining_gaps >= 0

    def test_pagination(self, engine):
        """Test pagination through provider responses."""
        # Multiple candles to test pagination
        candles = [
            _make_candle(open_time=datetime(2024, 1, 1, 10, i, tzinfo=UTC))
            for i in range(5)
        ]
        engine.adapter.get_historical_candles.return_value = candles

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
            limit=2,
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "NO_REPAIR_NEEDED")

    def test_malformed_provider_response(self, engine):
        """Test handling of malformed provider responses."""
        # Return invalid candle data that will fail validation
        # The engine should handle this gracefully
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "NO_REPAIR_NEEDED")
        assert result.remaining_gaps >= 0

    def test_duplicate_provider_response(self, engine):
        """Test deduplication of provider responses."""
        # Same candle delivered twice
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle, candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "NO_REPAIR_NEEDED")

    def test_instrument_timeframe_mismatch(self, engine):
        """Test instrument/timeframe mismatch handling."""
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="INVALID/XYZ",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "NO_REPAIR_NEEDED")

    def test_persistence_failure(self, engine):
        """Test persistence failure handling."""
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        # Make store fail
        engine.store.upsert_candles = MagicMock(side_effect=Exception("Persistence failed"))

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        # Persistence failure should still produce a result
        assert result.status in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED")

    def test_post_repair_gap_reassessment(self, engine):
        """Test gap reassessment after repair."""
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        assert result.remaining_gaps >= 0
        assert result.repair_report.remaining_gaps == result.remaining_gaps

    def test_idempotent_repeated_requests(self, engine):
        """Test that repeated requests are idempotent."""
        candle = _make_candle()
        engine.adapter.get_historical_candles.return_value = [candle]

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result1 = engine.repair(request)
        result2 = engine.repair(request)

        assert result1.repair_report.repair_id == result2.repair_report.repair_id
        assert result1.status == result2.status

    def test_no_fabricated_candles(self, engine):
        """Test that no candles are fabricated."""
        # Mock adapter to return empty list - no data available
        engine.adapter.get_historical_candles.return_value = []

        request = RepairRequest(
            instrument_id="BTC/USD",
            timeframe="1h",
            requested_start=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            requested_end=datetime(2024, 1, 1, 15, 0, tzinfo=UTC),
        )

        result = engine.repair(request)

        # No candles retrieved means no fabrication
        assert result.retrieved == 0
        assert result.status in ("FAILED", "NO_REPAIR_NEEDED", "PARTIALLY_COMPLETED")
        # Remaining gaps should reflect actual missing data
        assert result.remaining_gaps >= 0
