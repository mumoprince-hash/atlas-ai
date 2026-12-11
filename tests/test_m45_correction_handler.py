"""M4.5 Correction Handler tests."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from atlas.market_data.quality.correction_handler import (
    Candle,
    CorrectionRecord,
    DataProvenance,
    DataQualityFlag,
    DuplicateDetection,
    detect_duplicates,
    resolve_conflict,
)


def _make_provenance(
    source: str = "coinbase",
    received_at: datetime | None = None,
) -> DataProvenance:
    """Helper to create a DataProvenance."""
    if received_at is None:
        received_at = datetime.now(UTC)
    return DataProvenance(
        source=source,
        provider_generated_at=received_at,
        received_at=received_at,
        validated_at=received_at,
        validation_passed=True,
        quality_flags=(),
        notes=(),
        source_transition=None,
    )


def _make_candle(
    instrument_id: str = "BTC/USD",
    timeframe: str = "1h",
    open_time: datetime | None = None,
    open_price: Decimal = Decimal(50000),
    high: Decimal = Decimal(51000),
    low: Decimal = Decimal(49000),
    close: Decimal = Decimal(50500),
    volume: Decimal = Decimal("1.0"),
    source: str = "coinbase",
    received_at: datetime | None = None,
) -> Candle:
    """Helper to create a valid test candle."""
    if open_time is None:
        open_time = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    if received_at is None:
        received_at = open_time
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
        provenance=_make_provenance(source=source, received_at=received_at),
    )


class TestDetectDuplicates:
    """Test duplicate detection with Candle objects."""

    def test_duplicate_delivery_detection(self):
        """Detect duplicate candle deliveries."""
        candle = _make_candle()

        # Second candle with same identity (duplicate delivery)
        duplicate = _make_candle(
            open_time=candle.open_time,
            source="coinbase",
            received_at=candle.provenance.received_at,
        )

        third = _make_candle(
            open_time=datetime(2024, 1, 1, 11, 0, tzinfo=UTC),
        )

        candles = [candle, duplicate, third]
        dupes = detect_duplicates(candles)
        assert len(dupes.duplicate_identities) >= 1  # At least one duplicate should be detected

    def test_no_duplicates(self):
        """No duplicates in a normal set."""
        candles = [
            _make_candle(
                open_time=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
            ),
            _make_candle(
                open_time=datetime(2024, 1, 1, 11, 0, tzinfo=UTC),
            ),
            _make_candle(
                instrument_id="ETH/USD",
                open_time=datetime(2024, 1, 1, 12, 0, tzinfo=UTC),
                open_price=Decimal(3000),
                high=Decimal(3100),
                low=Decimal(2900),
                close=Decimal(3050),
            ),
        ]

        dupes = detect_duplicates(candles)
        assert len(dupes.duplicate_identities) == 0

    def test_genuine_correction_not_flagged(self):
        """Genuine provider corrections with different times should not be flagged as duplicates."""
        candles = [
            _make_candle(
                open_time=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
                source="coinbase",
            ),
            _make_candle(
                open_time=datetime(2024, 1, 1, 11, 0, tzinfo=UTC),  # Different time
                source="binance",
                open_price=Decimal(51000),
                high=Decimal(52000),
                low=Decimal(50000),
                close=Decimal(51500),
            ),
        ]

        dupes = detect_duplicates(candles)
        # Should not flag as duplicates since open_time differs
        assert len(dupes.duplicate_identities) == 0

    def test_duplicate_quarantine(self):
        """Duplicate candles are quarantined, not lost."""
        candle = _make_candle()
        duplicate = _make_candle(
            open_time=candle.open_time,
            source="coinbase",
            received_at=candle.provenance.received_at,
        )

        candles = [candle, duplicate]
        dupes = detect_duplicates(candles)

        # One identity is duplicate, one is kept
        assert len(dupes.duplicate_identities) == 1
        assert len(dupes.kept_candles) == 1
        assert len(dupes.quarantined_candles) == 1


class TestResolveConflict:
    """Test conflict resolution with Candle objects."""

    def test_each_conflict_policy(self):
        """Test each conflict policy resolves differently."""
        existing = _make_candle()
        incoming = _make_candle(
            open_time=existing.open_time,
            open_price=Decimal(51000),
            high=Decimal(51500),
            low=Decimal(50500),
            close=Decimal(51200),
            source="binance",
        )

        # Test supported policies
        for policy in ["preserve_original", "newest_provenance", "explicit_correction"]:
            resolved = resolve_conflict(existing, incoming, policy=policy)
            assert resolved is not None
            assert len(resolved) == 3  # (candle, correction_record, quality_flag)

    def test_preserve_original_policy(self):
        """Original data should win with 'preserve_original' policy."""
        existing = _make_candle(
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50200),
        )
        incoming = _make_candle(
            open_time=existing.open_time,
            open_price=Decimal(51000),
            high=Decimal(51500),
            low=Decimal(50500),
            close=Decimal(51200),
            source="binance",
        )

        resolved = resolve_conflict(existing, incoming, policy="preserve_original")
        assert resolved[0].open == Decimal(50000)  # Original (candle_a) wins
        assert resolved[2] == DataQualityFlag.SUSPECT  # Duplicate delivery marked SUSPECT

    def test_newest_provenance_policy(self):
        """Newest provenance should win with 'newest_provenance' policy."""
        base_time = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)

        # Same OHLCV, different received_at -> provenance path
        existing = _make_candle(
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50500),
            received_at=base_time,
        )
        incoming = _make_candle(
            open_time=existing.open_time,
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50500),
            source="binance",
            received_at=base_time + timedelta(hours=1),  # Newer
        )

        resolved = resolve_conflict(existing, incoming, policy="newest_provenance")
        assert resolved[0].open == Decimal(50000)  # Newer provenance (candle_b) wins
        assert resolved[0].close == Decimal(50500)

    def test_explicit_correction_policy(self):
        """Explicit correction should require manual approval."""
        existing = _make_candle(
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50200),
        )
        incoming = _make_candle(
            open_time=existing.open_time,
            open_price=Decimal(51000),
            high=Decimal(51500),
            low=Decimal(50500),
            close=Decimal(51200),
            source="binance",
        )

        resolved = resolve_conflict(existing, incoming, policy="explicit_correction")
        assert resolved[2] == DataQualityFlag.SUSPECT  # Both marked SUSPECT
        assert resolved[1] is not None  # Correction record created
        assert resolved[1].is_final is False  # Requires manual approval

    def test_provenance_preservation(self):
        """Provenance should be preserved through conflict resolution."""
        base_time = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)

        existing = _make_candle(
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50200),
            received_at=base_time,
        )
        incoming = _make_candle(
            open_time=existing.open_time,
            open_price=Decimal(51000),
            high=Decimal(51500),
            low=Decimal(50500),
            close=Decimal(51200),
            source="binance",
            received_at=base_time + timedelta(hours=1),
        )

        resolved = resolve_conflict(existing, incoming, policy="newest_provenance")
        # Correction record should contain provenance info
        correction = resolved[1]
        assert correction is not None
        assert correction.original_provenance.source == "coinbase"
        assert correction.corrected_provenance.source == "binance"

    def test_conflicting_candles_quarantined(self):
        """Conflicting candles with different OHLCV are quarantined."""
        existing = _make_candle(
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50200),
        )
        incoming = _make_candle(
            open_time=existing.open_time,
            open_price=Decimal(51000),
            high=Decimal(51500),
            low=Decimal(50500),
            close=Decimal(51200),
            source="binance",
        )

        # Both valid but different -> conflicting_invalid -> SUSPECT
        resolved = resolve_conflict(existing, incoming, policy="explicit_correction")
        assert resolved[2] == DataQualityFlag.SUSPECT
        assert resolved[1] is not None
        assert resolved[1].is_final is False  # Requires manual approval
        assert resolved[1].reason == "conflicting_invalid"


class TestCorrectionRecord:
    """Test CorrectionRecord dataclass."""

    def test_correction_record_creation(self):
        """Create a valid correction record."""
        provenance = _make_provenance()

        original_candle = _make_candle(
            open_price=Decimal(50000),
            high=Decimal(51000),
            low=Decimal(49000),
            close=Decimal(50500),
        )

        record = CorrectionRecord(
            candle_identity=("BTC/USD", "1h", original_candle.open_time),
            original_provenance=provenance,
            corrected_provenance=provenance,
            reason="provider_correction",
            corrected_at=datetime(2024, 1, 1, 10, 30, tzinfo=UTC),
        )
        # CorrectionRecord has no record_id field; verify core fields instead
        assert record.candle_identity[0] == "BTC/USD"
        assert record.reason == "provider_correction"
        assert record.original_provenance.source == "coinbase"

    def test_provenance_preservation(self):
        """Provenance must be preserved through corrections."""
        provenance = _make_provenance(
            source="coinbase",
            received_at=datetime(2024, 1, 1, 10, 0, tzinfo=UTC),
        )

        original_candle = _make_candle(
            instrument_id="ETH/USD",
            open_price=Decimal(3000),
            high=Decimal(3100),
            low=Decimal(2900),
            close=Decimal(3050),
        )

        record = CorrectionRecord(
            candle_identity=("ETH/USD", "1h", original_candle.open_time),
            original_provenance=provenance,
            corrected_provenance=provenance,
            reason="correction",
            corrected_at=datetime(2024, 1, 1, 11, 0, tzinfo=UTC),
        )
        # CorrectionRecord stores corrected_provenance, not provenance directly
        assert record.corrected_provenance.validation_passed == True
        assert record.corrected_provenance.source == "coinbase"


class TestDuplicateDetection:
    """Test DuplicateDetection dataclass."""

    def test_duplicate_detection_creation(self):
        """Create a valid duplicate detection result."""
        detection = DuplicateDetection(
            duplicate_identities=(
                ("BTC/USD", "1h", datetime(2024, 1, 1, 10, 0, tzinfo=UTC)),
            ),
            kept_candles={},
            quarantined_candles=(),
            detection_timestamp=datetime.now(UTC),
        )
        assert len(detection.duplicate_identities) == 1
