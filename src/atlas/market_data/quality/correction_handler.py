"""Corrections and duplicate handling (M4.5 Phase E).

Safe conflict detection and resolution for candle data.

- Detect conflicting candle identities.
- Preserve original provenance.
- Distinguish duplicate delivery from provider corrections.
- Record correction reasons.
- Maintain idempotent persistence.
- Quarantine unresolved conflicts.
- Preserve existing market-data history.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from ..models import Candle, DataProvenance, DataQualityFlag


@dataclass(frozen=True)
class CandleConflict:
    """A conflict detected between two candles with the same identity."""

    candle_a: Candle
    candle_b: Candle
    reason: str  # e.g. "price_discrepancy", "provenance_conflict", "timestamp_shift"
    severity: DataQualityFlag  # e.g. DataQualityFlag.SUSPECT, DataQualityFlag.INVALID_OHLCV

    @property
    def identity(self) -> tuple[str, str, datetime]:
        """The canonical candle identity shared by both candles."""
        return self.candle_a.identity


@dataclass(frozen=True)
class CorrectionRecord:
    """A recorded correction for a candle."""

    candle_identity: tuple[str, str, datetime]
    original_provenance: DataProvenance
    corrected_provenance: DataProvenance
    reason: str
    corrected_at: datetime
    approved_by: str | None = None  # operator, system, etc.
    is_final: bool = False  # whether this is the final word on the conflict


@dataclass(frozen=True)
class DuplicateDetection:
    """Result of duplicate detection for a candle series."""

    duplicate_identities: tuple[tuple[str, str, datetime], ...]
    # Mapping from duplicate identity to the candle that is kept
    kept_candles: dict[tuple[str, str, datetime], Candle]
    quarantined_candles: tuple[Candle, ...]
    detection_timestamp: datetime


def detect_duplicates(candles: tuple[Candle, ...]) -> DuplicateDetection:
    """Detect duplicate candles in a series (same instrument_id + timeframe + open_time).

    Returns the duplicate identities, the kept candle (by provenance priority:
    most recent received_at), and any quarantined candles.
    """
    # Group candles by identity
    identity_groups: dict[tuple[str, str, datetime], list[Candle]] = {}
    for c in candles:
        ident = c.identity
        if ident not in identity_groups:
            identity_groups[ident] = []
        identity_groups[ident].append(c)

    duplicate_identities: list[tuple[str, str, datetime]] = []
    kept_candles: dict[tuple[str, str, datetime], Candle] = {}
    quarantined_candles: list[Candle] = []

    for ident, group in identity_groups.items():
        if len(group) == 1:
            # No duplicate, keep as-is
            kept_candles[ident] = group[0]
        else:
            # Duplicate detected - sort by provenance priority (most recent received_at first)
            sorted_group = sorted(
                group,
                key=lambda c: c.provenance.received_at or datetime(1970, 1, 1, tzinfo=UTC),
                reverse=True,
            )
            kept_candles[ident] = sorted_group[0]
            # Record the duplicate identity
            duplicate_identities.append(ident)
            # Quarantine the rest
            quarantined_candles.extend(sorted_group[1:])

    return DuplicateDetection(
        duplicate_identities=tuple(duplicate_identities),
        kept_candles=kept_candles,
        quarantined_candles=tuple(quarantined_candles),
        detection_timestamp=datetime.now(UTC),
    )


def resolve_conflict(
    candle_a: Candle,
    candle_b: Candle,
    *,
    policy: str = "preserve_original",
) -> tuple[Candle, CorrectionRecord | None, DataQualityFlag]:
    """Resolve a conflict between two candles with the same identity.

    Args:
        candle_a: First candle in the conflict.
        candle_b: Second candle in the conflict.
        policy: Resolution policy. Options:
            - "preserve_original": Keep the first/canonical candle, mark the other as suspect.
            - "newest_provenance": Keep the candle with the more recent/reliable provenance.
            - "explicit_correction": Require manual approval; both marked SUSPECT.

    Returns:
        (kept_candle, correction_record, quality_flag)
        - kept_candle: The candle that should be persisted.
        - correction_record: Record of the correction (or None if no correction needed).
        - quality_flag: The quality flag to assign to the kept candle.
    """
    # If the candles are identical in all OHLCV fields, difference is only provenance/timing
    a_ohlcv_equal = (
        candle_a.open == candle_b.open
        and candle_a.high == candle_b.high
        and candle_a.low == candle_b.low
        and candle_a.close == candle_b.close
        and candle_a.volume == candle_b.volume
    )

    if a_ohlcv_equal:
        # Same OHLCV values - difference is only provenance, received_at, or notes

        if policy == "preserve_original":
            # Keep candle_a, mark candle_b as suspicious (duplicate delivery)
            correction = CorrectionRecord(
                candle_identity=candle_a.identity,
                original_provenance=candle_b.provenance,
                corrected_provenance=candle_a.provenance,
                reason="duplicate_delivery",
                corrected_at=datetime.now(UTC),
                approved_by=None,
                is_final=True,
            )
            # Candle_a keeps its quality, candle_b gets SUSPECT quality flag
            return candle_a, correction, DataQualityFlag.SUSPECT

        elif policy == "newest_provenance":
            # Keep the candle with the more recent received_at timestamp
            received_a = candle_a.provenance.received_at
            received_b = candle_b.provenance.received_at

            # Use candle open_time as fallback for received_at if None
            if received_a is None:
                received_a = candle_a.open_time
            if received_b is None:
                received_b = candle_b.open_time

            # Ensure both are comparable (convert to UTC if needed)
            if isinstance(received_a, datetime) and received_a.tzinfo is None:
                received_a = received_a.replace(tzinfo=UTC)
            if isinstance(received_b, datetime) and received_b.tzinfo is None:
                received_b = received_b.replace(tzinfo=UTC)

            if received_b > received_a:
                # Keep candle_b, record correction for candle_a
                correction = CorrectionRecord(
                    candle_identity=candle_a.identity,
                    original_provenance=candle_a.provenance,
                    corrected_provenance=candle_b.provenance,
                    reason="newer_provenance",
                    corrected_at=datetime.now(UTC),
                    approved_by=None,
                    is_final=True,
                )
                return candle_b, correction, DataQualityFlag.OK
            else:
                # Keep candle_a
                correction = CorrectionRecord(
                    candle_identity=candle_a.identity,
                    original_provenance=candle_b.provenance,
                    corrected_provenance=candle_a.provenance,
                    reason="older_provenance",
                    corrected_at=datetime.now(UTC),
                    approved_by=None,
                    is_final=True,
                )
                return candle_a, correction, DataQualityFlag.OK

        else:  # explicit_correction
            # Both marked as requiring manual approval - neither automatically persisted
            correction = CorrectionRecord(
                candle_identity=candle_a.identity,
                original_provenance=candle_a.provenance,
                corrected_provenance=candle_b.provenance,
                reason="requires_manual_approval",
                corrected_at=datetime.now(UTC),
                approved_by=None,
                is_final=False,
            )
            return candle_a, correction, DataQualityFlag.SUSPECT

    else:
        # OHLCV values differ - this is a genuine conflict
        # Validate each candle's OHLCV relationships
        a_valid = (
            candle_a.high >= candle_a.low
            and candle_a.high >= candle_a.open
            and candle_a.high >= candle_a.close
            and candle_a.low <= candle_a.open
            and candle_a.low <= candle_a.close
            and candle_a.open > 0
            and candle_a.close > 0
        )

        b_valid = (
            candle_b.high >= candle_b.low
            and candle_b.high >= candle_b.open
            and candle_b.high >= candle_b.close
            and candle_b.low <= candle_b.open
            and candle_b.low <= candle_b.close
            and candle_b.open > 0
            and candle_b.close > 0
        )

        if a_valid and not b_valid:
            # Only candle_a is valid - keep it, record correction for b
            correction = CorrectionRecord(
                candle_identity=candle_a.identity,
                original_provenance=candle_b.provenance,
                corrected_provenance=candle_a.provenance,
                reason="a_valid_b_invalid",
                corrected_at=datetime.now(UTC),
                approved_by=None,
                is_final=True,
            )
            return candle_a, correction, DataQualityFlag.OK

        elif b_valid and not a_valid:
            # Only candle_b is valid - keep it, record correction for a
            correction = CorrectionRecord(
                candle_identity=candle_a.identity,
                original_provenance=candle_a.provenance,
                corrected_provenance=candle_b.provenance,
                reason="a_invalid_b_valid",
                corrected_at=datetime.now(UTC),
                approved_by=None,
                is_final=True,
            )
            return candle_b, correction, DataQualityFlag.OK

        else:
            # Both invalid or both valid with different values - quarantine both
            correction = CorrectionRecord(
                candle_identity=candle_a.identity,
                original_provenance=candle_a.provenance,
                corrected_provenance=candle_b.provenance,
                reason="conflicting_invalid",
                corrected_at=datetime.now(UTC),
                approved_by=None,
                is_final=False,
            )
            # Mark both as SUSPECT - require manual resolution
            return candle_a, correction, DataQualityFlag.SUSPECT