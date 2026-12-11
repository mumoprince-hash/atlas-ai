"""Candle validation (M4.5 Phase B).

Reusable validation of OHLCV candles against consistency rules.
Never silently correct invalid values — invalid records are rejected with explanation.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Candle, DataQualityFlag, decimal_non_negative, decimal_positive


@dataclass(frozen=True)
class CandleValidationResult:
    """Result of validating a single candle against OHLCV and timestamp rules."""

    candle: Candle
    is_valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    quality_flags: tuple[DataQualityFlag, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "errors", tuple(self.errors))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "quality_flags", tuple(self.quality_flags))


def _validate_price_consistency(candle: Candle) -> tuple[list[str], list[str], list[DataQualityFlag]]:
    """Validate OHLC price consistency. Returns (errors, warnings, quality_flags)."""
    errors: list[str] = []
    warnings: list[str] = []
    qf: list[DataQualityFlag] = []

    # Open must be positive
    try:
        decimal_positive(candle.open, name="open")
    except ValueError as e:
        errors.append(f"open must be positive: {e}")

    # High must be >= low
    if candle.high < candle.low:
        errors.append("high must be greater than or equal to low")

    # High must be >= open and >= close
    if candle.high < candle.open:
        errors.append("high must be greater than or equal to open")
    if candle.high < candle.close:
        errors.append("high must be greater than or equal to close")

    # Low must be <= open and <= close
    if candle.low > candle.open:
        errors.append("low must be less than or equal to open")
    if candle.low > candle.close:
        errors.append("low must be less than or equal to close")

    # Close must be positive
    try:
        decimal_positive(candle.close, name="close")
    except ValueError as e:
        errors.append(f"close must be positive: {e}")

    if errors:
        qf.append(DataQualityFlag.INVALID_OHLCV)

    return errors, warnings, qf


def _validate_volume(candle: Candle) -> tuple[list[str], list[str], list[DataQualityFlag]]:
    """Validate volume. Returns (errors, warnings, quality_flags)."""
    errors: list[str] = []
    warnings: list[str] = []
    qf: list[DataQualityFlag] = []

    # Volume must be non-negative (enforced by Candle.__post_init__ via decimal_non_negative)
    # But we double-check here in case the candle was constructed outside __post_init__
    try:
        decimal_non_negative(candle.volume, name="volume")
    except ValueError as e:
        errors.append(f"volume must be non-negative: {e}")

    if errors:
        qf.append(DataQualityFlag.INVALID_OHLCV)

    return errors, warnings, qf


def _validate_timestamps(candle: Candle) -> tuple[list[str], list[str], list[DataQualityFlag]]:
    """Validate timestamp consistency. Returns (errors, warnings, quality_flags)."""
    errors: list[str] = []
    warnings: list[str] = []
    qf: list[DataQualityFlag] = []

    # open_time and close_time must be UTC (enforced by Candle.__post_init__)
    # close_time must be >= open_time (enforced by Candle.__post_init__)
    # These are guaranteed by the Candle dataclass invariant, but we record warnings
    # if someone constructs a candle by-passing __post_init__

    if candle.close_time < candle.open_time:
        errors.append("close_time must be after open_time")
        qf.append(DataQualityFlag.INVALID_TIMESTAMP)

    return errors, warnings, qf


def validate_candle_full(candle: Candle) -> CandleValidationResult:
    """Full validation of a candle returning a structured result."""
    all_errors: list[str] = []
    all_warnings: list[str] = []
    all_qf: list[DataQualityFlag] = []

    # Price consistency
    price_errors, price_warnings, price_qf = _validate_price_consistency(candle)
    all_errors.extend(price_errors)
    all_warnings.extend(price_warnings)
    all_qf.extend(price_qf)

    # Volume
    volume_errors, volume_warnings, volume_qf = _validate_volume(candle)
    all_errors.extend(volume_errors)
    all_warnings.extend(volume_warnings)
    all_qf.extend(volume_qf)

    # Timestamps
    ts_errors, ts_warnings, ts_qf = _validate_timestamps(candle)
    all_errors.extend(ts_errors)
    all_warnings.extend(ts_warnings)
    all_qf.extend(ts_qf)

    is_valid = len(all_errors) == 0
    quality_flags = tuple(all_qf)

    return CandleValidationResult(
        candle=candle,
        is_valid=is_valid,
        errors=tuple(all_errors),
        warnings=tuple(all_warnings),
        quality_flags=quality_flags,
    )