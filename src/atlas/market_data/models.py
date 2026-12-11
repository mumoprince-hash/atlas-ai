"""Canonical market-data contracts for ATLAS M4.

Provider-independent models and interfaces for instruments, OHLCV candles,
quotes/ticks, provenance, and quality metadata.

Design principles:
- UTC timestamps internally.
- Decimal for financial price/size values (precision-safe).
- Invalid source data is rejected, not silently repaired.
- Missing optional provider fields are represented explicitly (None).
- Provenance is preserved on every record.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any


class AssetClass(str, Enum):
    CRYPTO = "crypto"
    FOREX = "forex"
    EQUITY = "equity"
    ETF = "etf"
    INDEX = "index"
    METAL = "metal"
    COMMODITY = "commodity"
    FUTURE = "future"
    OTHER = "other"


class InstrumentStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    DELISTED = "delisted"
    UNKNOWN = "unknown"


class DataQualityFlag(str, Enum):
    OK = "ok"
    STALE = "stale"
    DELAYED = "delayed"
    INCOMPLETE = "incomplete"
    CORRECTED = "corrected"
    SUSPECT = "suspect"
    INVALID_OHLCV = "invalid_ohlcv"
    INVALID_TIMESTAMP = "invalid_timestamp"
    SUSPECT_DUPLICATE = "suspicious_duplicate"
    PROVIDER_UNAVAILABLE = "provider_unavailable"


def utc_now() -> datetime:
    return datetime.now(UTC)


def ensure_utc(ts: datetime, *, name: str = "timestamp") -> datetime:
    """Normalize a datetime to UTC. Naive datetimes are rejected (ambiguous)."""
    if not isinstance(ts, datetime):
        raise TypeError(f"{name} must be datetime")
    if ts.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware (UTC required); naive datetimes are ambiguous")
    return ts.astimezone(UTC)


def to_decimal(value: Any, *, name: str) -> Decimal:
    """Convert a numeric/str value to Decimal safely; rejects bool/NaN/inf."""
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        # float accepted only via string conversion by caller when explicitly intended
        if isinstance(value, float):
            raise TypeError(f"{name} must be Decimal/int/str for precision safety (float not allowed)")
        raise TypeError(f"{name} must be Decimal/int/str")
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as e:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from e
    if not d.is_finite():
        raise ValueError(f"{name} must be finite")
    return d


def decimal_non_negative(value: Any, *, name: str) -> Decimal:
    d = to_decimal(value, name=name)
    if d < 0:
        raise ValueError(f"{name} cannot be negative")
    return d


def decimal_positive(value: Any, *, name: str) -> Decimal:
    d = to_decimal(value, name=name)
    if d <= 0:
        raise ValueError(f"{name} must be > 0")
    return d


@dataclass(frozen=True)
class InstrumentId:
    """Canonical instrument identity.

    `canonical_id` is ATLAS's stable internal identifier.
    `provider_ids` maps provider name -> provider-specific identifier.
    """

    canonical_id: str
    symbol: str
    asset_class: AssetClass
    base_currency: str | None = None
    quote_currency: str | None = None
    exchange: str | None = None
    venue: str | None = None
    provider_ids: Mapping[str, str] = field(default_factory=dict)
    status: InstrumentStatus = InstrumentStatus.UNKNOWN
    description: str = ""

    def __post_init__(self) -> None:
        if not self.canonical_id or not self.canonical_id.strip():
            raise ValueError("canonical_id must not be empty")
        if not self.symbol or not self.symbol.strip():
            raise ValueError("symbol must not be empty")
        if not isinstance(self.asset_class, AssetClass):
            raise TypeError("asset_class must be AssetClass")
        if not isinstance(self.status, InstrumentStatus):
            raise TypeError("status must be InstrumentStatus")
        # normalize provider_ids to plain dict copy for immutability semantics
        object.__setattr__(self, "provider_ids", dict(self.provider_ids))
        for k, v in self.provider_ids.items():
            if not k or not str(k).strip() or not v or not str(v).strip():
                raise ValueError("provider_ids keys/values must be non-empty strings")

    @property
    def id(self) -> str:
        return self.canonical_id

    def identity_key(self) -> tuple[str, str | None, str | None, AssetClass]:
        """Identity collision guard: same symbol in different venue/asset class is not the same instrument."""
        return (self.symbol.upper(), (self.exchange or self.venue or None), self.quote_currency, self.asset_class)


@dataclass(frozen=True)
class DataProvenance:
    source: str
    provider_generated_at: datetime | None = None
    received_at: datetime | None = None
    validated_at: datetime | None = None
    validation_passed: bool = False
    quality_flags: tuple[DataQualityFlag, ...] = ()
    notes: tuple[str, ...] = ()
    source_transition: str | None = None  # e.g. "providerA->providerB" when explicitly recorded

    def __post_init__(self) -> None:
        if not self.source or not self.source.strip():
            raise ValueError("provenance.source must not be empty")
        for name in ("provider_generated_at", "received_at", "validated_at"):
            ts = getattr(self, name)
            if ts is not None:
                object.__setattr__(self, name, ensure_utc(ts, name=name))
        object.__setattr__(self, "quality_flags", tuple(self.quality_flags))
        object.__setattr__(self, "notes", tuple(self.notes))


@dataclass(frozen=True)
class Candle:
    """Canonical OHLCV candle. Financial values are Decimal."""

    instrument_id: str
    timeframe: str
    open_time: datetime
    close_time: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    provenance: DataProvenance
    is_complete: bool = True

    def __post_init__(self) -> None:
        if not self.instrument_id or not self.instrument_id.strip():
            raise ValueError("instrument_id must not be empty")
        if not self.timeframe or not self.timeframe.strip():
            raise ValueError("timeframe must not be empty")
        object.__setattr__(self, "open_time", ensure_utc(self.open_time, name="open_time"))
        object.__setattr__(self, "close_time", ensure_utc(self.close_time, name="close_time"))
        if self.close_time < self.open_time:
            raise ValueError("close_time must be >= open_time")
        for name in ("open", "high", "low", "close", "volume"):
            val = getattr(self, name)
            conv = decimal_non_negative if name == "volume" else decimal_positive
            object.__setattr__(self, name, conv(val, name=name))
        if self.high < self.low:
            raise ValueError("high cannot be below low")
        if self.open > self.high or self.open < self.low:
            raise ValueError("open must be within high/low range")
        if self.close > self.high or self.close < self.low:
            raise ValueError("close must be within high/low range")
        if not isinstance(self.provenance, DataProvenance):
            raise TypeError("provenance must be DataProvenance")

    @property
    def identity(self) -> tuple[str, str, datetime]:
        """Duplicate candle identity: instrument + timeframe + opening timestamp."""
        return (self.instrument_id, self.timeframe, self.open_time)


@dataclass(frozen=True)
class QuoteTick:
    """Normalized quote/tick. Optional fields are None when provider does not supply them."""

    instrument_id: str
    bid: Decimal | None = None
    ask: Decimal | None = None
    last: Decimal | None = None
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None
    last_size: Decimal | None = None
    exchange_timestamp: datetime | None = None
    receive_timestamp: datetime | None = None
    sequence: int | None = None
    provenance: DataProvenance = field(default_factory=lambda: DataProvenance(source="unknown"))

    def __post_init__(self) -> None:
        if not self.instrument_id or not self.instrument_id.strip():
            raise ValueError("instrument_id must not be empty")
        # At least one price field should exist for a meaningful tick.
        if self.bid is None and self.ask is None and self.last is None:
            raise ValueError("quote must contain at least one of bid/ask/last")
        for name in ("bid", "ask", "last"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, decimal_positive(val, name=name))
        for name in ("bid_size", "ask_size", "last_size"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, decimal_non_negative(val, name=name))
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise ValueError("bid cannot be greater than ask")
        for name in ("exchange_timestamp", "receive_timestamp"):
            ts = getattr(self, name)
            if ts is not None:
                object.__setattr__(self, name, ensure_utc(ts, name=name))
        if self.sequence is not None and self.sequence < 0:
            raise ValueError("sequence cannot be negative")
        if not isinstance(self.provenance, DataProvenance):
            raise TypeError("provenance must be DataProvenance")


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


@dataclass(frozen=True)
class QualityAssessment:
    """Structured quality assessment for a candle or candle series."""

    instrument_id: str
    timeframe: str
    candle_identity: tuple[str, str, datetime]  # (instrument_id, timeframe, open_time)
    assessment_timestamp: datetime
    status: DataQualityFlag
    validation_results: tuple[CandleValidationResult, ...]
    eligible_for_downstream: bool
    source: str
    explanation: str
    quality_flags: tuple[DataQualityFlag, ...] = ()