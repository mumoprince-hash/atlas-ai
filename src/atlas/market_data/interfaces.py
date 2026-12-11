"""Provider-independent market-data interfaces.

Provider implementations must normalize into ATLAS canonical models.
No provider-specific response schemas should leak past these boundaries.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

from .models import Candle, InstrumentId, QuoteTick


@dataclass(frozen=True)
class ProviderCapabilities:
    provider: str
    supports_instrument_discovery: bool = False
    supports_historical_candles: bool = False
    supports_latest_quote: bool = False
    supports_streaming: bool = False
    supported_timeframes: tuple[str, ...] = ()
    supported_asset_classes: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RateLimitInfo:
    provider: str
    requests_per_minute: int | None = None
    requests_per_day: int | None = None
    concurrent_streams: int | None = None
    burst_limit: int | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderHealth:
    provider: str
    healthy: bool
    message: str = ""
    checked_at: datetime | None = None
    latency_ms: float | None = None
    rate_limit: RateLimitInfo | None = None
    details: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HistoricalCandleRequest:
    instrument_id: str
    timeframe: str
    start: datetime | None = None
    end: datetime | None = None
    limit: int | None = None


@dataclass(frozen=True)
class QuoteRequest:
    instrument_id: str


@dataclass(frozen=True)
class StreamSubscription:
    subscription_id: str
    instrument_ids: tuple[str, ...]
    channel: str  # e.g. "quote", "trade", "candle"
    timeframe: str | None = None


@runtime_checkable
class InstrumentDiscoveryProvider(Protocol):
    provider_name: str

    def list_instruments(self) -> Iterable[InstrumentId]:
        ...

    def get_instrument(self, instrument_id: str) -> InstrumentId | None:
        ...


@runtime_checkable
class HistoricalCandleProvider(Protocol):
    provider_name: str

    def get_historical_candles(self, request: HistoricalCandleRequest) -> Iterable[Candle]:
        ...


@runtime_checkable
class LatestQuoteProvider(Protocol):
    provider_name: str

    def get_latest_quote(self, request: QuoteRequest) -> QuoteTick | None:
        ...


@runtime_checkable
class StreamingMarketDataProvider(Protocol):
    provider_name: str

    async def subscribe(self, subscription: StreamSubscription) -> None:
        ...

    async def unsubscribe(self, subscription_id: str) -> None:
        ...

    def events(self) -> AsyncIterator[object]:
        """Yields normalized market-data events (QuoteTick/Candle/etc.)."""
        ...


@runtime_checkable
class ProviderHealthProvider(Protocol):
    provider_name: str

    def health(self) -> ProviderHealth:
        ...

    def capabilities(self) -> ProviderCapabilities:
        ...

    def rate_limits(self) -> RateLimitInfo:
        ...
