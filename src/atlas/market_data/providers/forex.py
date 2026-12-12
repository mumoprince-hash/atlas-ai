"""Forex market-data provider (Frankfurter.app public REST, ECB rates, no auth).

Uses public REST endpoints only. Normalizes into canonical ATLAS models.
No provider-specific schemas leak outside this module. No fabricated data:
when the provider is unavailable, endpoints report errors honestly rather
than returning invented prices.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from ..interfaces import (
    HistoricalCandleRequest,
    ProviderCapabilities,
    ProviderHealth,
    QuoteRequest,
    RateLimitInfo,
)
from ..models import (
    AssetClass,
    Candle,
    DataProvenance,
    DataQualityFlag,
    InstrumentId,
    InstrumentStatus,
    QuoteTick,
    ensure_utc,
)
from .http import get_json
from .reliability import (
    CircuitBreaker,
    ProviderError,
    ProviderErrorKind,
    RateLimiter,
    RetryPolicy,
    call_with_reliability,
)

FOREX_PROVIDER = "frankfurter"
BASE_URL = "https://api.frankfurter.app"

# Forex spot has no centralized intraday tape; Frankfurter free tier provides
# daily reference rates (business days). Declare only the daily timeframe.
TIMEFRAME_TO_GRANULARITY: dict[str, int] = {
    "1d": 86400,
}

# Major currency pairs (user's primary market). Each declared pair has a real
# data path via /latest and the date-range endpoint.
MAJOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("EUR", "USD"),
    ("GBP", "USD"),
    ("USD", "JPY"),
    ("USD", "CHF"),
    ("AUD", "USD"),
    ("USD", "CAD"),
    ("NZD", "USD"),
)


def _pair_to_symbol(base: str, quote: str) -> str:
    return f"{base}/{quote}"


def _symbol_to_pair(symbol: str) -> tuple[str, str] | None:
    parts = [p.strip().upper() for p in symbol.split("/")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def _canonical_id(base: str, quote: str) -> str:
    return f"FOREX:{_pair_to_symbol(base, quote)}:{FOREX_PROVIDER}"


def _utc_midnight(date_str: str) -> datetime:
    """Parse YYYY-MM-DD to a UTC midnight datetime."""
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=UTC)


def _decimal_str(value: Any, *, name: str) -> Decimal:
    try:
        d = Decimal(str(value))
    except Exception as e:
        raise ProviderError(f"invalid decimal for {name}: {value!r}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=FOREX_PROVIDER, retryable=False) from e
    if not d.is_finite():
        raise ProviderError(f"non-finite decimal for {name}: {value!r}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=FOREX_PROVIDER, retryable=False)
    return d


def _make_instrument(base: str, quote: str) -> InstrumentId:
    symbol = _pair_to_symbol(base, quote)
    return InstrumentId(
        canonical_id=_canonical_id(base, quote),
        symbol=symbol,
        asset_class=AssetClass.FOREX,
        base_currency=base,
        quote_currency=quote,
        exchange="frankfurter_app",
        venue="frankfurter_app",
        provider_ids={FOREX_PROVIDER: f"{base}/{quote}"},
        status=InstrumentStatus.ACTIVE,
        description=f"{base} / {quote}",
    )


@dataclass
class ForexProvider:
    """Provider adapter for Frankfurter.app daily forex reference rates (ECB)."""

    provider_name: str = FOREX_PROVIDER
    base_url: str = BASE_URL
    timeout_seconds: float = 10.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    circuit_breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    rate_limiter: RateLimiter = field(default_factory=lambda: RateLimiter(rate_per_second=2.0, burst=4))
    _fetch_json: Any = field(default=get_json, repr=False)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------
    def _get(self, path: str, params: dict[str, str] | None = None) -> Any:
        url = self.base_url.rstrip("/") + path
        if params:
            from urllib.parse import urlencode
            url = f"{url}?{urlencode(params)}"
        return call_with_reliability(
            lambda: self._fetch_json(url, provider=self.provider_name, timeout=self.timeout_seconds),
            provider=self.provider_name,
            policy=self.retry_policy,
            circuit=self.circuit_breaker,
            rate_limiter=self.rate_limiter,
        )

    # ------------------------------------------------------------------
    # Capabilities / health
    # ------------------------------------------------------------------
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=self.provider_name,
            supports_instrument_discovery=True,
            supports_historical_candles=True,
            supports_latest_quote=True,
            supports_streaming=False,
            supported_timeframes=tuple(TIMEFRAME_TO_GRANULARITY.keys()),
            supported_asset_classes=(AssetClass.FOREX.value,),
            notes=("Daily ECB reference rates only (free tier, no auth). Business days only; no centralized forex volume; volume=0.",),
        )

    def rate_limits(self) -> RateLimitInfo:
        return RateLimitInfo(
            provider=self.provider_name,
            requests_per_minute=None,
            burst_limit=None,
            notes=("Frankfurter.app free tier: no hard published rate limit; conservative local limiter applied.",),
        )

    def health(self) -> ProviderHealth:
        now = datetime.now(UTC)
        try:
            data = self._get("/latest", {"from": "EUR", "to": "USD"})
            ok = isinstance(data, dict) and isinstance(data.get("rates"), dict) and "USD" in data["rates"]
            return ProviderHealth(
                provider=self.provider_name,
                healthy=bool(ok),
                message="ok" if ok else "unexpected latest response",
                checked_at=now,
            )
        except Exception as e:  # noqa: BLE001
            return ProviderHealth(provider=self.provider_name, healthy=False, message=str(e), checked_at=now)

    # ------------------------------------------------------------------
    # Instrument discovery
    # ------------------------------------------------------------------
    def list_instruments(self) -> Iterable[InstrumentId]:
        """Return the declared major forex pairs as canonical instruments.

        The pair list is declared (Frankfurter has no symbol-list endpoint);
        every declared pair has a real data path via /latest and /range.
        """
        return [_make_instrument(base, quote) for base, quote in MAJOR_PAIRS]

    def get_instrument(self, instrument_id: str) -> InstrumentId | None:
        """Resolve a canonical id or provider symbol to an instrument."""
        if instrument_id.startswith("FOREX:") and instrument_id.endswith(f":{FOREX_PROVIDER}"):
            try:
                _, symbol, _ = instrument_id.split(":", 2)
            except ValueError:
                return None
        else:
            symbol = instrument_id
        pair = _symbol_to_pair(symbol)
        if pair is None:
            return None
        base, quote = pair
        if (base, quote) not in MAJOR_PAIRS:
            return None
        return _make_instrument(base, quote)

    # ------------------------------------------------------------------
    # Historical candles (daily, business days)
    # ------------------------------------------------------------------
    def get_historical_candles(self, request: HistoricalCandleRequest) -> Iterable[Candle]:
        if request.timeframe not in TIMEFRAME_TO_GRANULARITY:
            raise ProviderError(
                f"forex provider does not support timeframe {request.timeframe!r}; supported={sorted(TIMEFRAME_TO_GRANULARITY)}",
                kind=ProviderErrorKind.HTTP_4XX,
                provider=self.provider_name,
                retryable=False,
            )
        inst = self._resolve_instrument(request.instrument_id)
        base, quote = _symbol_to_pair(inst.symbol)
        end = ensure_utc(request.end, name="end") if request.end else datetime.now(UTC)
        limit = request.limit if request.limit is not None else 100
        if limit <= 0:
            return []
        start = ensure_utc(request.start, name="start") if request.start else (end - timedelta(days=limit))

        # Frankfurter range endpoint: /{start}..{end}?from=BASE&to=QUOTE
        path = f"/{start.strftime('%Y-%m-%d')}..{end.strftime('%Y-%m-%d')}"
        data = self._get(path, {"from": base, "to": quote})
        if not isinstance(data, dict) or not isinstance(data.get("rates"), dict):
            raise ProviderError("forex range response must contain rates", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False)

        rates = data["rates"]  # date_str -> {quote: rate}
        rows: list[Candle] = []
        prev_close: Decimal | None = None
        req_time = datetime.now(UTC)
        for date_str in sorted(rates.keys()):
            entry = rates[date_str]
            if not isinstance(entry, dict) or quote not in entry:
                continue
            rate = _decimal_str(entry[quote], name=f"{quote} rate")
            open_time = _utc_midnight(date_str)
            if open_time < start or open_time > end:
                continue
            close = rate
            open_ = prev_close if prev_close is not None else close
            high = max(open_, close)
            low = min(open_, close)
            prov = DataProvenance(
                source=FOREX_PROVIDER,
                provider_generated_at=open_time,
                received_at=req_time,
                validated_at=req_time,
                validation_passed=True,
                quality_flags=(DataQualityFlag.OK,),
            )
            try:
                rows.append(
                    Candle(
                        instrument_id=inst.canonical_id,
                        timeframe=request.timeframe,
                        open_time=open_time,
                        close_time=open_time + timedelta(days=1),
                        open=open_,
                        high=high,
                        low=low,
                        close=close,
                        volume=Decimal(0),
                        provenance=prov,
                        is_complete=True,
                    )
                )
            except Exception as e:  # noqa: BLE001
                raise ProviderError(f"invalid forex candle data: {e}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False) from e
            prev_close = close
        rows.sort(key=lambda c: c.open_time)
        if request.limit is not None:
            rows = rows[-request.limit:]
        return rows

    # ------------------------------------------------------------------
    # Latest quote
    # ------------------------------------------------------------------
    def get_latest_quote(self, request: QuoteRequest) -> QuoteTick | None:
        inst = self._resolve_instrument(request.instrument_id)
        base, quote = _symbol_to_pair(inst.symbol)
        data = self._get("/latest", {"from": base, "to": quote})
        if not isinstance(data, dict) or not isinstance(data.get("rates"), dict):
            return None
        rate = data["rates"].get(quote)
        if rate is None:
            return None
        last = _decimal_str(rate, name=f"{quote} rate")
        date_str = data.get("date")
        ts = _utc_midnight(date_str) if isinstance(date_str, str) else datetime.now(UTC)
        prov = DataProvenance(
            source=FOREX_PROVIDER,
            provider_generated_at=ts,
            received_at=datetime.now(UTC),
            validated_at=datetime.now(UTC),
            validation_passed=True,
            quality_flags=(DataQualityFlag.OK,),
        )
        return QuoteTick(
            instrument_id=inst.canonical_id,
            last=last,
            bid=None,
            ask=None,
            exchange_timestamp=ts,
            receive_timestamp=datetime.now(UTC),
            provenance=prov,
        )

    # ------------------------------------------------------------------
    # MarketAdapter interface: fetch(symbol, timeframe, bars) -> list[Candle]
    # ------------------------------------------------------------------
    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        """Return up to ``bars`` daily candles in ascending time order."""
        if timeframe not in TIMEFRAME_TO_GRANULARITY:
            raise ProviderError(
                f"forex provider does not support timeframe {timeframe!r}; supported={sorted(TIMEFRAME_TO_GRANULARITY)}",
                kind=ProviderErrorKind.HTTP_4XX,
                provider=self.provider_name,
                retryable=False,
            )
        inst = self.get_instrument(symbol)
        if inst is None:
            raise ProviderError(
                f"unknown or unsupported forex instrument: {symbol}",
                kind=ProviderErrorKind.NOT_FOUND,
                provider=self.provider_name,
                retryable=False,
            )
        end = datetime.now(UTC)
        start = end - timedelta(days=max(bars, 1))
        request = HistoricalCandleRequest(
            instrument_id=inst.canonical_id,
            timeframe=timeframe,
            start=start,
            end=end,
            limit=bars,
        )
        return list(self.get_historical_candles(request))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _resolve_instrument(self, instrument_id: str) -> InstrumentId:
        inst = self.get_instrument(instrument_id)
        if inst is None:
            raise ProviderError(
                f"unknown or unsupported forex instrument: {instrument_id}",
                kind=ProviderErrorKind.NOT_FOUND,
                provider=self.provider_name,
                retryable=False,
            )
        return inst
