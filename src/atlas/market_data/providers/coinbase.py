"""Coinbase Exchange public market-data adapter (M4.2 reference provider).

Uses public REST endpoints only (no auth). Normalizes into canonical M4.1 models.
No provider-specific schemas leak outside this module.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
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
from ..timeframes import DEFAULT_TIMEFRAME_REGISTRY
from .http import get_json
from .reliability import (
    CircuitBreaker,
    ProviderError,
    ProviderErrorKind,
    RateLimiter,
    RetryPolicy,
    call_with_reliability,
)

COINBASE_PROVIDER = "coinbase_exchange"
BASE_URL = "https://api.exchange.coinbase.com"

# Coinbase Exchange candle granularities (seconds). Verified against public endpoint behavior.
TIMEFRAME_TO_GRANULARITY: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}
MAX_CANDLES_PER_REQUEST = 300


def _utc_from_unix_seconds(value: Any) -> datetime:
    try:
        return datetime.fromtimestamp(int(value), tz=UTC)
    except Exception as e:
        raise ValueError(f"invalid unix timestamp: {value!r}") from e


def _decimal_str(value: Any, *, name: str) -> Decimal:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} missing/invalid")
    try:
        d = Decimal(str(value))
    except Exception as e:
        raise ValueError(f"invalid decimal for {name}: {value!r}") from e
    if not d.is_finite():
        raise ValueError(f"non-finite decimal for {name}")
    return d


def canonical_instrument_from_product(product: dict[str, Any]) -> InstrumentId:
    product_id = str(product.get("id") or "").strip()
    base = str(product.get("base_currency") or "").strip().upper()
    quote = str(product.get("quote_currency") or "").strip().upper()
    if not product_id or not base or not quote:
        raise ProviderError("coinbase product missing id/base/quote", kind=ProviderErrorKind.INVALID_RESPONSE, provider=COINBASE_PROVIDER, retryable=False)
    # Reject ambiguous/malformed ids.
    if product_id != f"{base}-{quote}":
        # Some products may differ; only allow exact BASE-QUOTE mapping for safety.
        raise ProviderError(f"unsupported/ambiguous coinbase product id mapping: {product_id}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=COINBASE_PROVIDER, retryable=False)
    status_raw = str(product.get("status") or "unknown").lower()
    trading_disabled = bool(product.get("trading_disabled", False))
    if status_raw == "online" and not trading_disabled:
        status = InstrumentStatus.ACTIVE
    elif status_raw in {"offline", "delisted"}:
        status = InstrumentStatus.DELISTED
    else:
        status = InstrumentStatus.INACTIVE if trading_disabled else InstrumentStatus.UNKNOWN
    symbol = f"{base}/{quote}"
    return InstrumentId(
        canonical_id=f"CRYPTO:{symbol}:COINBASE",
        symbol=symbol,
        asset_class=AssetClass.CRYPTO,
        base_currency=base,
        quote_currency=quote,
        exchange="coinbase_exchange",
        venue="coinbase_exchange",
        provider_ids={COINBASE_PROVIDER: product_id},
        status=status,
        description=str(product.get("display_name") or symbol),
    )


def _parse_candle_row(row: Any, *, instrument: InstrumentId, timeframe: str, request_time: datetime) -> Candle:
    # Coinbase Exchange candle format: [time, low, high, open, close, volume]
    if not isinstance(row, (list, tuple)) or len(row) < 6:
        raise ProviderError("coinbase candle row invalid", kind=ProviderErrorKind.INVALID_RESPONSE, provider=COINBASE_PROVIDER, retryable=False)
    ts = _utc_from_unix_seconds(row[0])
    low = _decimal_str(row[1], name="low")
    high = _decimal_str(row[2], name="high")
    open_ = _decimal_str(row[3], name="open")
    close = _decimal_str(row[4], name="close")
    volume = _decimal_str(row[5], name="volume")
    gran = TIMEFRAME_TO_GRANULARITY[timeframe]
    open_time = ts
    close_time = ts + timedelta(seconds=gran)
    prov = DataProvenance(
        source=COINBASE_PROVIDER,
        provider_generated_at=ts,
        received_at=request_time,
        validated_at=request_time,
        validation_passed=True,
        quality_flags=(DataQualityFlag.OK,),
    )
    try:
        return Candle(
            instrument_id=instrument.canonical_id,
            timeframe=timeframe,
            open_time=open_time,
            close_time=close_time,
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            provenance=prov,
            is_complete=True,
        )
    except Exception as e:
        raise ProviderError(f"invalid coinbase candle data: {e}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=COINBASE_PROVIDER, retryable=False) from e


@dataclass
class CoinbaseExchangeAdapter:
    provider_name: str = COINBASE_PROVIDER
    base_url: str = BASE_URL
    timeout_seconds: float = 10.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    circuit_breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    rate_limiter: RateLimiter = field(default_factory=lambda: RateLimiter(rate_per_second=3.0, burst=5))
    _fetch_json: Callable[..., Any] = field(default=get_json, repr=False)

    def _get(self, path: str) -> Any:
        url = self.base_url.rstrip("/") + path
        return call_with_reliability(
            lambda: self._fetch_json(url, provider=self.provider_name, timeout=self.timeout_seconds),
            provider=self.provider_name,
            policy=self.retry_policy,
            circuit=self.circuit_breaker,
            rate_limiter=self.rate_limiter,
        )

    # --- capabilities / health ---
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=self.provider_name,
            supports_instrument_discovery=True,
            supports_historical_candles=True,
            supports_latest_quote=True,
            supports_streaming=False,  # WS pipeline is M4.4
            supported_timeframes=tuple(TIMEFRAME_TO_GRANULARITY.keys()),
            supported_asset_classes=(AssetClass.CRYPTO.value,),
            notes=("Public REST only; no auth; no streaming in M4.2.",),
        )

    def rate_limits(self) -> RateLimitInfo:
        return RateLimitInfo(
            provider=self.provider_name,
            requests_per_minute=600,
            burst_limit=10,
            notes=("Conservative local limiter applied (3 rps / burst 5). Public Exchange limits may vary; verify current Coinbase docs.",),
        )

    def health(self) -> ProviderHealth:
        now = datetime.now(UTC)
        try:
            # lightweight public call (no auth). /products/<id> is stable and small.
            data = self._get("/products/BTC-USD")
            ok = isinstance(data, dict) and data.get("id") == "BTC-USD"
            return ProviderHealth(provider=self.provider_name, healthy=bool(ok), message="ok" if ok else "unexpected product response", checked_at=now)
        except Exception as e:  # noqa: BLE001
            return ProviderHealth(provider=self.provider_name, healthy=False, message=str(e), checked_at=now)

    # --- instrument discovery ---
    def list_instruments(self) -> Iterable[InstrumentId]:
        data = self._get("/products")
        if not isinstance(data, list):
            raise ProviderError("coinbase products response must be list", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False)
        out: list[InstrumentId] = []
        for row in data:
            if not isinstance(row, dict):
                continue
            try:
                inst = canonical_instrument_from_product(row)
            except ProviderError:
                # Ambiguous/non-standard product mappings are rejected explicitly by not exposing as canonical.
                continue
            # Only expose online/non-disabled products as active discoverable instruments.
            if inst.status == InstrumentStatus.ACTIVE:
                out.append(inst)
        return out

    def get_instrument(self, instrument_id: str) -> InstrumentId | None:
        # Accept canonical id or provider product id.
        if instrument_id.startswith("CRYPTO:") and instrument_id.endswith(":COINBASE"):
            # parse symbol from canonical id CRYPTO:BTC/USD:COINBASE
            try:
                _, sym, _ = instrument_id.split(":", 2)
                product_id = sym.replace("/", "-")
            except (ValueError, AttributeError):
                return None
        else:
            product_id = instrument_id
        data = self._get(f"/products/{product_id}")
        if not isinstance(data, dict):
            return None
        try:
            return canonical_instrument_from_product(data)
        except ProviderError:
            return None

    def _resolve_product(self, instrument_id: str) -> InstrumentId:
        inst = self.get_instrument(instrument_id)
        if inst is None:
            raise ProviderError(f"unknown or unsupported coinbase instrument: {instrument_id}", kind=ProviderErrorKind.NOT_FOUND, provider=self.provider_name, retryable=False)
        return inst

    # --- historical candles ---
    def get_historical_candles(self, request: HistoricalCandleRequest) -> Iterable[Candle]:
        if request.timeframe not in TIMEFRAME_TO_GRANULARITY:
            raise ProviderError(
                f"coinbase does not support timeframe {request.timeframe!r}; supported={sorted(TIMEFRAME_TO_GRANULARITY)}",
                kind=ProviderErrorKind.HTTP_4XX,
                provider=self.provider_name,
                retryable=False,
            )
        DEFAULT_TIMEFRAME_REGISTRY.get(request.timeframe)  # validate known
        inst = self._resolve_product(request.instrument_id)
        product_id = inst.provider_ids[self.provider_name]
        gran = TIMEFRAME_TO_GRANULARITY[request.timeframe]
        now = datetime.now(UTC)
        end = ensure_utc(request.end, name="end") if request.end else now
        limit = request.limit if request.limit is not None else 100
        if limit <= 0:
            return []
        start = ensure_utc(request.start, name="start") if request.start else (end - timedelta(seconds=gran * limit))

        # Paginate by windows of MAX_CANDLES_PER_REQUEST.
        windows: list[tuple[datetime, datetime]] = []
        cursor = start
        max_span = timedelta(seconds=gran * MAX_CANDLES_PER_REQUEST)
        while cursor < end:
            win_end = min(end, cursor + max_span)
            windows.append((cursor, win_end))
            cursor = win_end
        if not windows:
            windows = [(start, end)]

        rows: list[Candle] = []
        seen: set[tuple[str, str, datetime]] = set()
        for ws, we in windows:
            path = f"/products/{product_id}/candles?granularity={gran}&start={ws.isoformat().replace('+00:00','Z')}&end={we.isoformat().replace('+00:00','Z')}"
            data = self._get(path)
            if not isinstance(data, list):
                raise ProviderError("coinbase candles response must be list", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False)
            req_time = datetime.now(UTC)
            for row in data:
                candle = _parse_candle_row(row, instrument=inst, timeframe=request.timeframe, request_time=req_time)
                if candle.open_time < start or candle.open_time > end:
                    continue
                ident = candle.identity
                if ident in seen:
                    continue
                seen.add(ident)
                rows.append(candle)
        rows.sort(key=lambda c: c.open_time)
        # enforce limit as most recent N when limit specified
        if request.limit is not None:
            rows = rows[-request.limit:]
        return rows

    # --- MarketAdapter interface: fetch(symbol, timeframe, bars) -> list[Candle] ---
    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        """Return up to ``bars`` candles in ascending time order (MarketAdapter API)."""
        if timeframe not in TIMEFRAME_TO_GRANULARITY:
            raise ProviderError(
                f"coinbase does not support timeframe {timeframe!r}; supported={sorted(TIMEFRAME_TO_GRANULARITY)}",
                kind=ProviderErrorKind.HTTP_4XX,
                provider=self.provider_name,
                retryable=False,
            )
        inst = self.get_instrument(symbol)
        if inst is None:
            raise ProviderError(
                f"unknown or unsupported coinbase instrument: {symbol}",
                kind=ProviderErrorKind.NOT_FOUND,
                provider=self.provider_name,
                retryable=False,
            )
        end = datetime.now(UTC)
        gran = TIMEFRAME_TO_GRANULARITY[timeframe]
        start = end - timedelta(seconds=gran * max(bars, 1))
        request = HistoricalCandleRequest(
            instrument_id=inst.canonical_id,
            timeframe=timeframe,
            start=start,
            end=end,
            limit=bars,
        )
        return list(self.get_historical_candles(request))

    # --- latest quote ---
    def get_latest_quote(self, request: QuoteRequest) -> QuoteTick | None:
        inst = self._resolve_product(request.instrument_id)
        product_id = inst.provider_ids[self.provider_name]
        data = self._get(f"/products/{product_id}/ticker")
        if not isinstance(data, dict):
            raise ProviderError("coinbase ticker response must be object", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False)
        received = datetime.now(UTC)
        bid = _decimal_str(data["bid"], name="bid") if data.get("bid") is not None else None
        ask = _decimal_str(data["ask"], name="ask") if data.get("ask") is not None else None
        last = _decimal_str(data["price"], name="price") if data.get("price") is not None else None
        last_size = _decimal_str(data["size"], name="size") if data.get("size") is not None else None
        ex_ts = None
        if data.get("time"):
            try:
                raw = str(data["time"])
                if raw.endswith("Z"):
                    raw = raw[:-1] + "+00:00"
                ex_ts = ensure_utc(datetime.fromisoformat(raw), name="exchange_timestamp")
            except Exception as e:
                raise ProviderError(f"invalid coinbase ticker time: {data.get('time')!r}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False) from e
        prov = DataProvenance(
            source=self.provider_name,
            provider_generated_at=ex_ts,
            received_at=received,
            validated_at=received,
            validation_passed=True,
            quality_flags=(DataQualityFlag.OK,),
        )
        try:
            return QuoteTick(
                instrument_id=inst.canonical_id,
                bid=bid,
                ask=ask,
                last=last,
                bid_size=None,
                ask_size=None,
                last_size=last_size,
                exchange_timestamp=ex_ts,
                receive_timestamp=received,
                sequence=int(data["trade_id"]) if data.get("trade_id") is not None else None,
                provenance=prov,
            )
        except Exception as e:
            raise ProviderError(f"invalid coinbase ticker data: {e}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=self.provider_name, retryable=False) from e

    def close(self) -> None:
        return None
