"""Coinbase Exchange public WebSocket market-data adapter (M4.4).

Public market-data only. No auth/private channels. No trading.
Uses injected websocket transport for deterministic tests.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from ..events import MarketEvent, MarketEventType
from ..interfaces import ProviderCapabilities, RateLimitInfo
from ..models import DataProvenance, DataQualityFlag, QuoteTick, ensure_utc
from ..streaming import (
    StreamConnectionState,
    StreamHealthTracker,
    StreamingPipeline,
    StreamSubscriptionRequest,
    StreamSubscriptionStatus,
    SubscriptionState,
)

COINBASE_WS_PROVIDER = "coinbase_exchange_ws"
DEFAULT_WS_URL = "wss://ws-feed.exchange.coinbase.com"
SUPPORTED_CHANNELS = {"ticker", "heartbeat"}


class WebSocketLike(Protocol):
    async def send(self, message: str) -> Any: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> Any: ...


WebSocketFactory = Callable[[str], Awaitable[WebSocketLike]]


class CoinbaseWSAdapterError(RuntimeError):
    pass


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_decimal(value: Any, *, name: str) -> Decimal:
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as e:
        raise CoinbaseWSAdapterError(f"invalid decimal for {name}") from e
    if not d.is_finite():
        raise CoinbaseWSAdapterError(f"non-finite decimal for {name}")
    return d


def _parse_ts(value: Any, *, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise CoinbaseWSAdapterError(f"missing/invalid timestamp {name}")
    raw = value.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as e:
        raise CoinbaseWSAdapterError(f"invalid timestamp {name}") from e
    return ensure_utc(dt, name=name)


def _default_ws_factory(url: str) -> Awaitable[WebSocketLike]:
    async def _connect() -> WebSocketLike:
        try:
            import websockets  # type: ignore
        except Exception as e:  # pragma: no cover - depends on optional runtime dep
            raise CoinbaseWSAdapterError(
                "websockets package is required for live Coinbase WS connections; inject ws_factory for tests"
            ) from e
        return await websockets.connect(url, ping_interval=20, ping_timeout=20)

    return _connect()


@dataclass
class CoinbaseWebSocketAdapter:
    provider_name: str = COINBASE_WS_PROVIDER
    url: str = DEFAULT_WS_URL
    ws_factory: WebSocketFactory | None = None
    stale_after_seconds: int = 30
    max_reconnect_attempts: int = 5
    reconnect_base_delay: float = 0.5
    reconnect_max_delay: float = 8.0
    connect_timeout: float = 10.0
    _ws: WebSocketLike | None = None
    _stop_requested: bool = False
    health: StreamHealthTracker = field(init=False)
    _subscriptions: dict[tuple[str, tuple[str, ...]], StreamSubscriptionRequest] = field(default_factory=dict)
    _active_keys: set[tuple[str, tuple[str, ...]]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.health = StreamHealthTracker(provider=self.provider_name, stale_after_seconds=self.stale_after_seconds)
        if self.ws_factory is None:
            self.ws_factory = _default_ws_factory

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=self.provider_name,
            supports_streaming=True,
            supports_latest_quote=False,
            supports_historical_candles=False,
            supports_instrument_discovery=False,
            supported_asset_classes=("crypto",),
            notes=("public websocket ticker+heartbeat; no auth; no trading",),
        )

    def rate_limits(self) -> RateLimitInfo:
        return RateLimitInfo(provider=self.provider_name, notes=("see Coinbase Exchange WS rate limits/best practices",))

    def health_snapshot(self, *, now: datetime | None = None):
        return self.health.snapshot(now=now)

    @property
    def requested_subscriptions(self) -> tuple[StreamSubscriptionRequest, ...]:
        return tuple(self._subscriptions.values())

    async def connect(self) -> None:
        if self._ws is not None:
            raise CoinbaseWSAdapterError("stream already connected; duplicate active connection prevented")
        self.health.mark_state(StreamConnectionState.CONNECTING)
        assert self.ws_factory is not None
        self._ws = await asyncio.wait_for(self.ws_factory(self.url), timeout=self.connect_timeout)
        self.health.mark_state(StreamConnectionState.CONNECTED)

    async def disconnect(self) -> None:
        ws = self._ws
        self._ws = None
        self._active_keys.clear()
        if ws is not None:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001,S110 - best-effort close during shutdown/reconnect
                pass
        self.health.mark_state(StreamConnectionState.DISCONNECTED)

    def _sub_key(self, req: StreamSubscriptionRequest) -> tuple[str, tuple[str, ...]]:
        return (req.channel, tuple(req.product_ids))

    async def subscribe(self, request: StreamSubscriptionRequest) -> None:
        if request.channel not in SUPPORTED_CHANNELS:
            raise CoinbaseWSAdapterError(f"unsupported channel: {request.channel}")
        if not request.product_ids:
            raise CoinbaseWSAdapterError("product_ids required")
        if self._ws is None:
            raise CoinbaseWSAdapterError("not connected")
        key = self._sub_key(request)
        self._subscriptions[key] = request
        status = StreamSubscriptionStatus(request.channel, tuple(request.product_ids), SubscriptionState.REQUESTED, _utc_now(), "subscribe requested")
        self.health.set_subscription(status)
        self.health.mark_state(StreamConnectionState.SUBSCRIBING)
        msg = {"type": "subscribe", "product_ids": list(request.product_ids), "channels": [request.channel]}
        await self._ws.send(json.dumps(msg))

    async def unsubscribe(self, request: StreamSubscriptionRequest) -> None:
        if self._ws is None:
            raise CoinbaseWSAdapterError("not connected")
        key = self._sub_key(request)
        msg = {"type": "unsubscribe", "product_ids": list(request.product_ids), "channels": [request.channel]}
        await self._ws.send(json.dumps(msg))
        self._subscriptions.pop(key, None)
        self._active_keys.discard(key)
        self.health.set_subscription(StreamSubscriptionStatus(request.channel, tuple(request.product_ids), SubscriptionState.CANCELLED, _utc_now(), "unsubscribe requested"))

    async def _restore_subscriptions(self) -> None:
        for req in list(self._subscriptions.values()):
            # re-mark requested and resend
            status = StreamSubscriptionStatus(req.channel, tuple(req.product_ids), SubscriptionState.REQUESTED, _utc_now(), "restoring subscription")
            self.health.set_subscription(status)
            self.health.mark_state(StreamConnectionState.SUBSCRIBING)
            assert self._ws is not None
            msg = {"type": "subscribe", "product_ids": list(req.product_ids), "channels": [req.channel]}
            await self._ws.send(json.dumps(msg))

    def _mark_ack(self, channels: list[dict[str, Any]]) -> None:
        for ch in channels:
            name = ch.get("name")
            product_ids = tuple(ch.get("product_ids") or [])
            if not isinstance(name, str):
                continue
            key = (name, product_ids)
            if key in self._subscriptions:
                self._active_keys.add(key)
                self.health.set_subscription(StreamSubscriptionStatus(name, product_ids, SubscriptionState.ACKNOWLEDGED, _utc_now(), "subscription acknowledged"))
        if self._active_keys:
            self.health.mark_state(StreamConnectionState.SUBSCRIBED)

    def _mark_rejected(self, message: str, *, reason: str) -> None:
        # if we cannot map, mark all requested as rejected
        for req in self._subscriptions.values():
            key = self._sub_key(req)
            if key not in self._active_keys:
                self.health.set_subscription(StreamSubscriptionStatus(req.channel, tuple(req.product_ids), SubscriptionState.REJECTED, _utc_now(), reason))
        self.health.mark_state(StreamConnectionState.DEGRADED, error=f"subscription_rejected:{message[:200]}")

    def normalize_message(self, raw: dict[str, Any], *, received_at: datetime | None = None) -> MarketEvent | None:
        received = ensure_utc(received_at or _utc_now(), name="received_at")
        msg_type = raw.get("type")
        if not isinstance(msg_type, str):
            raise CoinbaseWSAdapterError("message missing type")
        if msg_type == "subscriptions":
            channels = raw.get("channels")
            if not isinstance(channels, list):
                raise CoinbaseWSAdapterError("subscriptions message missing channels")
            norm_channels: list[dict[str, Any]] = []
            for item in channels:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    norm_channels.append({"name": item["name"], "product_ids": tuple(item.get("product_ids") or [])})
                elif isinstance(item, str):
                    # Coinbase sometimes echoes channel names; keep minimal
                    norm_channels.append({"name": item, "product_ids": ()})
            # If product ids omitted, mark any requested channel with same name as acked.
            for nc in norm_channels:
                if not nc["product_ids"]:
                    for req in self._subscriptions.values():
                        if req.channel == nc["name"]:
                            nc["product_ids"] = tuple(req.product_ids)
            self._mark_ack(norm_channels)
            return None
        if msg_type == "error":
            self._mark_rejected(str(raw.get("message") or "error"), reason=str(raw.get("reason") or "error"))
            raise CoinbaseWSAdapterError(f"provider error: {raw.get('message')}")
        if msg_type == "heartbeat":
            # heartbeat: sequence, last_trade_id, product_id, time
            product = raw.get("product_id")
            seq = raw.get("sequence")
            if not isinstance(product, str):
                raise CoinbaseWSAdapterError("heartbeat missing product_id")
            if not isinstance(seq, int):
                # fail closed for sequence semantics when channel provides it
                raise CoinbaseWSAdapterError("heartbeat missing integer sequence")
            ts = _parse_ts(raw.get("time"), name="heartbeat.time")
            evt = MarketEvent(
                event_type=MarketEventType.HEARTBEAT,
                instrument_id=f"{product}@{COINBASE_WS_PROVIDER}",
                provider=self.provider_name,
                received_at=received,
                payload={"product_id": product, "last_trade_id": raw.get("last_trade_id"), "time": raw.get("time")},
                sequence=seq,
                exchange_timestamp=ts,
            )
            self.health.mark_heartbeat(received)
            return evt
        if msg_type == "ticker":
            # ticker fields per docs
            product = raw.get("product_id")
            seq = raw.get("sequence")
            if not isinstance(product, str):
                raise CoinbaseWSAdapterError("ticker missing product_id")
            if not isinstance(seq, int):
                raise CoinbaseWSAdapterError("ticker missing integer sequence")
            price = _parse_decimal(raw.get("price"), name="price")
            best_bid = raw.get("best_bid")
            best_ask = raw.get("best_ask")
            bid = _parse_decimal(best_bid, name="best_bid") if best_bid is not None else None
            ask = _parse_decimal(best_ask, name="best_ask") if best_ask is not None else None
            last_size = raw.get("last_size")
            ts = _parse_ts(raw.get("time"), name="ticker.time") if raw.get("time") is not None else None
            prov = DataProvenance(
                source=self.provider_name,
                provider_generated_at=ts,
                received_at=received,
                validated_at=received,
                validation_passed=True,
                quality_flags=(DataQualityFlag.OK,),
                notes=("normalized from Coinbase WS ticker",),
            )
            quote = QuoteTick(
                instrument_id=f"{product}@{COINBASE_WS_PROVIDER}",
                bid=bid,
                ask=ask,
                last=price,
                bid_size=_parse_decimal(raw.get("best_bid_size"), name="best_bid_size") if raw.get("best_bid_size") is not None else None,
                ask_size=_parse_decimal(raw.get("best_ask_size"), name="best_ask_size") if raw.get("best_ask_size") is not None else None,
                last_size=_parse_decimal(last_size, name="last_size") if last_size is not None else None,
                exchange_timestamp=ts,
                receive_timestamp=received,
                sequence=seq,
                provenance=prov,
            )
            evt = MarketEvent(
                event_type=MarketEventType.QUOTE,
                instrument_id=quote.instrument_id,
                provider=self.provider_name,
                received_at=received,
                payload=quote,
                sequence=seq,
                exchange_timestamp=ts,
            )
            self.health.mark_market_event(received)
            return evt
        # ignore unknown public channel messages safely? No - fail closed as rejected.
        raise CoinbaseWSAdapterError(f"unsupported/unknown message type: {msg_type}")

    async def receive_one(self) -> dict[str, Any]:
        if self._ws is None:
            raise CoinbaseWSAdapterError("not connected")
        raw = await self._ws.recv()
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        try:
            msg = json.loads(text)
        except json.JSONDecodeError as e:
            raise CoinbaseWSAdapterError("malformed JSON message") from e
        if not isinstance(msg, dict):
            raise CoinbaseWSAdapterError("message must be a JSON object")
        self.health.mark_message(_utc_now())
        return msg

    async def run_once(self, pipeline: StreamingPipeline, *, max_messages: int | None = None) -> None:
        """Process messages from current connection until disconnect/stop/max_messages."""
        count = 0
        while not self._stop_requested:
            if max_messages is not None and count >= max_messages:
                return
            try:
                msg = await self.receive_one()
            except CoinbaseWSAdapterError:
                pipeline.stats["rejected_messages"] += 1
                pipeline.health.rejected_message_count = pipeline.stats["rejected_messages"]
                self.health.rejected_message_count = pipeline.stats["rejected_messages"]
                self.health.mark_state(StreamConnectionState.DEGRADED, error="invalid_message")
                count += 1
                continue
            count += 1
            try:
                evt = self.normalize_message(msg)
            except Exception:  # noqa: BLE001
                pipeline.stats["rejected_messages"] += 1
                pipeline.health.rejected_message_count = pipeline.stats["rejected_messages"]
                self.health.rejected_message_count = pipeline.stats["rejected_messages"]
                self.health.mark_state(StreamConnectionState.DEGRADED, error="invalid_message")
                continue
            if evt is None:
                continue
            pipeline.handle_event(evt)

    async def run(self, pipeline: StreamingPipeline, *, max_messages: int | None = None) -> None:
        """Managed loop with reconnect/backoff/subscription restoration."""
        self._stop_requested = False
        attempts = 0
        processed = 0
        while not self._stop_requested:
            try:
                if self._ws is None:
                    self.health.mark_state(StreamConnectionState.CONNECTING if attempts == 0 else StreamConnectionState.RECONNECTING)
                    await self.connect()
                    if self._subscriptions:
                        await self._restore_subscriptions()
                # process until disconnect
                while not self._stop_requested:
                    if max_messages is not None and processed >= max_messages:
                        self.health.mark_state(StreamConnectionState.STOPPING)
                        await self.disconnect()
                        self.health.mark_state(StreamConnectionState.STOPPED)
                        return
                    try:
                        msg = await self.receive_one()
                    except CoinbaseWSAdapterError:
                        pipeline.stats["rejected_messages"] += 1
                        pipeline.health.rejected_message_count = pipeline.stats["rejected_messages"]
                        self.health.rejected_message_count = pipeline.stats["rejected_messages"]
                        self.health.mark_state(StreamConnectionState.DEGRADED, error="invalid_message")

                    except Exception:  # noqa: BLE001 - unexpected error, count and degrade
                        pipeline.stats["rejected_messages"] += 1
                        pipeline.health.rejected_message_count = pipeline.stats["rejected_messages"]
                        self.health.rejected_message_count = pipeline.stats["rejected_messages"]
                        self.health.mark_state(StreamConnectionState.DEGRADED, error="unexpected_normalize_error")
                        processed += 1
                        continue
                    processed += 1
                    try:
                        evt = self.normalize_message(msg)
                    except CoinbaseWSAdapterError:
                        pipeline.stats["rejected_messages"] += 1
                        pipeline.health.rejected_message_count = pipeline.stats["rejected_messages"]
                        self.health.rejected_message_count = pipeline.stats["rejected_messages"]
                        self.health.mark_state(StreamConnectionState.DEGRADED, error="invalid_message")
                        continue
                    if evt is None:
                        continue
                    pipeline.handle_event(evt)
                break
            except asyncio.CancelledError:
                self.health.mark_state(StreamConnectionState.STOPPING)
                await self.disconnect()
                self.health.mark_state(StreamConnectionState.STOPPED)
                raise
            except Exception as e:  # noqa: BLE001
                await self.disconnect()
                attempts += 1
                self.health.reconnect_count += 1
                self.health.consecutive_failures += 1
                self.health.last_error = f"{type(e).__name__}:{e}"
                if self._stop_requested:
                    break
                if attempts > self.max_reconnect_attempts:
                    self.health.mark_state(StreamConnectionState.FAILED, error=self.health.last_error)
                    return
                self.health.mark_state(StreamConnectionState.RECONNECTING, error=self.health.last_error)
                delay = min(self.reconnect_max_delay, self.reconnect_base_delay * (2 ** (attempts - 1)))
                delay = delay + random.uniform(0, delay * 0.1)
                await asyncio.sleep(delay)
        self.health.mark_state(StreamConnectionState.STOPPING)
        await self.disconnect()
        self.health.mark_state(StreamConnectionState.STOPPED)

    async def stop(self) -> None:
        self._stop_requested = True
        await self.disconnect()
