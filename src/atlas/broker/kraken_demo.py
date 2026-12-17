"""Kraken demo sandbox adapter.

Maps the Kraken REST contract (demo base ``https://api.demo.kraken.com``) onto
the unified :class:`BrokerAdapter` interface. Config is read strictly from env:

- ``ATLAS_KRAKEN_API_KEY``
- ``ATLAS_KRAKEN_API_SECRET``
- ``ATLAS_KRAKEN_BASE_URL`` (optional; defaults to the demo endpoint)

Both must be present for :meth:`available` to return True; otherwise every
operation raises :class:`BrokerUnavailable`. The adapter is fully unit-testable
offline by injecting an ``http_fn`` that returns canned Kraken payloads.

Kraken specifics honoured here (so no false "works with Kraken" claims are
made): API requests are form-encoded, signed with HMAC-SHA512 over
``path + sha256(nonce + postdata)`` using a base64-decoded secret, and provider
errors are reported on a 200 via the ``error`` list.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

from .base import BrokerAdapter, BrokerAuthError, BrokerError, BrokerOrderError, HttpFn
from .models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderStatus,
    BrokerOrderType,
    BrokerPosition,
)

DEFAULT_BASE_URL = "https://api.demo.kraken.com"


@dataclass(frozen=True)
class KrakenConfig:
    api_key: str
    api_secret: str
    base_url: str = DEFAULT_BASE_URL


def kraken_config_from_env() -> KrakenConfig | None:
    key = os.environ.get("ATLAS_KRAKEN_API_KEY", "").strip()
    secret = os.environ.get("ATLAS_KRAKEN_API_SECRET", "").strip()
    if not (key and secret):
        return None
    base = os.environ.get("ATLAS_KRAKEN_BASE_URL", "").strip() or DEFAULT_BASE_URL
    return KrakenConfig(api_key=key, api_secret=secret, base_url=base)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# Kraken ordertype vocabulary -> our normalized order type.
_KRAKEN_ORDER_TYPES = {
    "market": BrokerOrderType.MARKET,
    "limit": BrokerOrderType.LIMIT,
    "stop-loss": BrokerOrderType.STOP,
    "stop": BrokerOrderType.STOP,
    "take-profit": BrokerOrderType.STOP,
}


def _map_order_type(ordertype: str) -> str:
    return _KRAKEN_ORDER_TYPES.get(str(ordertype).lower(), str(ordertype).lower())


class KrakenDemoAdapter(BrokerAdapter):
    name = "kraken_demo"

    def __init__(self, config: KrakenConfig | None = None, *, http_fn: HttpFn | None = None) -> None:
        super().__init__(http_fn=http_fn)
        self._config = config

    @classmethod
    def from_env(cls, *, http_fn: HttpFn | None = None) -> "KrakenDemoAdapter":
        return cls(kraken_config_from_env(), http_fn=http_fn)

    @property
    def base_url(self) -> str:
        return self._config.base_url if self._config else DEFAULT_BASE_URL

    def available(self) -> bool:
        return self._config is not None

    # -- signing ------------------------------------------------------------
    def _sign(self, method: str, path: str, body: dict | None, timestamp: str) -> dict:
        assert self._config is not None  # noqa: S101 - available() guards callers
        # Kraken nonce must be a unique increasing integer; epoch milliseconds.
        nonce = str(int(time.time() * 1000))
        postdata = urlencode(body or {})
        encoded = (nonce + postdata).encode()
        message = path.encode() + hashlib.sha256(encoded).digest()
        secret = base64.b64decode(self._config.api_secret)
        signature = hmac.new(secret, message, hashlib.sha512).digest()
        return {
            "API-Key": self._config.api_key,
            "API-Sign": base64.b64encode(signature).decode(),
            "Content-Type": "application/x-www-form-urlencoded",
        }

    def _provider_error(self, data: dict) -> BrokerError | None:
        errors = data.get("error")
        if not isinstance(errors, list) or not errors:
            return None
        first = str(errors[0])
        if "Invalid key" in first or "Invalid signature" in first or "EGeneral:Permission" in first:
            return BrokerAuthError(first)
        if first.startswith("EOrder:") or first.startswith("EGeneral:Invalid arguments"):
            return BrokerOrderError(first)
        return BrokerError(first)

    # -- interface ----------------------------------------------------------
    def connect(self) -> bool:
        # Lightest authenticated call proves the credentials are accepted.
        self._request("POST", "/0/private/Balance", {})
        return True

    def get_balances(self) -> list[BrokerBalance]:
        data = self._request("POST", "/0/private/Balance", {})
        result = data.get("result", {}) or {}
        return [
            BrokerBalance(currency=asset, available=_f(amount))
            for asset, amount in result.items()
        ]

    def get_positions(self) -> list[BrokerPosition]:
        data = self._request("POST", "/0/private/OpenPositions", {})
        result = data.get("result", {}) or {}
        positions: list[BrokerPosition] = []
        for txid, pos in result.items():
            if not isinstance(pos, dict):
                continue
            positions.append(
                BrokerPosition(
                    symbol=str(pos.get("pair", txid)),
                    quantity=_f(pos.get("vol")),
                    side=str(pos.get("type", "buy")).lower(),
                    entry_price=_f(pos.get("entry")) or None,
                    unrealized_pnl=_f(pos.get("unrealized")) or None,
                    raw=pos,
                )
            )
        return positions

    def get_orders(self) -> list[BrokerOrder]:
        data = self._request("POST", "/0/private/OpenOrders", {})
        result = data.get("result", {}) or {}
        open_orders = result.get("open", {}) or {}
        orders: list[BrokerOrder] = []
        for txid, o in open_orders.items():
            if not isinstance(o, dict):
                continue
            descr = o.get("descr", {}) or {}
            orders.append(
                BrokerOrder(
                    id=str(txid),
                    symbol=str(descr.get("pair", "")),
                    side=str(descr.get("type", "buy")).lower(),
                    order_type=_map_order_type(descr.get("ordertype", "")),
                    quantity=_f(o.get("vol")),
                    filled_quantity=_f(o.get("vol_exec")),
                    status=str(o.get("status", BrokerOrderStatus.OPEN)),
                    limit_price=_f(descr.get("price")) or None,
                    created_at=str(o.get("opentm", "")) or None,
                    raw=o,
                )
            )
        return orders

    def get_fills(self) -> list[BrokerFill]:
        data = self._request("POST", "/0/private/TradesHistory", {})
        result = data.get("result", {}) or {}
        trades = result.get("trades", {}) or {}
        fills: list[BrokerFill] = []
        for trade_id, t in trades.items():
            if not isinstance(t, dict):
                continue
            fills.append(
                BrokerFill(
                    id=str(trade_id),
                    order_id=str(t.get("ordertxid", "")),
                    symbol=str(t.get("pair", "")),
                    side=str(t.get("type", "buy")).lower(),
                    quantity=_f(t.get("vol")),
                    price=_f(t.get("price")),
                    fee=_f(t.get("fee")) or None,
                    fee_currency=str(t.get("pair", ""))[:3] or None,
                    timestamp=str(t.get("time", "")) or None,
                    raw=t,
                )
            )
        return fills

    def place_order(self, request: BrokerOrderRequest) -> BrokerOrder:
        ordertype = {
            BrokerOrderType.MARKET: "market",
            BrokerOrderType.LIMIT: "limit",
            BrokerOrderType.STOP: "stop-loss",
        }.get(request.order_type, request.order_type)
        body: dict[str, Any] = {
            "pair": request.symbol,
            "type": request.side,
            "ordertype": ordertype,
            "volume": str(request.quantity),
        }
        if request.limit_price is not None:
            body["price"] = str(request.limit_price)
        if request.stop_price is not None and request.order_type == BrokerOrderType.STOP:
            body["price"] = str(request.stop_price)
        if request.client_order_id is not None:
            body["userref"] = str(request.client_order_id)
        data = self._request("POST", "/0/private/AddOrder", body, order=True)
        result = data.get("result", {}) or {}
        txids = result.get("txid") or []
        order_id = str(txids[0]) if txids else ""
        return BrokerOrder(
            id=order_id,
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=request.quantity,
            status=BrokerOrderStatus.NEW,
            limit_price=request.limit_price,
            raw=result,
        )

    def cancel_order(self, order_id: str) -> bool:
        data = self._request("POST", "/0/private/CancelOrder", {"txid": order_id})
        result = data.get("result", {}) or {}
        return _f(result.get("count", 0)) > 0 or result.get("cancel_time") is not None
