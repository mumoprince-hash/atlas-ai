"""Coinbase Exchange sandbox adapter.

Maps the Coinbase Exchange sandbox REST contract (base
``https://api-public.sandbox.exchange.coinbase.com``) onto the unified
:class:`BrokerAdapter` interface. Config is read strictly from env:

- ``ATLAS_COINBASE_API_KEY``
- ``ATLAS_COINBASE_API_SECRET``
- ``ATLAS_COINBASE_PASSPHRASE``
- ``ATLAS_COINBASE_SANDBOX_BASE_URL`` (optional; defaults to the sandbox endpoint)

All three must be present for :meth:`available` to return True; otherwise every
operation raises :class:`BrokerUnavailable`. Fully unit-testable offline via an
injected ``http_fn`` returning canned Coinbase payloads.

Coinbase specifics honoured: requests are JSON, authenticated with
``CB-ACCESS-*`` headers (HMAC-SHA256 over ``timestamp + method + path + body``
using a base64-decoded secret), and the sandbox spot market has no dedicated
positions endpoint — positions are therefore derived honestly from non-zero
account balances (documented, not fabricated).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from typing import Any

from .base import BrokerAdapter, BrokerAuthError, BrokerError, BrokerOrderError, HttpFn
from .models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderStatus,
    BrokerOrderType,
    BrokerPosition,
    BrokerSide,
)

DEFAULT_BASE_URL = "https://api-public.sandbox.exchange.coinbase.com"


@dataclass(frozen=True)
class CoinbaseConfig:
    api_key: str
    api_secret: str
    passphrase: str
    base_url: str = DEFAULT_BASE_URL


def coinbase_config_from_env() -> CoinbaseConfig | None:
    key = os.environ.get("ATLAS_COINBASE_API_KEY", "").strip()
    secret = os.environ.get("ATLAS_COINBASE_API_SECRET", "").strip()
    passphrase = os.environ.get("ATLAS_COINBASE_PASSPHRASE", "").strip()
    if not (key and secret and passphrase):
        return None
    base = os.environ.get("ATLAS_COINBASE_SANDBOX_BASE_URL", "").strip() or DEFAULT_BASE_URL
    return CoinbaseConfig(api_key=key, api_secret=secret, passphrase=passphrase, base_url=base)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


_CB_ORDER_TYPES = {
    "market": BrokerOrderType.MARKET,
    "limit": BrokerOrderType.LIMIT,
    "stop": BrokerOrderType.STOP,
}


def _map_order_type(ordertype: str) -> str:
    return _CB_ORDER_TYPES.get(str(ordertype).lower(), str(ordertype).lower())


class CoinbaseSandboxAdapter(BrokerAdapter):
    name = "coinbase_sandbox"

    def __init__(self, config: CoinbaseConfig | None = None, *, http_fn: HttpFn | None = None) -> None:
        super().__init__(http_fn=http_fn)
        self._config = config

    @classmethod
    def from_env(cls, *, http_fn: HttpFn | None = None) -> "CoinbaseSandboxAdapter":
        return cls(coinbase_config_from_env(), http_fn=http_fn)

    @property
    def base_url(self) -> str:
        return self._config.base_url if self._config else DEFAULT_BASE_URL

    def available(self) -> bool:
        return self._config is not None

    # -- signing ------------------------------------------------------------
    def _sign(self, method: str, path: str, body: dict | None, timestamp: str) -> dict:
        assert self._config is not None  # noqa: S101 - available() guards callers
        body_str = "" if body is None else json.dumps(body, separators=(",", ":"))
        message = f"{timestamp}{method.upper()}{path}{body_str}"
        secret = base64.b64decode(self._config.api_secret)
        signature = hmac.new(secret, message.encode(), hashlib.sha256).digest()
        return {
            "CB-ACCESS-KEY": self._config.api_key,
            "CB-ACCESS-SIGN": base64.b64encode(signature).decode(),
            "CB-ACCESS-TIMESTAMP": timestamp,
            "CB-ACCESS-PASSPHRASE": self._config.passphrase,
            "Content-Type": "application/json",
        }

    def _provider_error(self, data: dict) -> BrokerError | None:
        # Coinbase reports errors on non-2xx (handled by status mapping) but can
        # also return a ``message`` on a 2xx for rejected orders in some flows.
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(message, str) and message:
            return BrokerOrderError(message)
        return None

    # -- interface ----------------------------------------------------------
    def connect(self) -> bool:
        self._request("GET", "/accounts")
        return True

    def get_balances(self) -> list[BrokerBalance]:
        data = self._request("GET", "/accounts")
        rows = data if isinstance(data, list) else []
        balances: list[BrokerBalance] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            balances.append(
                BrokerBalance(
                    currency=str(row.get("currency", "")),
                    available=_f(row.get("available")),
                    reserved=_f(row.get("hold")),
                    raw=row,
                )
            )
        return balances

    def get_positions(self) -> list[BrokerPosition]:
        # Coinbase Exchange sandbox (spot) has no /positions endpoint; a position
        # is represented by a non-zero account balance. Derived honestly.
        data = self._request("GET", "/accounts")
        rows = data if isinstance(data, list) else []
        positions: list[BrokerPosition] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            qty = _f(row.get("balance"))
            if qty == 0:
                continue
            positions.append(
                BrokerPosition(
                    symbol=str(row.get("currency", "")),
                    quantity=qty,
                    side=BrokerSide.BUY,
                    entry_price=None,
                    mark_price=None,
                    raw=row,
                )
            )
        return positions

    def get_orders(self) -> list[BrokerOrder]:
        path = "/orders?status=open,active"
        data = self._request("GET", path)
        rows = data if isinstance(data, list) else []
        orders: list[BrokerOrder] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            orders.append(
                BrokerOrder(
                    id=str(row.get("id", "")),
                    symbol=str(row.get("product_id", "")),
                    side=str(row.get("side", "buy")).lower(),
                    order_type=_map_order_type(row.get("type", "")),
                    quantity=_f(row.get("size")),
                    filled_quantity=_f(row.get("filled_size")),
                    status=str(row.get("status", BrokerOrderStatus.OPEN)),
                    limit_price=_f(row.get("price")) or None,
                    created_at=str(row.get("created_at", "")) or None,
                    raw=row,
                )
            )
        return orders

    def get_fills(self) -> list[BrokerFill]:
        data = self._request("GET", "/fills")
        rows = data if isinstance(data, list) else []
        fills: list[BrokerFill] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            fills.append(
                BrokerFill(
                    id=str(row.get("trade_id", "")),
                    order_id=str(row.get("order_id", "")),
                    symbol=str(row.get("product_id", "")),
                    side=str(row.get("side", "buy")).lower(),
                    quantity=_f(row.get("size")),
                    price=_f(row.get("price")),
                    fee=_f(row.get("fee")) or None,
                    timestamp=str(row.get("created_at", "")) or None,
                    raw=row,
                )
            )
        return fills

    def place_order(self, request: BrokerOrderRequest) -> BrokerOrder:
        body: dict[str, Any] = {
            "type": request.order_type,
            "side": request.side,
            "product_id": request.symbol,
            "size": str(request.quantity),
        }
        if request.limit_price is not None:
            body["price"] = str(request.limit_price)
        if request.stop_price is not None and request.order_type == BrokerOrderType.STOP:
            body["stop"] = "loss"
            body["stop_price"] = str(request.stop_price)
        if request.client_order_id is not None:
            body["client_oid"] = str(request.client_order_id)
        data = self._request("POST", "/orders", body, order=True)
        if not isinstance(data, dict):
            data = {}
        return BrokerOrder(
            id=str(data.get("id", "")),
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=request.quantity,
            status=str(data.get("status", BrokerOrderStatus.PENDING)),
            limit_price=request.limit_price,
            created_at=str(data.get("created_at", "")) or None,
            raw=data,
        )

    def cancel_order(self, order_id: str) -> bool:
        data = self._request("DELETE", f"/orders/{order_id}")
        # Coinbase returns the cancelled order id (str) or a list of ids.
        if isinstance(data, str):
            return data == order_id or bool(data)
        if isinstance(data, list):
            return order_id in [str(x) for x in data]
        return True
