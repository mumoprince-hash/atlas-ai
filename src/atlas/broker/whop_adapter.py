"""Whop broker adapter for the unified ATLAS broker layer.

Whop supplies the platform capabilities ATLAS did not previously have:
subaccounts, deposits, live market discovery, order execution and cancellation.
This adapter maps Whop's Current API onto the existing :class:`BrokerAdapter`
interface so Whop orders flow through the same registry, status reporting and
RiskGate enforcement as every other venue.

Config is read strictly from the server-side env contract (``WHOP_API_KEY``,
``WHOP_ENVIRONMENT``); the secret never leaves the backend. Missing config
degrades to ``available() == False`` and raises :class:`BrokerUnavailable`
rather than claiming a live connection.
"""
from __future__ import annotations

import time
import uuid
from typing import Any
from urllib.parse import quote

from atlas.application.whop_client import (
    WhopConfigurationError,
    whop_api_key,
    whop_api_version_date,
    whop_base_url,
    whop_environment,
    whop_platform_account_id,
)

from .base import (
    BrokerAdapter,
    BrokerAuthError,
    BrokerError,
    BrokerOrderError,
    BrokerUnavailable,
    HttpFn,
)
from .models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderStatus,
    BrokerPosition,
)


class WhopBrokerAdapter(BrokerAdapter):
    """Server-side Whop trading venue."""

    name = "whop"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        account_id: str | None = None,
        http_fn: HttpFn | None = None,
    ) -> None:
        super().__init__(http_fn=http_fn)
        self._api_key = api_key
        self._base_url = (base_url or whop_base_url()).rstrip("/")
        self._account_id = account_id or whop_platform_account_id()

    @classmethod
    def from_env(cls, *, http_fn: HttpFn | None = None) -> WhopBrokerAdapter:
        return cls(http_fn=http_fn)

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def account_id(self) -> str:
        return self._account_id

    @property
    def environment(self) -> str:
        return whop_environment()

    def available(self) -> bool:
        try:
            return bool(self._key())
        except WhopConfigurationError:
            return False

    def _key(self) -> str:
        key = self._api_key if self._api_key is not None else whop_api_key()
        if not key:
            raise WhopConfigurationError("WHOP_API_KEY is not configured on the server")
        return key

    def _sign(
        self,
        method: str,
        path: str,
        body: dict | None,
        timestamp: str,
    ) -> dict:
        return {
            "authorization": f"Bearer {self._key()}",
            "api-version-date": whop_api_version_date(),
        }

    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        order: bool = False,
        idempotency_key: str | None = None,
        authenticated: bool = True,
    ) -> dict:
        if not self.available():
            raise BrokerUnavailable("WHOP_API_KEY is not configured")
        headers = {"content-type": "application/json"}
        if authenticated:
            headers.update(self._sign(method, path, body, str(int(time.time()))))
        if idempotency_key:
            headers["idempotency-key"] = idempotency_key
        url = self.base_url + path
        status, data = self._http(method, url, body, headers)
        return self._handle_response(status, data, order=order)

    @staticmethod
    def _provider_message(data: Any, status: int) -> str:
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str) and err:
                return err
            if data.get("message"):
                return str(data["message"])
        return f"Whop HTTP {status}"

    def _handle_response(self, status: int, data: dict, *, order: bool = False) -> dict:
        if status in (401, 403):
            raise BrokerAuthError(self._provider_message(data, status))
        if status == 404 and "account" in self._provider_message(data, status).lower():
            raise BrokerUnavailable(self._provider_message(data, status))
        if status >= 400:
            if order:
                raise BrokerOrderError(self._provider_message(data, status))
            raise BrokerError(self._provider_message(data, status))
        return data

    # -- normalized interface -----------------------------------------------

    def connect(self) -> bool:
        """Verify credentials against the public markets endpoint (no key required)
        plus an authenticated account read so 'connected' never lies.
        """
        if not self.available():
            return False
        try:
            self._request("GET", f"/accounts/{self.account_id}")
        except BrokerError:
            return False
        return True

    def get_balances(self) -> list[BrokerBalance]:
        payload = self._request("GET", f"/accounts/{self.account_id}")
        balances = payload.get("balances") if isinstance(payload, dict) else None
        if isinstance(balances, dict):
            return [
                BrokerBalance(
                    currency=str(k).upper(),
                    available=float(v.get("available") or 0) if isinstance(v, dict) else float(v or 0),
                    raw=v,
                )
                for k, v in balances.items()
            ]
        if isinstance(balances, list):
            out: list[BrokerBalance] = []
            for item in balances:
                if not isinstance(item, dict):
                    continue
                currency = str(item.get("currency") or "USD").upper()
                try:
                    available = float(item.get("available") or item.get("amount") or 0)
                except (TypeError, ValueError):
                    available = 0.0
                out.append(BrokerBalance(currency=currency, available=available, raw=item))
            return out
        return []

    def get_positions(self) -> list[BrokerPosition]:
        # Whop's trading API exposes orders and fills, not a separate positions feed.
        return []

    @staticmethod
    def _to_broker_order(raw: dict) -> BrokerOrder:
        status = str(raw.get("status") or "pending").lower()
        if status in {"completed", "filled"}:
            norm_status = BrokerOrderStatus.FILLED
        elif status == "cancelled" or status == "canceled":
            norm_status = BrokerOrderStatus.CANCELLED
        elif status in {"failed", "rejected"}:
            norm_status = BrokerOrderStatus.REJECTED
        elif status == "processing":
            norm_status = BrokerOrderStatus.PARTIALLY_FILLED
        else:
            norm_status = BrokerOrderStatus.PENDING
        qty = raw.get("size") or raw.get("notional") or raw.get("amount") or 0
        try:
            quantity = float(qty)
        except (TypeError, ValueError):
            quantity = 0.0
        return BrokerOrder(
            id=str(raw.get("id") or ""),
            symbol=str(raw.get("market") or ""),
            side=str(raw.get("side") or ""),
            order_type=str(raw.get("order_type") or raw.get("type") or "order"),
            quantity=quantity,
            status=norm_status,
            created_at=raw.get("created_at"),
            raw=raw,
        )

    def get_orders(self, account_id: str | None = None) -> list[BrokerOrder]:
        target = account_id or self.account_id
        payload = self._request("GET", f"/trades?account_id={quote(target, safe='')}")
        rows = payload.get("data") or [] if isinstance(payload, dict) else []
        return [self._to_broker_order(item) for item in rows if isinstance(item, dict)]

    def get_fills(self) -> list[BrokerFill]:
        return []

    def place_order(self, request: BrokerOrderRequest) -> BrokerOrder:
        key = request.idempotency_key or str(uuid.uuid4())
        account_id = request.account_id or self.account_id
        body: dict[str, Any] = {
            "type": "order",
            "account_id": account_id,
            "instrument_type": request.instrument_type or "perpetual",
            "market": request.market or request.symbol,
            "order_type": request.order_type,
        }
        if request.side:
            body["side"] = request.side
        if request.notional is not None:
            body["notional"] = str(request.notional)
        elif request.size is not None or request.quantity:
            body["size"] = str(request.size if request.size is not None else request.quantity)
        if request.leverage is not None:
            body["leverage"] = request.leverage
        if request.reduce_only is not None:
            body["reduce_only"] = request.reduce_only
        if request.order_type == "limit" and request.limit_price is not None:
            body["price"] = str(request.limit_price)
        if request.client_order_id:
            body["client_order_id"] = request.client_order_id
        payload = self._request("POST", "/trades", body, order=True, idempotency_key=key)
        return self._to_broker_order(payload if payload.get("id") else payload.get("trade") or payload)

    def cancel_order(self, order_id: str) -> bool:
        self._request(
            "POST",
            f"/trades/{order_id}/cancel",
            {},
            order=True,
            idempotency_key=str(uuid.uuid4()),
        )
        return True
