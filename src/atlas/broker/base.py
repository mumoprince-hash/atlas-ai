"""Abstract broker adapter + common error taxonomy.

Concrete adapters (Kraken demo, Coinbase sandbox) subclass :class:`BrokerAdapter`,
implement provider signing via :meth:`_sign`, and translate each provider's REST
payloads into the normalized models in :mod:`atlas.broker.models`.

Design mirrors :mod:`atlas.intelligence.llm.provider`:

- config is read strictly from an env contract;
- an injectable ``http_fn`` keeps the adapter unit-testable against canned
  provider responses with **no live network**;
- a missing config degrades to ``available() == False`` and raises
  :class:`BrokerUnavailable` on any operation — never crashes, never fabricates
  a "connected" claim.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx

from .models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerPosition,
)

HttpResult = tuple[int, dict]
# (method, url, json_or_form_body_or_None, headers) -> (status_code, parsed_json)
HttpFn = Callable[[str, str, dict | None, dict], HttpResult]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class BrokerError(Exception):
    """Base class for all broker-adapter errors."""


class BrokerUnavailable(BrokerError):
    """The broker is not configured or cannot be reached."""


class BrokerAuthError(BrokerUnavailable):
    """Credentials are present but rejected by the provider (HTTP 401/403)."""


class BrokerRateLimitError(BrokerError):
    """Provider returned a rate-limit response (HTTP 429)."""


class BrokerOrderError(BrokerError):
    """The provider rejected a specific order request."""


def _default_http(
    method: str,
    url: str,
    body: dict | None,
    headers: dict,
    *,
    timeout: float = 15.0,
) -> HttpResult:
    is_form = str(headers.get("Content-Type", "")).startswith("application/x-www-form")
    with httpx.Client(timeout=timeout) as client:
        if is_form:
            response = client.request(method, url, data=body, headers=headers)
        else:
            response = client.request(method, url, json=body, headers=headers)
    try:
        data = response.json()
    except ValueError:
        data = {"_raw": response.text}
    return response.status_code, data


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class BrokerAdapter(ABC):
    """Unified broker adapter interface (7 normalized methods).

    Subclasses must implement :meth:`available`, :meth:`_sign`, :attr:`base_url`,
    and the 7 interface methods. Request plumbing and error mapping are shared.
    """

    #: Human-readable provider name, e.g. ``"kraken_demo"``.
    name: str = "base"

    def __init__(self, *, http_fn: HttpFn | None = None) -> None:
        self._http_fn = http_fn

    # -- config / availability ----------------------------------------------
    @abstractmethod
    def available(self) -> bool:
        """True iff a complete config contract is present (env / local store)."""

    # -- signing ------------------------------------------------------------
    @property
    @abstractmethod
    def base_url(self) -> str:
        """Provider REST base URL (e.g. Kraken demo / Coinbase sandbox)."""

    @abstractmethod
    def _sign(self, method: str, path: str, body: dict | None, timestamp: str) -> dict:
        """Return provider-specific auth headers. Never logs secrets."""

    # -- shared request plumbing -------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        order: bool = False,
    ) -> dict:
        if not self.available():
            raise BrokerUnavailable(f"{self.name} is not configured")
        timestamp = str(int(time.time()))
        url = self.base_url.rstrip("/") + path
        headers = {"Content-Type": "application/json"}
        headers.update(self._sign(method, path, body, timestamp))
        status, data = self._http(method, url, body, headers)
        return self._handle_response(status, data, order=order)

    def _http(self, method: str, url: str, body: dict | None, headers: dict) -> HttpResult:
        if self._http_fn is not None:
            return self._http_fn(method, url, body, headers)
        return _default_http(method, url, body, headers)

    def _handle_response(self, status: int, data: dict, *, order: bool = False) -> dict:
        if status == 401 or status == 403:
            raise BrokerAuthError(self._provider_message(data, status))
        if status == 429:
            raise BrokerRateLimitError(self._provider_message(data, status))
        if status >= 400:
            if order:
                raise BrokerOrderError(self._provider_message(data, status))
            raise BrokerError(self._provider_message(data, status))
        provider_err = self._provider_error(data)
        if provider_err is not None:
            raise provider_err
        return data

    def _provider_error(self, data: dict) -> BrokerError | None:
        """Inspect a 2xx payload for provider-reported errors (e.g. Kraken ``error`` list)."""
        return None

    @staticmethod
    def _provider_message(data: Any, status: int) -> str:
        if isinstance(data, dict):
            for key in ("message", "error", "reason"):
                val = data.get(key)
                if isinstance(val, str) and val:
                    return val
                if isinstance(val, list) and val:
                    return str(val[0])
        return f"HTTP {status}"

    # -- the 7 interface methods -------------------------------------------
    @abstractmethod
    def connect(self) -> bool: ...

    @abstractmethod
    def get_balances(self) -> list[BrokerBalance]: ...

    @abstractmethod
    def get_positions(self) -> list[BrokerPosition]: ...

    @abstractmethod
    def get_orders(self) -> list[BrokerOrder]: ...

    @abstractmethod
    def get_fills(self) -> list[BrokerFill]: ...

    @abstractmethod
    def place_order(self, request: BrokerOrderRequest) -> BrokerOrder: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool: ...

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<{type(self).__name__} name={self.name!r} available={self.available()}>"
