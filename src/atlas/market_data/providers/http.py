"""Dependency-free HTTP JSON client for provider adapters."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ...net import DEFAULT_HEADERS, system_proxies
from .reliability import ProviderError, ProviderErrorKind


def get_json(url: str, *, provider: str, timeout: float = 10.0, headers: dict[str, str] | None = None) -> Any:
    request_headers = {**DEFAULT_HEADERS, "Accept": "application/json", **(headers or {})}
    opener = build_opener(ProxyHandler(system_proxies()))
    request = Request(url, headers=request_headers)
    try:
        with opener.open(request, timeout=timeout) as response:
            payload = response.read()
    except HTTPError as e:
        status = int(e.code)
        kind = ProviderErrorKind.RATE_LIMIT if status == 429 else ProviderErrorKind.NOT_FOUND if status == 404 else ProviderErrorKind.HTTP_5XX if status >= 500 else ProviderErrorKind.HTTP_4XX
        retryable = status in (429, 500, 502, 503, 504)
        raise ProviderError(f"{provider} HTTP {status} for {url}", kind=kind, provider=provider, retryable=retryable, status_code=status) from e
    except (URLError, TimeoutError) as e:
        msg = str(e)
        kind = ProviderErrorKind.TIMEOUT if "timed out" in msg.lower() or isinstance(e, TimeoutError) else ProviderErrorKind.NETWORK
        raise ProviderError(f"{provider} network error for {url}: {e}", kind=kind, provider=provider, retryable=True) from e

    try:
        return json.loads(payload)
    except (ValueError, json.JSONDecodeError) as e:
        raise ProviderError(f"{provider} returned invalid JSON for {url}", kind=ProviderErrorKind.INVALID_RESPONSE, provider=provider, retryable=False) from e
