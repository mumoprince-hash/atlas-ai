"""Small dependency-free HTTP helper for public market-data endpoints.

Keeping this in one place means every adapter shares the same timeout,
retry, proxy and user-agent behaviour, and tests can exercise parsing
without touching the network.

Public market endpoints are frequently picky:

* Yahoo rejects non-browser user agents with HTTP 403.
* Corporate/VPN setups often expose a local system proxy that Python does
  not pick up from the environment alone. On Windows we therefore fall
  back to the registry proxy settings that browsers use.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import (
    ProxyHandler,
    Request,
    build_opener,
    getproxies_environment,
)

try:
    from urllib.request import getproxies_registry  # type: ignore[attr-defined]
except ImportError:  # non-Windows / older builds
    def getproxies_registry() -> dict[str, str]:
        return {}

from .errors import MarketDataError

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def system_proxies() -> dict[str, str]:
    """Return proxy settings from the environment, then the Windows registry.

    Environment variables win, which lets callers override the system proxy.
    Only HTTP/HTTPS proxies are used; ``NO_PROXY`` bypass rules are handled
    by urllib itself.
    """
    proxies: dict[str, str] = {}
    if sys.platform == "win32":
        try:
            registry = getproxies_registry()
        except Exception:  # noqa: BLE001 - registry access is best-effort
            registry = {}
        for key in ("http", "https"):
            value = registry.get(key)
            if value:
                proxies[key] = value

    for key, value in getproxies_environment().items():
        if key in ("http", "https", "all") and value:
            proxies[key] = value
    return proxies


def get_json(
    url: str,
    *,
    timeout: float = 20.0,
    retries: int = 2,
    headers: dict[str, str] | None = None,
) -> Any:
    """Fetch and decode a JSON document, retrying transient failures."""
    request_headers = {**DEFAULT_HEADERS, **(headers or {})}
    opener = build_opener(ProxyHandler(system_proxies()))
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            request = Request(url, headers=request_headers)
            with opener.open(request, timeout=timeout) as response:
                payload = response.read()
            return json.loads(payload)
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            # Client errors other than rate limiting will not fix themselves.
            if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                break
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))

    raise MarketDataError(f"request failed for {url}: {last_error}") from last_error
