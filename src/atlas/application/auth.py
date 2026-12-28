"""Supabase-backed authentication for the ATLAS API.

When SUPABASE_URL and SUPABASE_ANON_KEY (or VITE_ variants) are configured,
protected endpoints require a valid Supabase access token (Bearer token).
When not configured, auth is disabled to keep local/test workflows working.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest
from urllib.request import urlopen

from fastapi import Header, HTTPException
from starlette.requests import HTTPConnection


@dataclass(frozen=True)
class AuthenticatedUser:
    id: str
    email: str | None
    role: str | None
    raw: dict[str, Any]


def _supabase_url() -> str:
    return (os.environ.get("SUPABASE_URL") or os.environ.get("VITE_SUPABASE_URL") or "").strip().rstrip("/")


def _supabase_anon_key() -> str:
    return (
        os.environ.get("SUPABASE_ANON_KEY")
        or os.environ.get("SUPABASE_PUBLISHABLE_KEY")
        or os.environ.get("VITE_SUPABASE_ANON_KEY")
        or ""
    ).strip()


def supabase_auth_enabled() -> bool:
    if os.environ.get("ATLAS_AUTH_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
        return False
    # Keep existing test suites working when a local .env contains Supabase creds.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return bool(_supabase_url() and _supabase_anon_key())


PUBLIC_PATHS = {
    "/", "/health", "/docs", "/openapi.json", "/redoc", "/favicon.ico",
    # Whop market discovery and API status are public before signup.
    "/whop/config", "/whop/markets",
}


async def get_current_user(
    request: HTTPConnection,
    authorization: str | None = Header(default=None),
) -> AuthenticatedUser | None:
    """FastAPI dependency that validates the current Supabase user.

    - If Supabase is not configured, returns None (auth disabled).
    - If configured, requires a valid Bearer access token for protected routes.
    """
    # WebSocket auth is handled separately; do not block WS handshake here.
    if request.scope.get("type") == "websocket":
        return None
    if not supabase_auth_enabled():
        return None

    path = request.url.path
    if (
        path in PUBLIC_PATHS or path.startswith(("/health/", "/ws", "/assets/"))
    ):
        return None

    # Allow common static asset extensions served from root.
    last_seg = path.rsplit("/", 1)[-1]
    if "." in last_seg:
        return None

    # Allow SPA/frontend navigations so login/app pages can load.
    # API calls from the frontend use JSON/fetch and do not accept text/html.
    # Sensitive endpoints still require auth even for browser navigations.
    accept = (request.headers.get("accept") or "").lower()
    sensitive = path.startswith("/market/kraken")
    if "text/html" in accept and not sensitive:
        return None

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing bearer token")

    url = f"{_supabase_url()}/auth/v1/user"
    req = UrlRequest(
        url,
        headers={
            "apikey": _supabase_anon_key(),
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        },
        method="GET",
    )

    try:
        with urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8")
            payload = json.loads(body)
    except HTTPError as exc:
        detail = "Invalid or expired session"
        try:
            raw = exc.read().decode("utf-8")
            data = json.loads(raw)
            if isinstance(data, dict):
                msg = data.get("msg") or data.get("message") or data.get("error_description")
                if isinstance(msg, str) and msg:
                    detail = msg
        except Exception:
            pass
        if exc.code in (401, 403):
            raise HTTPException(status_code=401, detail=detail) from exc
        raise HTTPException(status_code=503, detail="Auth service unavailable") from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=503, detail=f"Auth service unavailable: {exc.__class__.__name__}") from exc

    if not isinstance(payload, dict) or not payload.get("id"):
        raise HTTPException(status_code=401, detail="Invalid auth response")

    return AuthenticatedUser(
        id=str(payload["id"]),
        email=payload.get("email"),
        role=payload.get("role"),
        raw=payload,
    )
