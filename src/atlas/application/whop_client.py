"""Server-side client for the Whop Current API (trading, accounts, deposits).

All calls are made from the backend: WHOP_API_KEY is never sent to the browser.
API reference: https://docs.whop.com/api-reference/
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from atlas.config import read_dotenv

# Load local .env for development without overriding existing process values.
for _candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env"):
    for _k, _v in read_dotenv(_candidate).items():
        os.environ.setdefault(_k, _v)

DEFAULT_API_VERSION_DATE = "2026-12-23"
PRODUCTION_BASE_URL = "https://api.whop.com/api/v1"
SANDBOX_BASE_URL = "https://sandbox-api.whop.com/api/v1"
DEFAULT_PLATFORM_ACCOUNT_ID = "biz_yhCrVqSIAbqneG"

MARKET_PATH = "/trades/markets"
TRADES_PATH = "/trades"


class WhopConfigurationError(RuntimeError):
    """Raised when the Whop integration is not configured correctly."""


class WhopAPIError(RuntimeError):
    """Raised when Whop returns a non-2xx response."""

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str | None = None,
        code: str | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.body = body


def whop_environment() -> str:
    env = os.environ.get("WHOP_ENVIRONMENT", "production").strip().lower()
    return "sandbox" if env == "sandbox" else "production"


def whop_base_url() -> str:
    override = os.environ.get("WHOP_API_BASE_URL", "").strip().rstrip("/")
    if override:
        return override
    return SANDBOX_BASE_URL if whop_environment() == "sandbox" else PRODUCTION_BASE_URL


def whop_api_key() -> str:
    return os.environ.get("WHOP_API_KEY", "").strip()


def whop_api_version_date() -> str:
    return os.environ.get("WHOP_API_VERSION_DATE", DEFAULT_API_VERSION_DATE).strip() or DEFAULT_API_VERSION_DATE


def whop_platform_account_id() -> str:
    return os.environ.get("WHOP_PLATFORM_ACCOUNT_ID", DEFAULT_PLATFORM_ACCOUNT_ID).strip()


def whop_timeout() -> float:
    try:
        return max(1.0, float(os.environ.get("WHOP_HTTP_TIMEOUT", "20")))
    except ValueError:
        return 20.0


def new_idempotency_key() -> str:
    return str(uuid.uuid4())


class WhopClient:
    """Thin async wrapper over the Whop v1 Current API."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self._api_key = api_key
        self._base_url = (base_url or whop_base_url()).rstrip("/")

    @property
    def api_key(self) -> str:
        key = self._api_key if self._api_key is not None else whop_api_key()
        if not key:
            raise WhopConfigurationError(
                "WHOP_API_KEY is not set on the server. Add your Whop Account API key "
                "to the server environment (sandbox or production) to enable trading."
            )
        return key

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self, *, authenticated: bool = True, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Api-Version-Date": whop_api_version_date(),
        }
        if authenticated:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        authenticated: bool = True,
        idempotency_key: str | None = None,
    ) -> Any:
        headers = self._headers(authenticated=authenticated, idempotency_key=idempotency_key)
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        url = f"{self.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=whop_timeout()) as client:
                response = await client.request(
                    method,
                    url,
                    params=clean_params or None,
                    json=json_body,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise WhopAPIError(502, f"Whop request failed: {exc.__class__.__name__}") from exc

        if response.status_code >= 400:
            raise self._error_from_response(response)

        if response.status_code == 204 or not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise WhopAPIError(response.status_code, "Whop returned invalid JSON") from exc

    @staticmethod
    def _error_from_response(response: httpx.Response) -> WhopAPIError:
        try:
            body = response.json()
        except ValueError:
            body = None
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            message = str(err.get("message") or response.text or response.reason_phrase)
            error_type = err.get("type")
            code = err.get("code")
        else:
            message = response.text or response.reason_phrase or "Whop API error"
            error_type = None
            code = None
        return WhopAPIError(response.status_code, message, error_type, code, body)

    # -- Accounts -----------------------------------------------------

    async def create_account(
        self,
        *,
        email: str,
        external_id: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"email": email, "external_id": external_id}
        if title:
            body["title"] = title
        if metadata:
            body["metadata"] = metadata
        return await self._request(
            "POST",
            "/accounts",
            json_body=body,
            idempotency_key=idempotency_key or new_idempotency_key(),
        )

    async def get_account(self, account_id: str, *, include_trading: bool = True) -> dict[str, Any]:
        return await self._request(
            "GET",
            f"/accounts/{account_id}",
            params={"include_trading": "true" if include_trading else None},
        )

    async def get_account_fees(self, account_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/accounts/{account_id}/fees")

    # -- Deposits -----------------------------------------------------

    async def create_deposit(
        self,
        *,
        destination: str,
        amount: float | None = None,
        currency: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"destination": destination}
        if amount is not None:
            body["amount"] = amount
        if currency is not None:
            body["currency"] = currency
        return await self._request(
            "POST",
            "/deposits",
            json_body=body,
            idempotency_key=idempotency_key or new_idempotency_key(),
        )

    # -- Markets ------------------------------------------------------

    async def list_markets(
        self,
        *,
        instrument_type: str | None = None,
        first: int | None = None,
        after: str | None = None,
        last: int | None = None,
        before: str | None = None,
    ) -> dict[str, Any]:
        # This endpoint is public; no API key is needed.
        return await self._request(
            "GET",
            MARKET_PATH,
            params={
                "instrument_type": instrument_type,
                "first": first,
                "after": after,
                "last": last,
                "before": before,
            },
            authenticated=False,
        )

    # -- Trades -------------------------------------------------------

    async def create_trade(
        self,
        body: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """POST /trades. Always sends an Idempotency-Key header."""
        key = idempotency_key or new_idempotency_key()
        return await self._request(
            "POST",
            TRADES_PATH,
            json_body=body,
            idempotency_key=key,
        )

    async def get_trade(self, trade_id: str) -> dict[str, Any]:
        return await self._request("GET", f"{TRADES_PATH}/{trade_id}")

    async def list_trades(
        self,
        *,
        account_id: str,
        status: str | None = None,
        type: str | None = None,
        order: str | None = None,
        direction: str | None = None,
        first: int | None = None,
        after: str | None = None,
        last: int | None = None,
        before: str | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "GET",
            TRADES_PATH,
            params={
                "account_id": account_id,
                "status": status,
                "type": type,
                "order": order,
                "direction": direction,
                "first": first,
                "after": after,
                "last": last,
                "before": before,
            },
        )

    async def cancel_trade(
        self,
        trade_id: str,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"{TRADES_PATH}/{trade_id}/cancel",
            json_body={},
            idempotency_key=idempotency_key or new_idempotency_key(),
        )


def external_id_for_owner(owner_key: str) -> str:
    """Stable, unique external_id for a subaccount (<= 255 chars)."""
    digest = hashlib.sha256(owner_key.encode("utf-8")).hexdigest()[:24]
    return f"atlas_{digest}"


class WhopAccountStore:
    """Durable mapping from an ATLAS user to their Whop subaccount."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS whop_accounts (
                    owner_key TEXT PRIMARY KEY,
                    email TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    def get(self, owner_key: str, environment: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM whop_accounts WHERE owner_key = ?",
                (owner_key,),
            ).fetchone()
        if row is None:
            return None
        data = self._row_to_dict(row)
        # Sandbox and production share no accounts; drop stale mappings on switch.
        if data["environment"] != environment:
            return None
        return data

    def get_by_external_id(self, external_id: str, environment: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM whop_accounts WHERE external_id = ? AND environment = ?",
                (external_id, environment),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_by_email(self, email: str, environment: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM whop_accounts WHERE email = ? AND environment = ?",
                (email.strip().lower(), environment),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def upsert(
        self,
        *,
        owner_key: str,
        email: str,
        external_id: str,
        account_id: str,
        environment: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO whop_accounts
                    (owner_key, email, external_id, account_id, environment, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_key) DO UPDATE SET
                    email = excluded.email,
                    external_id = excluded.external_id,
                    account_id = excluded.account_id,
                    environment = excluded.environment,
                    title = excluded.title,
                    updated_at = excluded.updated_at
                """,
                (owner_key, email, external_id, account_id, environment, title, now, now),
            )
            row = conn.execute(
                "SELECT * FROM whop_accounts WHERE owner_key = ?",
                (owner_key,),
            ).fetchone()
        return self._row_to_dict(row)


def whop_account_store() -> WhopAccountStore:
    data_dir = Path(os.environ.get("ATLAS_DATA_DIR", "data"))
    return WhopAccountStore(data_dir / "whop" / "accounts.db")


def dump_json(value: Any) -> str:
    return json.dumps(value, default=str)
