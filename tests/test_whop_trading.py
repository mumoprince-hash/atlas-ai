"""Tests for the Whop trading integration (Current API v1).

All HTTP calls to Whop are intercepted with httpx.MockTransport: no live API
calls and no real money ever move during tests.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from atlas.application import whop_client, whop_routes
from atlas.application.api import app
from atlas.application.whop_client import (
    WhopAccountStore,
    WhopClient,
)


class WhopMock:
    """Records every outbound Whop request and serves queued JSON responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responses: list[tuple[int, Any]] = []

    def queue(self, status: int, body: Any) -> None:
        self.responses.append((status, body))

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = None
        if request.content:
            try:
                body = json.loads(request.content)
            except ValueError:
                body = request.content.decode("utf-8", errors="replace")
        self.requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "path": request.url.path,
                "params": dict(request.url.params),
                "headers": dict(request.headers),
                "body": body,
            }
        )
        if not self.responses:
            raise AssertionError(f"Unexpected Whop request: {request.method} {request.url}")
        status, payload = self.responses.pop(0)
        return httpx.Response(status, json=payload, request=request)

    @property
    def last(self) -> dict[str, Any]:
        return self.requests[-1]


@pytest.fixture()
def whop_mock(monkeypatch: pytest.MonkeyPatch) -> WhopMock:
    mock = WhopMock()
    original = httpx.AsyncClient

    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("transport", None)
        return original(*args, transport=httpx.MockTransport(mock.handler), **kwargs)

    monkeypatch.setattr(whop_client.httpx, "AsyncClient", factory)
    monkeypatch.setenv("WHOP_API_KEY", "test_whop_key")
    monkeypatch.setenv("WHOP_ENVIRONMENT", "production")
    monkeypatch.setenv("WHOP_API_VERSION_DATE", "2026-12-23")
    return mock


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path, whop_mock: WhopMock) -> TestClient:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(whop_routes, "_store", lambda: WhopAccountStore(tmp_path / "whop" / "accounts.db"))
    monkeypatch.setattr(whop_routes, "_client", lambda: WhopClient(base_url="https://api.whop.com/api/v1"))
    return TestClient(app)


@pytest.fixture()
def signed_up(client: TestClient, whop_mock: WhopMock) -> dict[str, Any]:
    whop_mock.queue(201, {"id": "biz_sub_123", "email": "trader@example.com", "title": "Trader", "total_usd": "250.00"})
    whop_mock.queue(200, {"id": "biz_sub_123", "email": "trader@example.com", "title": "Trader", "total_usd": "250.00", "trading": None})
    res = client.post(
        "/whop/signup",
        json={"email": "trader@example.com", "title": "Trader"},
        headers={"X-Whop-Owner": "user_alpha"},
    )
    assert res.status_code == 200, res.text
    whop_mock.requests.clear()
    return res.json()


def test_create_trade_sends_idempotency_key_and_exact_payload(whop_mock: WhopMock) -> None:
    whop_mock.queue(201, {"id": "trad_1", "status": "pending", "account_id": "biz_yhCrVqSIAbqneG"})
    whop = WhopClient(api_key="test_whop_key", base_url="https://api.whop.com/api/v1")
    payload = {
        "type": "order",
        "account_id": "biz_yhCrVqSIAbqneG",
        "instrument_type": "perpetual",
        "market": "BTC",
        "side": "buy",
        "order_type": "market",
        "notional": "100",
        "leverage": 2,
    }
    trade = asyncio.run(whop.create_trade(payload, idempotency_key="d9105228-4a08-46b1-8b91-42fed586d383"))
    assert trade["id"] == "trad_1"
    req = whop_mock.last
    assert req["method"] == "POST"
    assert req["path"] == "/api/v1/trades"
    assert req["headers"]["authorization"] == "Bearer test_whop_key"
    assert req["headers"]["api-version-date"] == "2026-12-23"
    assert req["headers"]["idempotency-key"] == "d9105228-4a08-46b1-8b91-42fed586d383"
    assert req["body"] == payload


def test_signup_creates_subaccount_with_email_and_unique_external_id(client: TestClient, whop_mock: WhopMock) -> None:
    whop_mock.queue(201, {"id": "biz_sub_new", "email": "new@example.com"})
    whop_mock.queue(200, {"id": "biz_sub_new", "email": "new@example.com", "trading": None})
    res = client.post(
        "/whop/signup",
        json={"email": "new@example.com", "title": "New Trader"},
        headers={"X-Whop-Owner": "user_beta"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["created"] is True
    assert res.json()["owner_key"] == "user_beta"
    create = whop_mock.requests[0]
    assert create["path"] == "/api/v1/accounts"
    assert create["body"]["email"] == "new@example.com"
    assert create["body"]["title"] == "New Trader"
    assert create["body"]["external_id"].startswith("atlas_")
    assert create["headers"]["idempotency-key"]
    assert create["headers"]["authorization"] == "Bearer test_whop_key"

    # A second signup reuses the mapped account instead of creating another.
    whop_mock.requests.clear()
    whop_mock.queue(200, {"id": "biz_sub_new", "email": "new@example.com", "trading": None})
    again = client.post("/whop/signup", json={"email": "new@example.com"}, headers={"X-Whop-Owner": "user_beta"})
    assert again.status_code == 200
    assert again.json()["created"] is False
    assert all(r["method"] != "POST" for r in whop_mock.requests)


def test_deposit_uses_mapped_subaccount_and_returns_instructions(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    whop_mock.queue(201, {
        "account_id": "biz_sub_123",
        "amount": "50.00",
        "hosted_url": "https://whop.com/deposit/biz_sub_123/",
        "methods": {"bank": {"currencies": [{"currency": "USD", "deposit_reference": "REF-1"}]}, "crypto": {"chains": []}},
    })
    res = client.post(
        "/whop/deposits",
        json={"amount": 50},
        headers={"X-Whop-Owner": "user_alpha", "Idempotency-Key": "deposit-key-1"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["hosted_url"] == "https://whop.com/deposit/biz_sub_123/"
    assert whop_mock.last["path"] == "/api/v1/deposits"
    assert whop_mock.last["body"] == {"destination": "biz_sub_123", "amount": 50}
    assert whop_mock.last["headers"]["idempotency-key"] == "deposit-key-1"


def test_markets_is_public_and_paginates(client: TestClient, whop_mock: WhopMock) -> None:
    whop_mock.queue(200, {
        "data": [
            {"id": "BTC", "instrument_type": "perpetual", "max_leverage": 40, "size_decimals": 5,
             "price": {"amount": "80155.5", "currency": "usd"}, "change_24h_percentage": None,
             "logo_url": None, "volume_24h": None},
            {"id": "ETH", "instrument_type": "spot", "max_leverage": None, "size_decimals": 4,
             "price": {"amount": "2322.35", "currency": "usd"}, "change_24h_percentage": 1.4,
             "logo_url": None, "volume_24h": {"amount": "100", "currency": "usd"}},
        ],
        "page_info": {"has_next_page": True, "end_cursor": "cur2"},
    })
    res = client.get("/whop/markets?first=20&after=cur1&q=btc")
    assert res.status_code == 200, res.text
    assert [m["id"] for m in res.json()["data"]] == ["BTC"]
    assert res.json()["page_info"]["end_cursor"] == "cur2"
    req = whop_mock.last
    assert req["path"] == "/api/v1/trades/markets"
    assert req["params"]["first"] == "20"
    assert req["params"]["after"] == "cur1"
    assert "authorization" not in req["headers"]


def test_trades_are_scoped_to_own_subaccount_and_idempotent(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    trade = {"id": "trad_1", "account_id": "biz_sub_123", "status": "pending", "type": "order"}
    whop_mock.queue(201, trade)
    headers = {"X-Whop-Owner": "user_alpha", "Idempotency-Key": "order-key-1"}
    body = {
        "type": "order",
        "instrument_type": "perpetual",
        "market": "BTC",
        "side": "buy",
        "order_type": "market",
        "notional": "100",
        "leverage": 2,
    }
    first = client.post("/whop/trades", json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["trade"] == trade
    assert first.json()["idempotency_key"] == "order-key-1"
    sent = whop_mock.last
    assert sent["path"] == "/api/v1/trades"
    assert sent["headers"]["idempotency-key"] == "order-key-1"
    assert sent["body"] == {**body, "account_id": "biz_sub_123"}
    assert "notional" in sent["body"] and "size" not in sent["body"]

    # Retry with same idempotency key replays without calling Whop again.
    whop_mock.requests.clear()
    whop_mock.queue(201, trade)
    replay = client.post("/whop/trades", json=body, headers=headers)
    assert replay.status_code == 200
    assert replay.json()["trade"] == trade
    assert len([r for r in whop_mock.requests if r["path"] == "/api/v1/trades"]) == 1
    # Account check ran locally, no extra GET to Whop on path /api/v1/accounts.
    assert all(r["method"] == "POST" for r in whop_mock.requests)

    # List trades forces account_id from the mapping, ignoring any client value.
    whop_mock.requests.clear()
    whop_mock.queue(200, {"data": [trade], "page_info": {"has_next_page": False}})
    listed = client.get("/whop/trades?first=25&status=open", headers={"X-Whop-Owner": "user_alpha"})
    assert listed.status_code == 200
    assert whop_mock.last["params"]["account_id"] == "biz_sub_123"
    assert whop_mock.last["params"]["first"] == "25"


def test_polling_and_cancel_enforce_account_ownership(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    own = {"id": "trad_own", "account_id": "biz_sub_123", "status": "processing", "order_type": "limit"}
    foreign = {"id": "trad_other", "account_id": "biz_someone_else", "status": "processing"}
    whop_mock.queue(200, foreign)
    assert client.get("/whop/trades/trad_other", headers={"X-Whop-Owner": "user_alpha"}).status_code == 404
    assert whop_mock.last["path"] == "/api/v1/trades/trad_other"

    whop_mock.queue(200, own)
    polled = client.get("/whop/trades/trad_own", headers={"X-Whop-Owner": "user_alpha"})
    assert polled.status_code == 200
    assert polled.json()["status"] == "processing"

    whop_mock.queue(200, own)
    whop_mock.queue(200, {**own, "status": "processing"})
    canceled = client.post(
        "/whop/trades/trad_own/cancel",
        headers={"X-Whop-Owner": "user_alpha", "Idempotency-Key": "cancel-key-1"},
    )
    assert canceled.status_code == 200, canceled.text
    cancel_req = whop_mock.last
    assert cancel_req["path"] == "/api/v1/trades/trad_own/cancel"
    assert cancel_req["method"] == "POST"
    assert cancel_req["headers"]["idempotency-key"] == "cancel-key-1"

    # Terminal trades cannot be canceled.
    whop_mock.queue(200, {**own, "status": "completed"})
    assert client.post("/whop/trades/trad_own/cancel", headers={"X-Whop-Owner": "user_alpha"}).status_code == 409


def test_order_validation_and_error_mapping(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    headers = {"X-Whop-Owner": "user_alpha"}
    bad = client.post("/whop/trades", json={
        "type": "order", "instrument_type": "perpetual", "market": "BTC",
        "side": "buy", "order_type": "market", "notional": "100", "size": "0.001", "leverage": 2,
    }, headers=headers)
    assert bad.status_code == 400
    assert "exactly one" in bad.json()["detail"]

    bad = client.post("/whop/trades", json={
        "type": "order", "instrument_type": "perpetual", "market": "BTC",
        "side": "buy", "order_type": "market", "notional": "100",
    }, headers=headers)
    assert bad.status_code == 400
    assert "leverage" in bad.json()["detail"]

    bad = client.post("/whop/trades", json={
        "type": "order", "instrument_type": "spot", "market": "BTC",
        "side": "buy", "order_type": "limit", "notional": "100",
    }, headers=headers)
    assert bad.status_code == 400
    assert "price" in bad.json()["detail"]

    # Whop error payload surfaces message and code.
    whop_mock.queue(409, {"error": {"type": "conflict", "code": "no_order_resting", "message": "No order resting on book"}})
    err = client.post("/whop/trades", json={
        "type": "order", "instrument_type": "perpetual", "market": "BTC",
        "side": "buy", "order_type": "market", "notional": "100", "leverage": 2,
    }, headers=headers)
    assert err.status_code == 409
    assert "No order resting on book" in err.json()["detail"]
    assert "no_order_resting" in err.json()["detail"]


def test_missing_api_key_returns_503(client: TestClient, signed_up: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHOP_API_KEY", raising=False)
    res = client.post(
        "/whop/trades",
        json={"type": "order", "instrument_type": "perpetual", "market": "BTC",
              "side": "buy", "order_type": "market", "notional": "100", "leverage": 2},
        headers={"X-Whop-Owner": "user_alpha"},
    )
    assert res.status_code == 503
    assert "WHOP_API_KEY" in res.json()["detail"]


def test_external_id_stable_and_within_limit() -> None:
    from atlas.application.whop_client import external_id_for_owner

    a = external_id_for_owner("auth0|user-123")
    assert a == external_id_for_owner("auth0|user-123")
    assert a != external_id_for_owner("auth0|user-124")
    assert len(a) <= 255


# ---------------------------------------------------------------------------
# Platform broker integration (RiskGate + unified Trade Desk routes)
# ---------------------------------------------------------------------------
def _whop_account_with_trading() -> dict[str, Any]:
    return {
        "id": "biz_sub_123",
        "email": "trader@example.com",
        "title": "Trader",
        "trading_account": {
            "id": "cwal_123",
            "provider": "hyperliquid",
            "hyperliquid": {
                "address": "0xabc",
                "websocket_url": "wss://example.test",
                "websocket_subscriptions": [],
                "depositable": "140.00",
                "margin_summary": {
                    "account_value": {"amount": "500.00", "currency": "usd"},
                    "withdrawable": {"amount": "400.00", "currency": "usd"},
                    "total_margin_used": {"amount": "20.00", "currency": "usd"},
                    "total_position_notional": {"amount": "100.00", "currency": "usd"},
                },
                "positions": [
                    {
                        "id": "trdpos_1",
                        "market": "ETH",
                        "side": "long",
                        "size": "0.5",
                        "entry_price": {"amount": "3000.00", "currency": "usd"},
                        "position_value": {"amount": "1500.00", "currency": "usd"},
                        "unrealized_pnl": {"amount": "12.50", "currency": "usd"},
                    }
                ],
            },
            "spot": {"holdings": []},
        },
    }


def test_broker_status_includes_whop_venue(whop_mock: WhopMock) -> None:
    from atlas.broker import broker_status

    status = broker_status()
    assert status["whop_broker"] == "available"
    assert status["whop_environment"] == "production"
    assert any(b["name"] == "whop" and b["available"] for b in status["brokers"])


def test_broker_account_returns_real_equity_and_positions(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    whop_mock.queue(200, _whop_account_with_trading())
    whop_mock.queue(200, {"crypto_swaps": {"markup_pct": 0.5}})
    res = client.get("/elite/broker/account", headers={"X-Whop-Owner": "user_alpha"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["venue"] == "whop"
    assert data["has_account"] is True
    assert data["summary"]["equity"] == 500.0
    assert data["summary"]["withdrawable"] == 400.0
    assert data["summary"]["positions"][0]["symbol"] == "ETH"
    assert data["summary"]["positions"][0]["unrealized_pnl"] == 12.5
    assert data["fees"] == {"crypto_swaps": {"markup_pct": 0.5}}
    assert whop_mock.requests[0]["params"]["include_trading"] == "true"


def test_unified_broker_order_routes_to_whop_with_idempotency_key(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    whop_mock.queue(200, _whop_account_with_trading())
    whop_mock.queue(200, {"data": [{"id": "BTC", "price": {"amount": "100000", "decimals": 0}}]})
    whop_mock.queue(201, {
        "id": "trad_live_1",
        "account_id": "biz_sub_123",
        "status": "pending",
        "market": "BTC",
        "side": "buy",
        "order_type": "market",
        "notional": "50",
        "leverage": 2,
    })
    res = client.post(
        "/elite/broker/orders",
        json={
            "broker": "whop",
            "account_id": "default",
            "symbol": "BTC",
            "market": "BTC",
            "side": "buy",
            "instrument_type": "perpetual",
            "order_type": "market",
            "notional": "50",
            "leverage": 2,
            "idempotency_key": "atlas-trade-123",
        },
        headers={"X-Whop-Owner": "user_alpha"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["submitted"] is True
    assert data["risk_approved"] is True
    assert data["broker"] == "whop"
    assert data["trade"]["id"] == "trad_live_1"
    trade_req = whop_mock.last
    assert trade_req["method"] == "POST"
    assert trade_req["path"] == "/api/v1/trades"
    assert trade_req["headers"]["idempotency-key"] == "atlas-trade-123"
    assert trade_req["body"]["account_id"] == "biz_sub_123"
    assert trade_req["body"]["notional"] == "50"
    assert trade_req["body"]["leverage"] == 2


def test_unified_broker_whop_order_accepts_market_without_symbol(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    """The exact Whop order payload (market only, no symbol) routes cleanly."""
    whop_mock.queue(200, _whop_account_with_trading())
    whop_mock.queue(200, {"data": [{"id": "BTC", "price": {"amount": "100000", "decimals": 0}}]})
    whop_mock.queue(201, {
        "id": "trad_market_only",
        "account_id": "biz_sub_123",
        "status": "pending",
        "market": "BTC",
        "side": "buy",
        "order_type": "market",
        "notional": "50",
        "leverage": 2,
    })
    res = client.post(
        "/elite/broker/orders",
        json={
            "broker": "whop",
            "market": "BTC",
            "side": "buy",
            "instrument_type": "perpetual",
            "order_type": "market",
            "notional": "50",
            "leverage": 2,
        },
        headers={"X-Whop-Owner": "user_alpha"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["submitted"] is True
    assert res.json()["trade"]["id"] == "trad_market_only"
    assert whop_mock.last["body"]["market"] == "BTC"


def test_unified_broker_risk_gate_blocks_whop_order_before_submission(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    whop_mock.queue(200, _whop_account_with_trading())
    whop_mock.queue(200, {"data": [{"id": "BTC", "price": {"amount": "100000", "decimals": 0}}]})
    res = client.post(
        "/elite/broker/orders",
        json={
            "broker": "whop",
            "symbol": "BTC",
            "market": "BTC",
            "side": "buy",
            "instrument_type": "perpetual",
            "order_type": "market",
            "notional": "50000",
            "leverage": 5,
            "reference_price": 100000,
        },
        headers={"X-Whop-Owner": "user_alpha"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["submitted"] is False
    assert res.json()["risk_approved"] is False
    assert all(r["method"] != "POST" or r["path"] != "/api/v1/trades" for r in whop_mock.requests)


def test_unified_broker_orders_list_and_cancel(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock
) -> None:
    whop_mock.queue(200, {
        "data": [{"id": "trad_live_1", "account_id": "biz_sub_123", "status": "processing", "market": "BTC"}]
    })
    listed = client.get("/elite/broker/orders", headers={"X-Whop-Owner": "user_alpha"})
    assert listed.status_code == 200, listed.text
    assert listed.json()["data"][0]["id"] == "trad_live_1"
    assert whop_mock.last["params"]["account_id"] == "biz_sub_123"

    whop_mock.queue(200, {"id": "trad_live_1", "account_id": "biz_sub_123", "status": "processing"})
    whop_mock.queue(200, {"id": "trad_live_1", "account_id": "biz_sub_123", "status": "processing"})
    canceled = client.post(
        "/elite/broker/orders/trad_live_1/cancel",
        headers={"X-Whop-Owner": "user_alpha", "Idempotency-Key": "cancel-live-1"},
    )
    assert canceled.status_code == 200, canceled.text
    assert whop_mock.last["path"] == "/api/v1/trades/trad_live_1/cancel"
    assert whop_mock.last["headers"]["idempotency-key"] == "cancel-live-1"

    whop_mock.queue(200, {"id": "trad_other", "account_id": "biz_someone_else", "status": "processing"})
    assert client.post("/elite/broker/orders/trad_other/cancel", headers={"X-Whop-Owner": "user_alpha"}).status_code == 404


def test_whop_adapter_place_order_sends_required_headers() -> None:
    from atlas.broker.models import BrokerOrderRequest
    from atlas.broker.whop_adapter import WhopBrokerAdapter

    seen: list[dict[str, Any]] = []

    def http_fn(method: str, url: str, body: dict | None, headers: dict) -> tuple[int, dict]:
        seen.append({"method": method, "url": url, "body": body, "headers": headers})
        return 201, {"id": "trad_adapter_1", "status": "pending", "market": "BTC", "side": "buy"}

    adapter = WhopBrokerAdapter(api_key="test_whop_key", base_url="https://api.whop.com/api/v1", http_fn=http_fn)
    assert adapter.available() is True
    order = adapter.place_order(
        BrokerOrderRequest(
            symbol="BTC",
            side="buy",
            order_type="market",
            quantity=0,
            account_id="biz_sub_123",
            market="BTC",
            notional="100",
            leverage=2,
            idempotency_key="adapter-key-1",
        )
    )
    assert order.id == "trad_adapter_1"
    assert seen[0]["headers"]["idempotency-key"] == "adapter-key-1"
    assert seen[0]["headers"]["api-version-date"] == "2026-12-23"
    assert seen[0]["headers"]["authorization"] == "Bearer test_whop_key"
    assert seen[0]["body"]["account_id"] == "biz_sub_123"


def test_account_summary_reads_live_trading_shape_and_wallet_balance() -> None:
    account = {
        "id": "biz_sub_123",
        "email": "trader@example.com",
        "title": "ATLAS Trading",
        "total_usd": "120.00",
        "capabilities": {"crypto_deposit": "active"},
        "required_actions": [{"action": "verify_identity", "status": "required", "title": "Verify identity", "cta": "https://whop.com/verify"}],
        "trading": {
            "id": "cwal_123",
            "provider": "hyperliquid",
            "hyperliquid": {
                "depositable": "100.00",
                "margin_summary": {
                    "account_value": {"amount": "99.50", "currency": "usd"},
                    "withdrawable": {"amount": "90.00", "currency": "usd"},
                    "total_margin_used": {"amount": "9.50", "currency": "usd"},
                    "total_position_notional": {"amount": "19.00", "currency": "usd"},
                },
                "positions": [],
            },
            "spot": {"holdings": []},
        },
    }
    summary = whop_routes.whop_account_summary(account)
    assert summary["equity"] == 99.5
    assert summary["wallet_balance"] == 120.0
    assert summary["withdrawable"] == 90.0
    assert summary["depositable"] == 100.0
    assert summary["trading_provider"] == "hyperliquid"
    assert summary["capabilities"]["crypto_deposit"] == "active"
    assert summary["required_actions"][0]["action"] == "verify_identity"

    # Before any Hyperliquid margin exists, wallet funds count as equity because
    # Whop bridges them from the wallet when an order is placed.
    unfunded_trading = {**account, "total_usd": "50.00", "trading": None}
    assert whop_routes.whop_account_summary(unfunded_trading)["equity"] == 50.0


def test_ai_whop_order_requires_explicit_confirm(
    client: TestClient, signed_up: dict[str, Any]
) -> None:
    res = client.post("/elite/broker/ai-order", json={"confirm": False}, headers={"X-Whop-Owner": "user_alpha"})
    assert res.status_code == 400
    assert "confirm=true" in res.json()["detail"]


def test_ai_whop_order_picks_actionable_idea_and_submits(
    client: TestClient, signed_up: dict[str, Any], whop_mock: WhopMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.markets import recommendations as rec_mod

    monkeypatch.setattr(
        rec_mod,
        "recommend",
        lambda **kwargs: {
            "model": "atlas-test",
            "live": True,
            "generated_at": "2026-12-28T00:00:00Z",
            "recommendations": [
                {
                    "symbol": "BTC",
                    "side": "long",
                    "confidence": 0.82,
                    "levels": {"entry": 90000.0, "stop": 89100.0, "target": 91800.0},
                    "reasons": ["bullish confluence"],
                },
                {
                    "symbol": "NOPE",
                    "side": "short",
                    "confidence": 0.95,
                    "levels": {"entry": 10.0, "stop": 11.0},
                },
            ],
        },
    )
    whop_mock.queue(200, {
        "id": "biz_sub_123",
        "total_usd": "400.00",
        "trading": {
            "id": "cwal_123",
            "provider": "hyperliquid",
            "hyperliquid": {
                "depositable": "0",
                "margin_summary": {"account_value": {"amount": "400.00", "currency": "usd"}},
                "positions": [],
            },
            "spot": {"holdings": []},
        },
    })
    whop_mock.queue(200, {"data": [{"id": "BTC", "instrument_type": "perpetual", "max_leverage": 10}]})
    # submit_whop_broker_order independently re-checks equity before RiskGate.
    whop_mock.queue(200, {
        "id": "biz_sub_123",
        "total_usd": "400.00",
        "trading": {
            "id": "cwal_123",
            "provider": "hyperliquid",
            "hyperliquid": {
                "depositable": "0",
                "margin_summary": {"account_value": {"amount": "400.00", "currency": "usd"}},
                "positions": [],
            },
            "spot": {"holdings": []},
        },
    })
    whop_mock.queue(201, {
        "id": "trad_ai_1",
        "account_id": "biz_sub_123",
        "status": "pending",
        "market": "BTC",
        "side": "buy",
        "order_type": "market",
        "notional": "100.00",
        "leverage": 2,
    })
    res = client.post(
        "/elite/broker/ai-order",
        json={"confirm": True, "notional": 100, "leverage": 2, "idempotency_key": "atlas-ai-1"},
        headers={"X-Whop-Owner": "user_alpha"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["submitted"] is True
    assert data["decision"]["symbol"] == "BTC"
    assert data["decision"]["side"] == "buy"
    assert data["trade"]["id"] == "trad_ai_1"
    assert whop_mock.last["path"] == "/api/v1/trades"
    assert whop_mock.last["headers"]["idempotency-key"] == "atlas-ai-1"
    assert whop_mock.last["body"]["market"] == "BTC"
    assert whop_mock.last["body"]["notional"] == "100.00"


def test_sandbox_order_never_defaults_to_live_whop(monkeypatch):
    """With WHOP_API_KEY configured, demo/sandbox routes must stay on demo venues."""
    from atlas.application import elite_routes
    from atlas.broker import routing
    from atlas.broker.base import BrokerAdapter
    from atlas.broker.models import (
        BrokerBalance,
        BrokerFill,
        BrokerOrder,
        BrokerOrderRequest,
        BrokerOrderStatus,
        BrokerPosition,
    )

    class StubDemoAdapter(BrokerAdapter):
        name = "kraken_demo"
        base_url = "https://api.demo.kraken.com"

        def __init__(self):
            super().__init__()
            self.orders: list[BrokerOrderRequest] = []

        def available(self) -> bool:
            return True

        def _sign(self, method, path, body, timestamp):
            return {}

        def connect(self) -> bool:
            return True

        def get_balances(self) -> list[BrokerBalance]:
            return []

        def get_positions(self) -> list[BrokerPosition]:
            return []

        def get_orders(self) -> list[BrokerOrder]:
            return []

        def get_fills(self) -> list[BrokerFill]:
            return []

        def place_order(self, request: BrokerOrderRequest) -> BrokerOrder:
            self.orders.append(request)
            return BrokerOrder(
                id="demo_order_1",
                symbol=request.symbol,
                side=request.side,
                order_type=request.order_type,
                quantity=request.quantity,
                status=BrokerOrderStatus.PENDING,
            )

        def cancel_order(self, order_id: str) -> bool:
            return True

    demo = StubDemoAdapter()
    whop = routing.WhopBrokerAdapter(api_key="apik_test_only")
    registry = routing.BrokerRegistry([whop, demo])
    assert registry.first_available().name == "whop"
    assert registry.first_available_sandbox().name == "kraken_demo"
    assert registry.status()["sandbox_broker"] == "available"
    assert routing.BrokerRegistry([whop]).status()["sandbox_broker"] == "unconfigured"

    from atlas.application.api import app_state

    app_state.paper_engine.create_account(
        account_id="sandbox_route_test", name="Sandbox Route Test", initial_capital=1000
    )
    monkeypatch.setattr(elite_routes, "default_registry", lambda: registry)
    client = TestClient(app)
    res = client.post(
        "/elite/broker/orders",
        json={
            "account_id": "sandbox_route_test",
            "symbol": "BTC/USD",
            "side": "buy",
            "quantity": 0.01,
            "entry_price": 48258.13,
            "stop_loss_price": 48250.0,
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["submitted"] is True
    assert data["broker"] == "kraken_demo"
    assert len(demo.orders) == 1


def test_broker_account_auto_provisions_and_exposes_readiness(
    client: TestClient, whop_mock: WhopMock
) -> None:
    """A registered user inside ATLAS gets a Whop subaccount on first venue access."""
    whop_mock.queue(201, {"id": "biz_auto_1", "email": "auto@example.com"})
    whop_mock.queue(200, {
        "id": "biz_auto_1",
        "email": "auto@example.com",
        "title": "ATLAS Trader",
        "total_usd": "0",
        "trading": None,
        "required_actions": [
            {
                "action": "verify_identity",
                "status": "required",
                "title": "Verify identity",
                "cta": "https://whop.com/dashboard/biz_auto_1/balance/?verify=true",
            }
        ],
    })
    whop_mock.queue(200, {"subaccount_fee_mode": {"mode": "inherit"}})

    res = client.get(
        "/elite/broker/account",
        headers={
            "X-Whop-Owner": "auto_user_1",
            "X-Whop-Email": "auto@example.com",
            "X-Whop-Title": "ATLAS Trader",
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["has_account"] is True
    assert data["account_id"] == "biz_auto_1"
    assert whop_mock.requests[0]["method"] == "POST"
    assert whop_mock.requests[0]["path"] == "/api/v1/accounts"
    assert whop_mock.requests[0]["body"]["email"] == "auto@example.com"
    assert whop_mock.requests[0]["body"]["title"] == "ATLAS Trader"

    readiness = data["readiness"]
    assert readiness["has_account"] is True
    assert readiness["funded"] is False
    assert readiness["verification_required"] is True
    assert readiness["verification_url"] == "https://whop.com/dashboard/biz_auto_1/balance/?verify=true"
    assert readiness["ready_to_trade"] is False
    assert [step["key"] for step in readiness["steps"]] == ["account", "verify", "fund", "trade"]
    assert readiness["steps"][0]["done"] is True
    assert readiness["steps"][1]["done"] is False


def test_broker_account_provision_error_is_actionable(client: TestClient, whop_mock: WhopMock) -> None:
    res = client.get("/elite/broker/account", headers={"X-Whop-Owner": "auto_no_email"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["has_account"] is False
    assert "email" in (data["provision_error"] or "").lower()
    assert data["readiness"]["has_account"] is False
    assert whop_mock.requests == []

    opaque_403 = whop_routes._whop_error(whop_client.WhopAPIError(403, ""))
    assert opaque_403.status_code == 403
    assert "identity verification" in str(opaque_403.detail).lower()
    assert "crypto_wallet:trade" in str(opaque_403.detail)


def test_broker_funding_auto_provisions_from_email(client: TestClient, whop_mock: WhopMock) -> None:
    whop_mock.queue(201, {"id": "biz_auto_fund"})
    whop_mock.queue(201, {"hosted_url": "https://whop.com/deposit/auto-fund/"})
    res = client.post(
        "/elite/broker/funding",
        json={"amount": 25, "currency": "usd"},
        headers={"X-Whop-Owner": "auto_fund_user", "X-Whop-Email": "funder@example.com"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["hosted_url"] == "https://whop.com/deposit/auto-fund/"
    assert whop_mock.requests[0]["path"] == "/api/v1/accounts"
    deposit = whop_mock.requests[1]
    assert deposit["path"] == "/api/v1/deposits"
    assert deposit["body"]["destination"] == "biz_auto_fund"
    assert deposit["headers"]["idempotency-key"]


def test_broker_order_auto_provisions_and_submits(client: TestClient, whop_mock: WhopMock) -> None:
    whop_mock.queue(201, {"id": "biz_auto_trade"})
    whop_mock.queue(200, {
        "id": "biz_auto_trade",
        "total_usd": "400.00",
        "trading": {
            "id": "cwal_auto",
            "provider": "hyperliquid",
            "hyperliquid": {
                "depositable": "0",
                "margin_summary": {"account_value": {"amount": "400.00", "currency": "usd"}},
                "positions": [],
            },
            "spot": {"holdings": []},
        },
    })
    whop_mock.queue(201, {
        "id": "trad_auto_1",
        "account_id": "biz_auto_trade",
        "status": "pending",
        "market": "BTC",
        "side": "buy",
    })
    res = client.post(
        "/elite/broker/orders",
        json={
            "broker": "whop",
            "symbol": "BTC",
            "market": "BTC",
            "side": "buy",
            "notional": "100",
            "leverage": 2,
            "reference_price": 90000,
            "stop_loss_price": 89100,
            "idempotency_key": "auto-order-1",
        },
        headers={"X-Whop-Owner": "auto_trade_user", "X-Whop-Email": "trader-auto@example.com"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["submitted"] is True
    assert data["account_id"] == "biz_auto_trade"
    assert data["trade"]["id"] == "trad_auto_1"
    trade_req = whop_mock.requests[-1]
    assert trade_req["path"] == "/api/v1/trades"
    assert trade_req["body"]["account_id"] == "biz_auto_trade"
    assert trade_req["headers"]["idempotency-key"] == "auto-order-1"


def test_ensure_whop_mapping_claims_existing_subaccount_for_verified_email(
    tmp_path, monkeypatch
) -> None:
    """A Supabase user with a pre-provisioned Whop subaccount reuses it (no duplicate)."""
    from types import SimpleNamespace

    from atlas.application import auth as auth_mod

    store = WhopAccountStore(tmp_path / "accounts.db")
    existing = store.upsert(
        owner_key="atlas-live-check",
        email="transformafri@gmail.com",
        external_id="atlas_existing",
        account_id="biz_existing123",
        environment="production",
        title="ATLAS Trading",
    )
    assert store.get_by_email("TRANSFORMafri@gmail.com", "production") == existing
    assert store.get_by_email("transformafri@gmail.com", "sandbox") is None

    monkeypatch.setattr(auth_mod, "supabase_auth_enabled", lambda: True)
    monkeypatch.setattr(whop_routes, "supabase_auth_enabled", lambda: True)
    monkeypatch.setattr(whop_routes, "_store", lambda: store)
    monkeypatch.setenv("WHOP_ENVIRONMENT", "production")

    request = SimpleNamespace(headers={})
    user = auth_mod.AuthenticatedUser(
        id="supabase_user_123", email="transformafri@gmail.com", role=None, raw={}
    )
    result = asyncio.run(whop_routes.ensure_whop_mapping(request, user))
    assert result["account_id"] == "biz_existing123"
    assert result["owner_key"] == "supabase_user_123"
    assert result["external_id"] == "atlas_existing"


def test_whop_readiness_ready_to_trade() -> None:
    readiness = whop_routes.whop_readiness({
        "has_account": True,
        "summary": {
            "equity": 125.0,
            "required_actions": [{"action": "verify_identity", "status": "completed", "cta": None}],
        },
    })
    assert readiness["ready_to_trade"] is True
    assert readiness["funded"] is True
    assert readiness["verification_required"] is False
    assert readiness["steps"][0]["done"] is True
    assert readiness["steps"][1]["done"] is True
    assert readiness["steps"][2]["done"] is True
