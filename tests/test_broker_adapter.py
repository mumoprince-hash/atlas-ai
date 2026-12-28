"""Tests for the unified broker adapter layer (Tasks 15/16/17, AC-13).

Every provider call is exercised against an injected ``http_fn`` returning
canned REST responses — no live network, no real keys. A missing config
degrades to ``BrokerUnavailable`` rather than crashing.
"""
from __future__ import annotations

import base64
import inspect

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.broker import (
    BrokerAdapter,
    BrokerAuthError,
    BrokerOrderError,
    BrokerRateLimitError,
    BrokerUnavailable,
    CoinbaseConfig,
    CoinbaseSandboxAdapter,
    KrakenConfig,
    KrakenDemoAdapter,
    reset_default_registry,
)
from atlas.broker.models import BrokerOrderRequest, BrokerOrderType

INTERFACE_METHODS = (
    "connect",
    "get_balances",
    "place_order",
    "cancel_order",
    "get_positions",
    "get_orders",
    "get_fills",
)

KRAKEN_ENV = ("ATLAS_KRAKEN_API_KEY", "ATLAS_KRAKEN_API_SECRET", "ATLAS_KRAKEN_BASE_URL")
COINBASE_ENV = (
    "ATLAS_COINBASE_API_KEY",
    "ATLAS_COINBASE_API_SECRET",
    "ATLAS_COINBASE_PASSPHRASE",
    "ATLAS_COINBASE_SANDBOX_BASE_URL",
)

SECRET_B64 = base64.b64encode(b"test-secret").decode()


@pytest.fixture(autouse=True)
def _reset_broker_registry():
    reset_default_registry()
    yield
    reset_default_registry()


class RecHttp:
    """Records calls and returns a canned (status, json) response."""

    def __init__(self, resp):
        self._resp = resp
        self.calls: list[dict] = []

    def __call__(self, method, url, body, headers):
        self.calls.append({"method": method, "url": url, "body": body, "headers": headers})
        if callable(self._resp):
            return self._resp(method, url, body, headers)
        return (200, self._resp)


def _kraken(resp):
    return KrakenDemoAdapter(
        KrakenConfig(api_key="k", api_secret=SECRET_B64), http_fn=RecHttp(resp)
    )


def _coinbase(resp):
    return CoinbaseSandboxAdapter(
        CoinbaseConfig(api_key="k", api_secret=SECRET_B64, passphrase="p"),
        http_fn=RecHttp(resp),
    )


# ---------------------------------------------------------------------------
# Task 15: abstract interface + missing-config degradation
# ---------------------------------------------------------------------------
def test_adapter_interface_defines_seven_methods():
    for cls in (KrakenDemoAdapter, CoinbaseSandboxAdapter):
        assert issubclass(cls, BrokerAdapter)
        assert not inspect.isabstract(cls), f"{cls.__name__} is still abstract"
        for method in INTERFACE_METHODS:
            assert hasattr(cls, method), f"{cls.__name__} missing {method}"


def test_kraken_missing_config_is_unavailable(monkeypatch):
    for var in KRAKEN_ENV:
        monkeypatch.delenv(var, raising=False)
    adapter = KrakenDemoAdapter.from_env()
    assert adapter.available() is False
    with pytest.raises(BrokerUnavailable):
        adapter.get_balances()


def test_coinbase_missing_config_is_unavailable(monkeypatch):
    for var in COINBASE_ENV:
        monkeypatch.delenv(var, raising=False)
    adapter = CoinbaseSandboxAdapter.from_env()
    assert adapter.available() is False
    with pytest.raises(BrokerUnavailable):
        adapter.get_balances()


def test_kraken_config_present_means_available(monkeypatch):
    monkeypatch.setenv("ATLAS_KRAKEN_API_KEY", "k")
    monkeypatch.setenv("ATLAS_KRAKEN_API_SECRET", SECRET_B64)
    adapter = KrakenDemoAdapter.from_env()
    assert adapter.available() is True


# ---------------------------------------------------------------------------
# Task 16: Kraken demo — all 7 methods + error mapping
# ---------------------------------------------------------------------------
def test_kraken_connect_and_balances():
    adapter = _kraken({"error": [], "result": {"ZUSD": "1000.50", "XXBT": "0.25"}})
    assert adapter.connect() is True
    balances = adapter.get_balances()
    assert {b.currency for b in balances} == {"ZUSD", "XXBT"}
    usd = next(b for b in balances if b.currency == "ZUSD")
    assert usd.available == pytest.approx(1000.50)


def test_kraken_get_positions():
    adapter = _kraken(
        {"error": [], "result": {"TX1": {"pair": "XXBTZUSD", "vol": "0.1", "type": "buy", "entry": "50000.0"}}}
    )
    positions = adapter.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "XXBTZUSD"
    assert positions[0].quantity == pytest.approx(0.1)
    assert positions[0].entry_price == pytest.approx(50000.0)


def test_kraken_get_orders():
    adapter = _kraken(
        {
            "error": [],
            "result": {
                "open": {
                    "O1": {
                        "status": "open",
                        "vol": "1.0",
                        "vol_exec": "0.0",
                        "opentm": "123",
                        "descr": {"pair": "XXBTZUSD", "type": "buy", "ordertype": "limit", "price": "50000"},
                    }
                }
            },
        }
    )
    orders = adapter.get_orders()
    assert len(orders) == 1
    assert orders[0].id == "O1"
    assert orders[0].order_type == BrokerOrderType.LIMIT
    assert orders[0].quantity == pytest.approx(1.0)


def test_kraken_get_fills():
    adapter = _kraken(
        {
            "error": [],
            "result": {
                "trades": {
                    "T1": {"ordertxid": "O1", "pair": "XXBTZUSD", "type": "buy", "vol": "0.5", "price": "50001", "fee": "0.25", "time": "123"}
                }
            },
        }
    )
    fills = adapter.get_fills()
    assert len(fills) == 1
    assert fills[0].id == "T1"
    assert fills[0].order_id == "O1"
    assert fills[0].price == pytest.approx(50001.0)


def test_kraken_place_order():
    adapter = _kraken({"error": [], "result": {"txid": ["NEW1"], "descr": {"order": "buy 0.1 limit 50000"}}})
    order = adapter.place_order(
        BrokerOrderRequest(symbol="XXBTZUSD", side="buy", order_type=BrokerOrderType.LIMIT, quantity=0.1, limit_price=50000.0)
    )
    assert order.id == "NEW1"
    assert order.symbol == "XXBTZUSD"


def test_kraken_cancel_order():
    adapter = _kraken({"error": [], "result": {"count": 1}})
    assert adapter.cancel_order("O1") is True


def test_kraken_401_maps_to_auth_error():
    adapter = _kraken(lambda *a: (401, {"message": "invalid key"}))
    with pytest.raises(BrokerAuthError):
        adapter.get_balances()


def test_kraken_429_maps_to_rate_limit():
    adapter = _kraken(lambda *a: (429, {"error": ["rate limited"]}))
    with pytest.raises(BrokerRateLimitError):
        adapter.get_balances()


def test_kraken_order_error_on_200_error_list():
    adapter = _kraken({"error": ["EOrder:Insufficient funds"], "result": {}})
    with pytest.raises(BrokerOrderError):
        adapter.place_order(BrokerOrderRequest(symbol="X", side="buy", order_type="market", quantity=1.0))


def test_kraken_signing_sends_headers():
    seen: list[dict] = []

    def fn(method, url, body, headers):
        seen.append(headers)
        return (200, {"error": [], "result": {}})

    adapter = KrakenDemoAdapter(KrakenConfig(api_key="k", api_secret=SECRET_B64), http_fn=fn)
    adapter.get_balances()
    headers = seen[0]
    assert headers["API-Key"] == "k"
    assert headers.get("API-Sign")
    assert headers["Content-Type"] == "application/x-www-form-urlencoded"


# ---------------------------------------------------------------------------
# Task 17: Coinbase sandbox — all 7 methods + error mapping
# ---------------------------------------------------------------------------
ACCOUNTS = [
    {"currency": "USD", "balance": "1000", "available": "900", "hold": "100"},
    {"currency": "BTC", "balance": "0.5", "available": "0.5", "hold": "0"},
]


def test_coinbase_connect_and_balances():
    adapter = _coinbase(ACCOUNTS)
    assert adapter.connect() is True
    balances = adapter.get_balances()
    assert {b.currency for b in balances} == {"USD", "BTC"}
    btc = next(b for b in balances if b.currency == "BTC")
    assert btc.available == pytest.approx(0.5)


def test_coinbase_positions_from_nonzero_balances():
    adapter = _coinbase(ACCOUNTS)
    positions = adapter.get_positions()
    symbols = {p.symbol for p in positions}
    assert "BTC" in symbols
    assert all(p.quantity > 0 for p in positions)


def test_coinbase_get_orders():
    adapter = _coinbase(
        [{"id": "CB1", "product_id": "BTC-USD", "side": "buy", "type": "limit", "size": "0.1", "filled_size": "0.0", "status": "open", "price": "50000", "created_at": "t"}]
    )
    orders = adapter.get_orders()
    assert len(orders) == 1
    assert orders[0].id == "CB1"
    assert orders[0].order_type == BrokerOrderType.LIMIT


def test_coinbase_get_fills():
    adapter = _coinbase(
        [{"trade_id": "FT1", "order_id": "CB1", "product_id": "BTC-USD", "side": "buy", "size": "0.1", "price": "50001", "fee": "0.5", "created_at": "t"}]
    )
    fills = adapter.get_fills()
    assert len(fills) == 1
    assert fills[0].order_id == "CB1"


def test_coinbase_place_order():
    adapter = _coinbase({"id": "CB2", "status": "pending", "created_at": "t"})
    order = adapter.place_order(BrokerOrderRequest(symbol="BTC-USD", side="buy", order_type="market", quantity=0.1))
    assert order.id == "CB2"


def test_coinbase_cancel_order():
    adapter = _coinbase("CB1")
    assert adapter.cancel_order("CB1") is True


def test_coinbase_401_maps_to_auth_error():
    adapter = _coinbase(lambda *a: (401, {"message": "invalid signature"}))
    with pytest.raises(BrokerAuthError):
        adapter.get_balances()


def test_coinbase_signing_sends_headers():
    seen: list[dict] = []

    def fn(method, url, body, headers):
        seen.append(headers)
        return (200, [])

    adapter = CoinbaseSandboxAdapter(
        CoinbaseConfig(api_key="k", api_secret=SECRET_B64, passphrase="p"), http_fn=fn
    )
    adapter.get_orders()
    headers = seen[0]
    assert headers["CB-ACCESS-KEY"] == "k"
    assert headers["CB-ACCESS-PASSPHRASE"] == "p"
    assert headers.get("CB-ACCESS-SIGN")


# ---------------------------------------------------------------------------
# Task 20: broker status endpoint (honest availability)
# ---------------------------------------------------------------------------
def test_broker_status_endpoint_unconfigured(monkeypatch):
    for var in (*KRAKEN_ENV, *COINBASE_ENV, "WHOP_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    reset_default_registry()
    client = TestClient(app)
    resp = client.get("/elite/broker/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sandbox_broker"] == "unconfigured"
    names = {b["name"] for b in data["brokers"]}
    assert names == {"kraken_demo", "coinbase_sandbox", "whop"}
    assert all(b["available"] is False for b in data["brokers"])


def test_elite_status_backward_compat_broker_unconfigured(monkeypatch):
    for var in (*KRAKEN_ENV, *COINBASE_ENV, "WHOP_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    reset_default_registry()
    client = TestClient(app)
    resp = client.get("/elite/status")
    assert resp.status_code == 200
    assert resp.json()["broker_status"] == "unconfigured"
