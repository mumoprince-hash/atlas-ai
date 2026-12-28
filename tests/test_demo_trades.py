"""Regression tests for demo/paper order paths."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
from fastapi.testclient import TestClient

from atlas.application import elite_routes
from atlas.application.api import app, app_state
from atlas.broker import routing
from atlas.broker.base import BrokerAdapter
from atlas.broker.models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerPosition,
)
from atlas.models import Candle


def test_paper_order_validates_yahoo_instruments(monkeypatch):
    """Paper orders on Yahoo-backed symbols (EUR/USD, AAPL, ...) must work."""
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    candles = [
        Candle(
            symbol="EUR/USD",
            timeframe="1h",
            timestamp=now - timedelta(hours=60 - i),
            open=1.068,
            high=1.069,
            low=1.067,
            close=1.0681,
            volume=100.0,
            source="yahoo",
        )
        for i in range(60)
    ]
    assert "yahoo" in app_state.market_data.adapters
    monkeypatch.setattr(app_state.market_data.adapters["yahoo"], "fetch", lambda *a, **kw: candles)

    app_state.paper_engine.create_account(
        account_id="yahoo_paper_test", name="Yahoo Paper Test", initial_capital=1000
    )
    client = TestClient(app)
    res = client.post(
        "/executions",
        json={
            "account_id": "yahoo_paper_test",
            "symbol": "EUR/USD",
            "side": "buy",
            "quantity": 100,
            "reference_price": 1.0681,
            "stop_loss_price": 1.067,
            "rationale": "demo test",
        },
    )
    assert res.status_code == 200, res.text
    assert res.json()["status"] == "ORDER_FILLED"
    assert res.json()["risk_approved"] is True


def test_sandbox_transport_error_falls_back_to_local_demo(monkeypatch):
    """An unreachable external demo broker still yields an honest local fill."""

    class UnreachableDemo(BrokerAdapter):
        name = "kraken_demo"
        base_url = "https://api.demo.kraken.com"

        def available(self) -> bool:
            return True

        def _sign(self, method, path, body, timestamp):
            return {}

        def connect(self) -> bool:
            return False

        def get_balances(self) -> list[BrokerBalance]:
            return []

        def get_positions(self) -> list[BrokerPosition]:
            return []

        def get_orders(self) -> list[BrokerOrder]:
            return []

        def get_fills(self) -> list[BrokerFill]:
            return []

        def place_order(self, request: BrokerOrderRequest) -> BrokerOrder:
            raise httpx.ConnectTimeout("demo endpoint unreachable")

        def cancel_order(self, order_id: str) -> bool:
            return True

    app_state.paper_engine.create_account(
        account_id="demo_fallback_test", name="Demo Fallback Test", initial_capital=1000
    )
    registry = routing.BrokerRegistry([
        routing.WhopBrokerAdapter(api_key="apik_test_only"),
        UnreachableDemo(),
    ])
    monkeypatch.setattr(elite_routes, "default_registry", lambda: registry)

    client = TestClient(app)
    res = client.post(
        "/elite/broker/orders",
        json={
            "account_id": "demo_fallback_test",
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
    assert data["risk_approved"] is True
    assert data["broker"] == "atlas_demo"
    assert data["fallback_broker"] == "atlas_demo"
    assert data["order"]["status"] == "filled"
    assert "kraken_demo unreachable" in data["reason"]
