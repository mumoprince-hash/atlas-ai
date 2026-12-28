"""RiskGate enforcement on sandbox orders (Task 18, AC-14).

- ``sandbox`` mode passes the same numeric gates as paper; paper behavior is
  byte-for-byte unchanged and ``live`` remains rejected.
- ``submit_through_riskgate`` never calls the broker's ``place_order`` when
  RiskGate rejects; on approval it submits and surfaces the broker order (or
  the broker's rejection reason).
- The ``POST /elite/broker/orders`` endpoint honours the same gate and reports
  honest availability.
"""
from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from atlas.application import elite_routes
from atlas.application.api import app
from atlas.broker import (
    BrokerAdapter,
    BrokerError,
    BrokerOrderError,
    BrokerRegistry,
    reset_default_registry,
    submit_through_riskgate,
)
from atlas.broker.models import (
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderStatus,
)
from atlas.models import Side, TradeProposal
from atlas.risk import RiskConfig, RiskGate

KRAKEN_ENV = ("ATLAS_KRAKEN_API_KEY", "ATLAS_KRAKEN_API_SECRET", "ATLAS_KRAKEN_BASE_URL")
COINBASE_ENV = (
    "ATLAS_COINBASE_API_KEY",
    "ATLAS_COINBASE_API_SECRET",
    "ATLAS_COINBASE_PASSPHRASE",
)


@pytest.fixture(autouse=True)
def _reset_broker_registry():
    reset_default_registry()
    yield
    reset_default_registry()


def _proposal(quantity=0.001, entry=100.0, stop=99.0):
    return TradeProposal("BTC/USD", Side.BUY, entry, stop, quantity, "t", datetime.now(UTC))


# ---------------------------------------------------------------------------
# Backward-compat: paper unchanged, live rejected, sandbox added
# ---------------------------------------------------------------------------
def test_paper_approval_reason_unchanged():
    decision = RiskGate(RiskConfig()).evaluate(_proposal(), 10000.0, mode="paper")
    assert decision.approved is True
    assert decision.reason == "Approved for simulation only."


def test_sandbox_mode_approved_within_limits():
    decision = RiskGate(RiskConfig()).evaluate(_proposal(), 10000.0, mode="sandbox")
    assert decision.approved is True
    assert decision.reason == "Approved for sandbox broker."


def test_live_mode_still_rejected_exact_reason():
    decision = RiskGate(RiskConfig()).evaluate(_proposal(), 10000.0, mode="live")
    assert decision.approved is False
    assert decision.reason == "This starter only permits paper trading."


def test_sandbox_rejects_oversized_loss():
    # risk_per_unit = 1.0; qty 100 -> proposed_loss 100 > max_loss 50 (10000 * 0.005)
    proposal = _proposal(quantity=100.0)
    decision = RiskGate(RiskConfig()).evaluate(proposal, 10000.0, mode="sandbox")
    assert decision.approved is False
    assert "exceeds per-trade limit" in decision.reason


# ---------------------------------------------------------------------------
# submit_through_riskgate
# ---------------------------------------------------------------------------
class SpyBroker(BrokerAdapter):
    name = "spy"

    def __init__(self, fail: str | None = None):
        super().__init__()
        self.place_calls = 0
        self._fail = fail  # None | "order" | "error"

    def available(self):
        return True

    @property
    def base_url(self):
        return "https://spy"

    def _sign(self, *a):
        return {}

    def connect(self):
        return True

    def get_balances(self):
        return []

    def get_positions(self):
        return []

    def get_orders(self):
        return []

    def get_fills(self):
        return []

    def place_order(self, request):
        self.place_calls += 1
        if self._fail == "order":
            raise BrokerOrderError("insufficient funds")
        if self._fail == "error":
            raise BrokerError("boom")
        return BrokerOrder(
            id="S1",
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=request.quantity,
            status=BrokerOrderStatus.NEW,
        )

    def cancel_order(self, order_id):
        return True


def test_rejection_does_not_call_broker_place_order():
    broker = SpyBroker()
    proposal = _proposal(quantity=100.0)  # breaches the per-trade loss gate
    result = submit_through_riskgate(
        broker,
        BrokerOrderRequest("BTC/USD", "buy", "market", 100.0),
        proposal,
        RiskGate(RiskConfig()),
        current_equity=10000.0,
    )
    assert result.submitted is False
    assert result.risk_approved is False
    assert broker.place_calls == 0
    assert "exceeds per-trade limit" in result.reason


def test_approval_calls_broker_and_returns_order():
    broker = SpyBroker()
    result = submit_through_riskgate(
        broker,
        BrokerOrderRequest("BTC/USD", "buy", "market", 0.001),
        _proposal(),
        RiskGate(RiskConfig()),
        current_equity=10000.0,
    )
    assert result.submitted is True
    assert result.risk_approved is True
    assert broker.place_calls == 1
    assert result.order is not None
    assert result.order.id == "S1"


def test_broker_rejection_surfaces_after_risk_approved():
    broker = SpyBroker(fail="order")
    result = submit_through_riskgate(
        broker,
        BrokerOrderRequest("BTC/USD", "buy", "market", 0.001),
        _proposal(),
        RiskGate(RiskConfig()),
        current_equity=10000.0,
    )
    assert result.submitted is False
    assert result.risk_approved is True
    assert "broker rejected order" in result.reason
    assert broker.place_calls == 1


# ---------------------------------------------------------------------------
# Task 20: /elite/broker/orders endpoint
# ---------------------------------------------------------------------------
def test_orders_endpoint_rejects_when_no_broker_configured(monkeypatch):
    for var in (*KRAKEN_ENV, *COINBASE_ENV, "WHOP_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    reset_default_registry()
    client = TestClient(app)
    resp = client.post(
        "/elite/broker/orders",
        json={"account_id": "x", "symbol": "BTC/USD", "side": "buy", "quantity": 1.0, "entry_price": 100.0},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["submitted"] is False
    assert data["risk_approved"] is False
    assert "no sandbox broker configured" in data["reason"]


def test_orders_endpoint_risk_gate_blocks_before_broker(monkeypatch):
    # Seed a real paper account on the shared engine for equity lookup.
    from atlas.application.api import app_state

    acct = "broker-rg-endpoint"
    try:
        app_state.paper_engine.get_account(acct)
    except Exception:  # noqa: BLE001
        app_state.paper_engine.create_account(account_id=acct, name="t", initial_capital=10000.0)

    spy = SpyBroker()
    monkeypatch.setattr(elite_routes, "default_registry", lambda *a, **k: BrokerRegistry([spy]))
    client = TestClient(app)
    resp = client.post(
        "/elite/broker/orders",
        json={
            "account_id": acct,
            "symbol": "BTC/USD",
            "side": "buy",
            "quantity": 1000.0,
            "entry_price": 100.0,
            "stop_loss_price": 99.0,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["submitted"] is False
    assert data["risk_approved"] is False
    assert spy.place_calls == 0
