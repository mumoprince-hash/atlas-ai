"""Broker registry, status reporting, and sandbox order routing.

Centralises:

- building the configured broker adapters from the env contract (cached per
  process, with a test reset seam — mirrors
  :func:`atlas.intelligence.llm.provider.default_provider`);
- a :func:`broker_status` payload consumed by ``GET /elite/broker/status`` and
  ``GET /elite/status`` — honest, never claims "connected" without config;
- :func:`submit_through_riskgate` — the Task-18 safety primitive that routes
  every sandbox order through :class:`atlas.risk.RiskGate` **before** the
  broker's ``place_order`` is called. A rejection prevents the broker call and
  records the numeric reason.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from atlas.models import TradeProposal
from atlas.risk import RiskDecision, RiskGate

from .base import (
    BrokerAdapter,
    BrokerError,
    BrokerOrderError,
    BrokerUnavailable,
)
from .coinbase_sandbox import CoinbaseSandboxAdapter
from .kraken_demo import KrakenDemoAdapter
from .models import BrokerOrder, BrokerOrderRequest
from .whop_adapter import WhopBrokerAdapter


@dataclass(frozen=True)
class BrokerAvailability:
    name: str
    available: bool
    reason: str
    base_url: str | None = None


def _describe(adapter: BrokerAdapter) -> BrokerAvailability:
    if adapter.available():
        return BrokerAvailability(name=adapter.name, available=True, reason="configured", base_url=adapter.base_url)
    return BrokerAvailability(
        name=adapter.name,
        available=False,
        reason="not configured (set the provider env contract)",
        base_url=adapter.base_url,
    )


class BrokerRegistry:
    """Holds the configured sandbox brokers; reports honest availability."""

    def __init__(self, adapters: list[BrokerAdapter]) -> None:
        self._adapters = list(adapters)

    @property
    def adapters(self) -> list[BrokerAdapter]:
        return list(self._adapters)

    def get(self, name: str) -> BrokerAdapter | None:
        for adapter in self._adapters:
            if adapter.name == name:
                return adapter
        return None

    def first_available(self) -> BrokerAdapter | None:
        for adapter in self._adapters:
            if adapter.available():
                return adapter
        return None

    def first_available_sandbox(self) -> BrokerAdapter | None:
        """First available demo/sandbox venue; never the live Whop venue."""
        for adapter in self._adapters:
            if adapter.name != "whop" and adapter.available():
                return adapter
        return None

    def any_available(self) -> bool:
        return any(adapter.available() for adapter in self._adapters)

    def status(self) -> dict:
        whop = self.get("whop")
        whop_available = bool(whop and whop.available())
        return {
            "paper_trading": "available",
            "sandbox_broker": "available" if self.first_available_sandbox() else "unconfigured",
            "whop_broker": "available" if whop_available else "unconfigured",
            "whop_environment": whop.environment if whop else None,
            "brokers": [
                {
                    "name": a.name,
                    "available": a.available(),
                    "reason": _describe(a).reason,
                    "base_url": a.base_url,
                }
                for a in self._adapters
            ],
        }


_registry: BrokerRegistry | None = None


def default_registry(*, http_fn: Any = None) -> BrokerRegistry:
    """Build the default registry from env config (cached per process)."""
    global _registry
    if _registry is None:
        _registry = BrokerRegistry(
            [
                WhopBrokerAdapter.from_env(http_fn=http_fn),
                KrakenDemoAdapter.from_env(http_fn=http_fn),
                CoinbaseSandboxAdapter.from_env(http_fn=http_fn),
            ]
        )
    return _registry


def reset_default_registry() -> None:
    """Test seam: drop the cached registry so env changes are picked up."""
    global _registry
    _registry = None


def broker_status() -> dict:
    return default_registry().status()


# ---------------------------------------------------------------------------
# Live-trading gate: demo (paper) by default; Kraken only behind explicit flags.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RoutingDecision:
    route: str            # "paper" | "kraken"
    live_enabled: bool
    broker_requested: str | None
    reason: str


def decide_order_routing(*, live_broker_override: str | None = None) -> RoutingDecision:
    """Decide whether an order goes to the paper engine or a live broker.

    Default deployment routes everything to ``paper``. A live Kraken order is
    only permitted when ALL of the following are set (env or override):

    - ``ATLAS_LIVE_ENABLED=1``
    - ``ATLAS_LIVE_BROKER=kraken`` (or the caller passes ``live_broker_override="kraken"``)

    RiskGate approval is still applied downstream by ``submit_through_riskgate``;
    this gate only chooses the venue. No real order is placed unless this
    returns ``route == "kraken"``.
    """
    import os

    live_enabled = os.environ.get("ATLAS_LIVE_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"}
    broker = (live_broker_override or os.environ.get("ATLAS_LIVE_BROKER", "")).strip().lower() or None

    if not live_enabled:
        return RoutingDecision("paper", False, broker, "live trading disabled (ATLAS_LIVE_ENABLED not set)")
    if broker != "kraken":
        return RoutingDecision("paper", True, broker, "live enabled but broker not kraken; routing to paper")
    return RoutingDecision("kraken", True, broker, "live kraken route authorized by flags")


# ---------------------------------------------------------------------------
# Task 18: RiskGate-enforced sandbox submission
# ---------------------------------------------------------------------------
@dataclass
class SandboxSubmitResult:
    submitted: bool
    reason: str
    risk_approved: bool
    max_allowed_loss: float
    broker: str | None = None
    order: BrokerOrder | None = None
    risk_reason: str | None = None


def submit_through_riskgate(
    broker: BrokerAdapter,
    request: BrokerOrderRequest,
    proposal: TradeProposal,
    risk_gate: RiskGate,
    current_equity: float,
    *,
    realized_daily_pnl: float = 0.0,
) -> SandboxSubmitResult:
    """Route a sandbox order through RiskGate before touching the broker.

    ``broker.place_order`` is called **only** when RiskGate approves. Rejection
    records the numeric reason and never reaches the broker.
    """
    decision = risk_gate.evaluate(
        proposal,
        current_equity=current_equity,
        realized_daily_pnl=realized_daily_pnl,
        mode="sandbox",
    )
    if not isinstance(decision, RiskDecision):
        return SandboxSubmitResult(
            submitted=False,
            reason="risk gate returned no decision",
            risk_approved=False,
            max_allowed_loss=0.0,
            broker=broker.name,
        )
    if not decision.approved:
        return SandboxSubmitResult(
            submitted=False,
            reason=decision.reason,
            risk_approved=False,
            max_allowed_loss=decision.max_allowed_loss,
            broker=broker.name,
            risk_reason=decision.reason,
        )
    try:
        order = broker.place_order(request)
    except BrokerUnavailable as exc:
        return SandboxSubmitResult(
            submitted=False, reason=str(exc), risk_approved=True,
            max_allowed_loss=decision.max_allowed_loss, broker=broker.name,
        )
    except BrokerOrderError as exc:
        return SandboxSubmitResult(
            submitted=False, reason=f"broker rejected order: {exc}", risk_approved=True,
            max_allowed_loss=decision.max_allowed_loss, broker=broker.name,
        )
    except BrokerError as exc:
        return SandboxSubmitResult(
            submitted=False, reason=f"broker error: {exc}", risk_approved=True,
            max_allowed_loss=decision.max_allowed_loss, broker=broker.name,
        )
    return SandboxSubmitResult(
        submitted=True,
        reason=decision.reason,
        risk_approved=True,
        max_allowed_loss=decision.max_allowed_loss,
        broker=broker.name,
        order=order,
    )
