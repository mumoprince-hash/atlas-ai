"""Unified broker adapter layer (G4: demo/sandbox broker trading).

Exposes the abstract adapter, normalized models, common error taxonomy, the two
sandbox implementations (Kraken demo + Coinbase sandbox), the env-driven status
registry, the RiskGate-enforced submission helper, and reconciliation.

Safety invariants:
- A missing config degrades to ``available() == False`` / ``BrokerUnavailable``;
  no integration is ever claimed as "connected" without a verified config contract.
- Every sandbox order passes through ``submit_through_riskgate`` before the
  broker's ``place_order`` is invoked.
"""
from .base import (
    BrokerAdapter,
    BrokerAuthError,
    BrokerError,
    BrokerOrderError,
    BrokerRateLimitError,
    BrokerUnavailable,
)
from .coinbase_sandbox import (
    CoinbaseConfig,
    CoinbaseSandboxAdapter,
    coinbase_config_from_env,
)
from .kraken_demo import (
    KrakenConfig,
    KrakenDemoAdapter,
    kraken_config_from_env,
)
from .models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderStatus,
    BrokerOrderType,
    BrokerPosition,
    BrokerSide,
)
from .reconciliation import (
    Discrepancy,
    ReconciliationReport,
    reconcile_positions,
)
from .routing import (
    BrokerAvailability,
    BrokerRegistry,
    SandboxSubmitResult,
    broker_status,
    default_registry,
    reset_default_registry,
    submit_through_riskgate,
)
from .whop_adapter import WhopBrokerAdapter

__all__ = [
    "BrokerAdapter",
    "BrokerAuthError",
    "BrokerAvailability",
    "BrokerBalance",
    "BrokerError",
    "BrokerFill",
    "BrokerOrder",
    "BrokerOrderError",
    "BrokerOrderRequest",
    "BrokerOrderStatus",
    "BrokerOrderType",
    "BrokerPosition",
    "BrokerRateLimitError",
    "BrokerRegistry",
    "BrokerSide",
    "BrokerUnavailable",
    "CoinbaseConfig",
    "CoinbaseSandboxAdapter",
    "Discrepancy",
    "KrakenConfig",
    "KrakenDemoAdapter",
    "ReconciliationReport",
    "SandboxSubmitResult",
    "WhopBrokerAdapter",
    "broker_status",
    "coinbase_config_from_env",
    "default_registry",
    "kraken_config_from_env",
    "reconcile_positions",
    "reset_default_registry",
    "submit_through_riskgate",
]
