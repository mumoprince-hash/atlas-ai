"""Local demo broker for offline/simulated sandbox fills.

External demo exchanges (e.g. ``api.demo.kraken.com``) can be unreachable on
restricted networks. This adapter provides a deterministic local fill through
the exact same RiskGate-enforced ``submit_through_riskgate`` path so demo
trading never silently breaks. It never touches a live venue or real money.
"""
from __future__ import annotations

import time
import uuid

from .base import BrokerAdapter
from .models import (
    BrokerBalance,
    BrokerFill,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderStatus,
    BrokerPosition,
)


class LocalDemoBrokerAdapter(BrokerAdapter):
    """Local simulated fill, clearly identified as ``atlas_demo``."""

    name = "atlas_demo"
    base_url = "local://atlas-demo"

    def available(self) -> bool:
        return True

    def _sign(self, method: str, path: str, body: dict | None, timestamp: str) -> dict:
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
        return BrokerOrder(
            id=f"demo_{uuid.uuid4().hex[:12]}",
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=request.quantity,
            status=BrokerOrderStatus.FILLED,
            limit_price=request.limit_price,
            stop_price=request.stop_price,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def cancel_order(self, order_id: str) -> bool:
        return True
