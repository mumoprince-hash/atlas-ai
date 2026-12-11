"""Transaction-cost model for the backtester.

Costs are expressed in basis points and applied on every simulated fill:

* half the quoted spread is crossed on entry and exit;
* slippage is adverse on entry and exit;
* a fee is charged on the notional of each side.

The defaults are deliberately pessimistic for a research baseline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    fee_bps: float = 1.0
    spread_bps: float = 1.0
    slippage_bps: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (
            ("fee_bps", self.fee_bps),
            ("spread_bps", self.spread_bps),
            ("slippage_bps", self.slippage_bps),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def adverse_bps(self) -> float:
        return self.spread_bps / 2.0 + self.slippage_bps

    @property
    def round_trip_cost_bps(self) -> float:
        """Approximate all-in round-trip cost, before compounding effects."""
        return 2.0 * self.adverse_bps + 2.0 * self.fee_bps

    def buy_fill(self, price: float) -> float:
        """Price paid by a buyer: mid plus half-spread plus slippage."""
        return float(price) * (1.0 + self.adverse_bps / 10_000.0)

    def sell_fill(self, price: float) -> float:
        """Price received by a seller: mid minus half-spread minus slippage."""
        return float(price) * (1.0 - self.adverse_bps / 10_000.0)

    def fee(self, notional: float) -> float:
        return abs(float(notional)) * self.fee_bps / 10_000.0
