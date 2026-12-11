from dataclasses import dataclass
from datetime import UTC, datetime

from .models import TradeProposal


@dataclass
class PaperOrder:
    symbol: str
    side: str
    quantity: float
    reference_price: float
    status: str
    submitted_at: datetime
    note: str


class PaperBroker:
    # Simulated broker. It never connects to an exchange or sends real orders.
    def __init__(self):
        self.orders: list[PaperOrder] = []

    def submit(self, proposal: TradeProposal) -> PaperOrder:
        order = PaperOrder(
            symbol=proposal.symbol,
            side=proposal.side.value,
            quantity=proposal.quantity,
            reference_price=proposal.entry_price,
            status="SIMULATED",
            submitted_at=datetime.now(UTC),
            note="Paper simulation only; no real order was sent.",
        )
        self.orders.append(order)
        return order
