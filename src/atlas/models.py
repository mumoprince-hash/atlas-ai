from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Candle:
    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    source: str = "unknown"
    asset_class: str = "unknown"

    def is_valid(self) -> bool:
        values = (self.open, self.high, self.low, self.close, self.volume)
        return (
            all(v >= 0 for v in values)
            and self.high >= max(self.open, self.close, self.low)
            and self.low <= min(self.open, self.close, self.high)
        )


@dataclass(frozen=True)
class Signal:
    symbol: str
    timeframe: str
    side: Side
    confidence: float
    strategy: str
    rationale: str
    created_at: datetime

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class TradeProposal:
    symbol: str
    side: Side
    entry_price: float
    stop_price: float
    quantity: float
    rationale: str
    created_at: datetime

    @property
    def risk_per_unit(self) -> float:
        return abs(self.entry_price - self.stop_price)


def utc_now() -> datetime:
    return datetime.now(UTC)
