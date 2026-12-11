"""Base interface every market-data adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import Candle
from ..timeframes import is_supported


class MarketAdapter(ABC):
    """A provider-specific source of OHLCV candles.

    Adapters know how to talk to one provider. They do not make trading
    decisions, size positions or place orders.
    """

    name: str = "base"

    @abstractmethod
    def supports(self, timeframe: str) -> bool:
        """Return True when this provider can serve the given timeframe."""

    @abstractmethod
    def fetch(self, symbol: str, timeframe: str, bars: int) -> list[Candle]:
        """Return up to ``bars`` candles in ascending time order."""

    def require_timeframe(self, timeframe: str) -> None:
        if not is_supported(timeframe):
            raise ValueError(f"Unknown timeframe {timeframe!r}")
        if not self.supports(timeframe):
            raise ValueError(f"{self.name} does not support timeframe {timeframe!r}")
