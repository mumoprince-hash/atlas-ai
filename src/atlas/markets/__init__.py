"""Market providers ATLAS can observe."""

from __future__ import annotations

from .base import MarketAdapter
from .coinbase import CoinbaseAdapter
from .kraken import KrakenAdapter
from .yahoo import YahooAdapter


def default_adapters(
    *, timeout: float = 20.0, retries: int = 2
) -> dict[str, MarketAdapter]:
    """Build the production adapter set keyed by provider name."""
    return {
        "yahoo": YahooAdapter(timeout=timeout, retries=retries),
        "coinbase": CoinbaseAdapter(timeout=timeout, retries=retries),
        "kraken": KrakenAdapter(timeout=timeout, retries=retries),
    }


__all__ = [
    "CoinbaseAdapter",
    "KrakenAdapter",
    "MarketAdapter",
    "YahooAdapter",
    "default_adapters",
]
