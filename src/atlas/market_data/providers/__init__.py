"""Market-data provider infrastructure (M4.2)."""

from .coinbase import CoinbaseExchangeAdapter
from .coinbase_ws import CoinbaseWebSocketAdapter, CoinbaseWSAdapterError
from .registry import ProviderRegistry
from .reliability import (
    CircuitBreaker,
    CircuitState,
    ProviderError,
    ProviderErrorKind,
    RateLimiter,
    RetryPolicy,
    call_with_reliability,
)

__all__ = [
    "CircuitBreaker",
    "CircuitState",
    "CoinbaseExchangeAdapter",
    "CoinbaseWSAdapterError",
    "CoinbaseWebSocketAdapter",
    "ProviderError",
    "ProviderErrorKind",
    "ProviderRegistry",
    "RateLimiter",
    "RetryPolicy",
    "call_with_reliability",
]
