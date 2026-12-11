"""Reliability primitives for market-data providers (M4.2).

Includes timeout/retry policy, exponential backoff, simple rate limiter,
and circuit breaker. No silent failures.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeVar


class ProviderErrorKind(str, Enum):
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    NETWORK = "network"
    HTTP_4XX = "http_4xx"
    HTTP_5XX = "http_5xx"
    INVALID_RESPONSE = "invalid_response"
    NOT_FOUND = "not_found"
    CIRCUIT_OPEN = "circuit_open"
    UNKNOWN = "unknown"


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, kind: ProviderErrorKind, provider: str, retryable: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    backoff_base_seconds: float = 0.25
    backoff_max_seconds: float = 4.0
    jitter_seconds: float = 0.1

    def delay_for(self, attempt: int) -> float:
        # attempt is 1-based for the failed attempt
        raw = min(self.backoff_max_seconds, self.backoff_base_seconds * (2 ** max(0, attempt - 1)))
        return raw + random.uniform(0, self.jitter_seconds)


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_timeout_seconds: float = 30.0
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)

    @property
    def state(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and time.monotonic() - self._opened_at >= self.recovery_timeout_seconds
        ):
            self._state = CircuitState.HALF_OPEN
        return self._state

    def allow(self) -> bool:
        return self.state != CircuitState.OPEN

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self._failures += 1
        if self._state == CircuitState.HALF_OPEN or self._failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()


@dataclass
class RateLimiter:
    """Simple token-bucket limiter (single-process)."""

    rate_per_second: float = 5.0
    burst: int = 5
    _tokens: float = field(init=False)
    _last: float = field(default_factory=time.monotonic, init=False)

    def __post_init__(self) -> None:
        self._tokens = float(self.burst)

    def acquire(self) -> float:
        """Consume one token; return sleep seconds needed (0 if immediate)."""
        now = time.monotonic()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(float(self.burst), self._tokens + elapsed * self.rate_per_second)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return 0.0
        needed = (1.0 - self._tokens) / max(self.rate_per_second, 0.001)
        self._tokens = 0.0
        self._last = now + needed
        return needed


T = TypeVar("T")


def call_with_reliability(
    fn: Callable[[], T],
    *,
    provider: str,
    policy: RetryPolicy,
    circuit: CircuitBreaker,
    rate_limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = time.sleep,
    is_retryable: Callable[[Exception], bool] | None = None,
) -> T:
    if not circuit.allow():
        raise ProviderError(f"{provider} circuit breaker is open", kind=ProviderErrorKind.CIRCUIT_OPEN, provider=provider, retryable=True)

    last_exc: Exception | None = None
    for attempt in range(1, policy.max_attempts + 1):
        if rate_limiter is not None:
            wait = rate_limiter.acquire()
            if wait > 0:
                sleep(wait)
        try:
            result = fn()
            circuit.record_success()
            return result
        except ProviderError as e:
            last_exc = e
            retryable = e.retryable if is_retryable is None else is_retryable(e)
            circuit.record_failure()
            if (not retryable) or attempt >= policy.max_attempts:
                raise
            sleep(policy.delay_for(attempt))
        except Exception as e:
            last_exc = e
            retryable = False if is_retryable is None else is_retryable(e)
            circuit.record_failure()
            if (not retryable) or attempt >= policy.max_attempts:
                if isinstance(e, ProviderError):
                    raise
                raise ProviderError(str(e), kind=ProviderErrorKind.UNKNOWN, provider=provider, retryable=retryable) from e
            sleep(policy.delay_for(attempt))

    assert last_exc is not None
    raise ProviderError(str(last_exc), kind=ProviderErrorKind.UNKNOWN, provider=provider, retryable=False) from last_exc
