"""Provider resilience layer for ATLAS market data.

Implements retry management, circuit breaker, and health monitoring
for market data providers. Paper trading only.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from enum import Enum
from typing import Any


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"       # Normal operation, requests pass through
    OPEN = "open"          # Circuit open, requests rejected
    HALF_OPEN = "half_open"  # Controlled recovery probes allowed


class RetryResult(Enum):
    """Retry outcome."""
    SUCCESS = "success"
    PERMANENT_FAILURE = "permanent_failure"
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"
    CIRCUIT_OPEN = "circuit_open"


class ProviderHealth:
    """Health tracking for a market data provider."""

    def __init__(self, provider_id: str, name: str = ""):
        self.provider_id = provider_id
        self.name = name
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.timeout_requests = 0
        self.rate_limit_requests = 0
        self.last_successful: datetime | None = None
        self.last_failure: datetime | None = None
        self.last_request: datetime | None = None
        self.consecutive_failures = 0
        self.max_consecutive_failures = 0
        self.circuit_state = CircuitState.CLOSED
        self.circuit_open_time: datetime | None = None
        self.consecutive_successes = 0
        self.total_requests_for_circuit = 0

    def record_success(self):
        self.total_requests += 1
        self.successful_requests += 1
        self.last_successful = datetime.now(UTC)
        self.consecutive_failures = 0
        self.consecutive_successes += 1
        self.total_requests_for_circuit += 1

        # If circuit was half-open, success closes it
        if self.circuit_state == CircuitState.HALF_OPEN:
            self.circuit_state = CircuitState.CLOSED
            self.circuit_open_time = None
        # If circuit was open, success transitions to half-open
        elif self.circuit_state == CircuitState.OPEN:
            self.circuit_state = CircuitState.HALF_OPEN
            self.circuit_open_time = datetime.now(UTC)
            self.consecutive_failures = 0

    def record_failure(self, is_timeout: bool = False, is_rate_limit: bool = False):
        self.total_requests += 1
        self.failed_requests += 1
        self.last_failure = datetime.now(UTC)
        self.consecutive_failures += 1
        self.max_consecutive_failures = max(self.max_consecutive_failures, self.consecutive_failures)
        self.consecutive_successes = 0
        self.total_requests_for_circuit += 1

        if is_timeout:
            self.timeout_requests += 1
        if is_rate_limit:
            self.rate_limit_requests += 1

    def record_timeout(self):
        self.record_failure(is_timeout=True)

    def record_rate_limit(self):
        self.record_failure(is_rate_limit=True)

    def should_retry(self) -> bool:
        """Check if a retry is allowed based on circuit state."""
        if self.circuit_state == CircuitState.OPEN:
            # Check if enough time has passed for half-open
            if self.circuit_open_time:
                age = (datetime.now(UTC) - self.circuit_open_time).total_seconds()
                if age >= 30:  # 30 second cool-down
                    self.circuit_state = CircuitState.HALF_OPEN
                    self.consecutive_failures = 0
            return False  # Always reject while fully open (except probe logic)
        return True  # CLOSED and HALF_OPEN allow retries

    def record_retry_attempt(self, success: bool):
        """Record a retry attempt result."""
        if success:
            self.record_success()
        else:
            self.record_failure()

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "name": self.name,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "timeout_requests": self.timeout_requests,
            "rate_limit_requests": self.rate_limit_requests,
            "last_successful": self.last_successful.isoformat() if self.last_successful else None,
            "last_failure": self.last_failure.isoformat() if self.last_failure else None,
            "last_request": self.last_request.isoformat() if self.last_request else None,
            "consecutive_failures": self.consecutive_failures,
            "max_consecutive_failures": self.max_consecutive_failures,
            "circuit_state": self.circuit_state.value,
            "circuit_open_time": self.circuit_open_time.isoformat() if self.circuit_open_time else None,
            "consecutive_successes": self.consecutive_successes,
        }


class RetryConfig:
    """Configuration for retry behavior."""

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 10.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retryable_exceptions: tuple[type, ...] = (ConnectionError, OSError, TimeoutError),
        non_retryable: tuple[type, ...] = (ValueError,),
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retryable_exceptions = retryable_exceptions
        self.non_retryable = non_retryable

    def calculate_delay(self, attempt: int) -> float:
        """Calculate delay for given retry attempt using exponential backoff."""
        delay = min(self.base_delay * (self.exponential_base ** (attempt - 1)), self.max_delay)
        if self.jitter:
            # Add ±25% jitter to prevent retry storms
            jitter_factor = random.uniform(0.75, 1.25)
            delay *= jitter_factor
        return round(delay, 4)


class CircuitBreaker:
    """Circuit breaker for provider resilience.

    Manages CLOSED -> OPEN -> HALF_OPEN -> CLOSED transitions.
    """

    def __init__(
        self,
        health: ProviderHealth,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 3,
    ):
        self.health = health
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.calls_in_half_open = 0

    def call_allowed(self) -> bool:
        """Check if a request is allowed through the circuit."""
        if self.health.circuit_state == CircuitState.CLOSED:
            return True
        elif self.health.circuit_state == CircuitState.OPEN:
            return False
        elif self.health.circuit_state == CircuitState.HALF_OPEN:
            return self.calls_in_half_open < self.half_open_max_calls
        return False

    def record_success(self):
        """Record a successful call through the circuit."""
        self.health.record_success()
        self.calls_in_half_open = 0
        if self.should_open_circuit():
            # Open the circuit
            self.health.circuit_state = CircuitState.OPEN
            self.health.circuit_open_time = datetime.now(UTC)
        elif self.health.circuit_state == CircuitState.HALF_OPEN:
            # Success in half-open closes the circuit
            self.health.circuit_state = CircuitState.CLOSED
            self.health.circuit_open_time = None

    def record_failure(self):
        """Record a failed call through the circuit."""
        self.health.record_failure()
        self.calls_in_half_open = 0
        if self.should_open_circuit():
            # Open the circuit
            self.health.circuit_state = CircuitState.OPEN
            self.health.circuit_open_time = datetime.now(UTC)
        elif self.health.circuit_state == CircuitState.HALF_OPEN:
            # Re-open the circuit
            self.health.circuit_state = CircuitState.OPEN
            self.health.circuit_open_time = datetime.now(UTC)
            # Re-open the circuit
            self.health.circuit_state = CircuitState.OPEN
            self.health.circuit_open_time = datetime.now(UTC)

    def should_open_circuit(self) -> bool:
        """Check if circuit should be opened based on consecutive failures."""
        return (self.health.circuit_state == CircuitState.CLOSED and
                self.health.consecutive_failures >= self.failure_threshold)

    def state(self) -> str:
        return self.health.circuit_state.value


class RetryManager:
    """Manages retry logic with exponential backoff and circuit breaker."""

    def __init__(
        self,
        retry_config: RetryConfig,
        circuit_breaker: CircuitBreaker | None = None,
    ):
        self.retry_config = retry_config
        self.circuit_breaker = circuit_breaker

    def execute(self, fn: Callable, *args, **kwargs) -> RetryResult:
        """Execute a function with retry logic.

        Returns a RetryResult indicating the outcome.
        """

        for attempt in range(1, self.retry_config.max_retries + 1):
            # Check circuit breaker
            if self.circuit_breaker is not None and not self.circuit_breaker.call_allowed():
                    return RetryResult.CIRCUIT_OPEN

            try:
                fn(*args, **kwargs)
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_success()
                return RetryResult.SUCCESS
            except self.retry_config.non_retryable:
                # Non-retryable exception, stop immediately
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_failure()
                return RetryResult.PERMANENT_FAILURE
            except self.retry_config.retryable_exceptions:
                # Record failure and retry
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_failure()

                # Don't sleep on the last attempt
                if attempt < self.retry_config.max_retries:
                    delay = self.retry_config.calculate_delay(attempt)
                    time.sleep(delay)
            except Exception:  # noqa: BLE001
                # Unknown exception - try to classify it
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_failure()
                if attempt < self.retry_config.max_retries:
                    delay = self.retry_config.calculate_delay(attempt)
                    time.sleep(delay)

        # Exhausted retries
        if self.circuit_breaker is not None:
            self.circuit_breaker.record_failure()
        return RetryResult.MAX_RETRIES_EXCEEDED

    def execute_with_circuit_check(self, fn: Callable, *args, **kwargs) -> tuple[Any, RetryResult]:
        """Execute a function, returning (result, retry_result).

        Useful when you want the actual result even on retry exhaustion.
        """

        for attempt in range(1, self.retry_config.max_retries + 1):
            if self.circuit_breaker is not None and not self.circuit_breaker.call_allowed():
                return (None, RetryResult.CIRCUIT_OPEN)

            try:
                result = fn(*args, **kwargs)
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_success()
                return (result, RetryResult.SUCCESS)
            except self.retry_config.non_retryable:
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_failure()
                return (None, RetryResult.PERMANENT_FAILURE)
            except self.retry_config.retryable_exceptions:
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_failure()

                if attempt < self.retry_config.max_retries:
                    delay = self.retry_config.calculate_delay(attempt)
                    time.sleep(delay)
            except Exception:  # noqa: BLE001
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_failure()
                if attempt < self.retry_config.max_retries:
                    delay = self.retry_config.calculate_delay(attempt)
                    time.sleep(delay)

        if self.circuit_breaker is not None:
            self.circuit_breaker.record_failure()
        return (None, RetryResult.MAX_RETRIES_EXCEEDED)


def create_resilience_stack(
    provider_id: str,
    retry_max: int = 3,
    retry_base_delay: float = 0.5,
    retry_max_delay: float = 10.0,
    circuit_failure_threshold: int = 5,
    circuit_recovery_timeout: float = 30.0,
) -> dict[str, Any]:
    """Create a complete resilience stack for a provider.

    Returns dict with 'health', 'circuit_breaker', 'retry_manager' keys.
    """
    health = ProviderHealth(provider_id)
    cb = CircuitBreaker(
        health,
        failure_threshold=circuit_failure_threshold,
        recovery_timeout=circuit_recovery_timeout,
    )
    rm = RetryManager(
        RetryConfig(
            max_retries=retry_max,
            base_delay=retry_base_delay,
            max_delay=retry_max_delay,
        ),
        circuit_breaker=cb,
    )
    return {
        "health": health,
        "circuit_breaker": cb,
        "retry_manager": rm,
    }


# Convenience function for common pattern
def with_provider_resilience(
    provider_id: str,
    retry_max: int = 3,
    retry_base_delay: float = 0.5,
    retry_max_delay: float = 10.0,
    circuit_failure_threshold: int = 5,
    circuit_recovery_timeout: float = 30.0,
) -> Callable:
    """Decorator to add provider resilience to a fetch function.

    Usage:

        @with_provider_resilience("market_data")
        def fetch_candles(symbol, timeframe, bars):
            return market_data_service.fetch(symbol, timeframe, bars)
    """
    stack = create_resilience_stack(
        provider_id,
        retry_max=retry_max,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
        circuit_failure_threshold=circuit_failure_threshold,
        circuit_recovery_timeout=circuit_recovery_timeout,
    )

    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            return stack["retry_manager"].execute(func, *args, **kwargs)
        return wrapper
    return decorator


def create_default_health() -> ProviderHealth:
    """Create a default provider health instance."""
    return ProviderHealth("market_data_service")