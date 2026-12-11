"""Provider registry/manager for market-data providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..interfaces import (
    ProviderCapabilities,
    ProviderHealth,
    ProviderHealthProvider,
    RateLimitInfo,
)


@dataclass
class ProviderRecord:
    name: str
    provider: Any
    registered_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    enabled: bool = True
    healthy: bool | None = None  # unknown until checked
    last_health: ProviderHealth | None = None
    last_error: str | None = None

    def mark_health(self, health: ProviderHealth) -> None:
        self.last_health = health
        self.healthy = health.healthy
        self.last_error = None if health.healthy else health.message

    def capabilities(self) -> ProviderCapabilities | None:
        if isinstance(self.provider, ProviderHealthProvider):
            return self.provider.capabilities()
        return None

    def rate_limits(self) -> RateLimitInfo | None:
        if isinstance(self.provider, ProviderHealthProvider):
            return self.provider.rate_limits()
        return None


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, ProviderRecord] = {}
        self._closed = False

    def register(self, provider: Any, *, name: str | None = None, enabled: bool = True) -> ProviderRecord:
        if self._closed:
            raise RuntimeError("registry is closed")
        provider_name = name or getattr(provider, "provider_name", None)
        if not provider_name or not str(provider_name).strip():
            raise ValueError("provider_name is required")
        if provider_name in self._providers:
            raise ValueError(f"provider already registered: {provider_name}")
        record = ProviderRecord(name=provider_name, provider=provider, enabled=enabled)
        self._providers[provider_name] = record
        return record

    def get(self, name: str) -> Any:
        rec = self._providers.get(name)
        if rec is None:
            raise KeyError(f"unknown provider: {name}")
        return rec.provider

    def record(self, name: str) -> ProviderRecord:
        rec = self._providers.get(name)
        if rec is None:
            raise KeyError(f"unknown provider: {name}")
        return rec

    def list(self) -> list[ProviderRecord]:
        return list(self._providers.values())

    def available(self) -> list[ProviderRecord]:
        return [r for r in self._providers.values() if r.enabled and r.healthy is not False]

    def select(self, name: str, *, require_healthy: bool = False) -> Any:
        rec = self.record(name)
        if not rec.enabled:
            raise RuntimeError(f"provider is disabled: {name}")
        if require_healthy and rec.healthy is False:
            raise RuntimeError(f"provider is unhealthy: {name}")
        return rec.provider

    def check_health(self, name: str) -> ProviderHealth:
        rec = self.record(name)
        provider = rec.provider
        if isinstance(provider, ProviderHealthProvider):
            health = provider.health()
        else:
            health = ProviderHealth(provider=name, healthy=True, message="no health provider; assumed available")
        rec.mark_health(health)
        return health

    def capabilities(self, name: str) -> ProviderCapabilities:
        rec = self.record(name)
        caps = rec.capabilities()
        if caps is None:
            raise RuntimeError(f"provider does not expose capabilities: {name}")
        return caps

    def shutdown(self) -> None:
        # Safe shutdown: call close() if present. Do not raise on one provider failure.
        errors: list[str] = []
        for rec in self._providers.values():
            close = getattr(rec.provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{rec.name}: {e}")
        self._closed = True
        if errors:
            raise RuntimeError("provider shutdown errors: " + "; ".join(errors))

    @property
    def closed(self) -> bool:
        return self._closed
