"""Watchdog service for ATLAS autonomous system reliability.

Monitors health of the autonomous orchestration engine, detects
stalled cycles, degraded states, and provides operational diagnostics.
Paper trading only.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from atlas.orchestration.models import CycleStatus, SessionStatus


class HealthState(Enum):
    """Health states for the watchdog."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    WARNING = "warning"
    CRITICAL = "critical"
    RECOVERY_REQUIRED = "recovery_required"


@dataclass
class WatchdogEvent:
    """Structured event from the watchdog."""
    event_id: str
    timestamp: str
    severity: str  # "info", "warning", "error", "critical"
    category: str  # "session", "cycle", "provider", "database", "account", "orchestration"
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    acknowledged: bool = False
    resolved: bool = False
    resolution_timestamp: str | None = None
    resolution_by: str | None = None


@dataclass
class SystemSnapshot:
    """Snapshot of system state at a point in time."""
    timestamp: str
    uptime_seconds: float
    sessions: dict[str, Any]
    cycles: dict[str, Any]
    active_cycles: int
    completed_cycles: int
    interrupted_cycles: int
    failed_cycles: int
    total_cycles: int
    provider_health: dict[str, Any]
    database_health: dict[str, Any]
    alert_count: int
    unacknowledged_alerts: int


class Watchdog:
    """Watchdog service monitoring ATLAS system health.

    Tracks session/cycle progress, provider health, database integrity,
    and generates alerts for abnormal conditions.
    """

    def __init__(self, orchestration_service=None, *, 
                 check_interval: float = 10.0,
                 health_thresholds: dict[str, Any] | None = None):
        self.orchestration_service = orchestration_service
        self.check_interval = check_interval
        self.health_thresholds = health_thresholds or self._default_thresholds()
        
        # Event tracking
        self._events: list[WatchdogEvent] = []
        self._acknowledged_events: set[str] = set()
        self._event_counter = 0
        
        # State tracking
        self._last_snapshot: SystemSnapshot | None = None
        self._last_check = datetime.now(UTC)
        
        # Configured thresholds (can be overridden per check)
        self._thresholds = self.health_thresholds
    
    def _default_thresholds(self) -> dict[str, Any]:
        """Default health thresholds."""
        return {
            "max_stalled_cycles": 3,
            "max_consecutive_failures": 5,
            "stall_timeout_seconds": 300,  # 5 minutes
            "min_cycles_per_hour": 1,
            "max_failed_cycles_per_hour": 10,
            "provider_min_success_rate": 0.8,  # 80%
            "max_cycle_duration_seconds": 300,  # 5 minutes
            "min_cycles_between_failures": 3,
        }
    
    def check_system(self) -> SystemSnapshot:
        """Perform a full system health check.
        
        Returns a SystemSnapshot with current state and any generated events.
        """
        now = datetime.now(UTC)
        uptime = (now - self._last_check).total_seconds() if self._last_check else 0
        self._last_check = now
        
        # Collect session/cycle data
        sessions_data: dict[str, Any] = {}
        cycles_data: dict[str, Any] = {}
        
        active_cycles = 0
        completed_cycles = 0
        interrupted_cycles = 0
        failed_cycles = 0
        total_cycles = 0
        
        provider_health: dict[str, Any] = {}
        database_health: dict[str, Any] = {}
        
        # Check orchestration service if available
        if self.orchestration_service is not None:
            try:
                # List sessions
                all_sessions = self.orchestration_service.list_sessions()
                for sess in all_sessions:
                    sessions_data[sess.session_id] = {
                        "status": sess.status.value,
                        "account_id": sess.account_id,
                        "symbols": sess.config.get("symbols", []),
                        "cycle_count": sess.cycle_count,
                        "success_count": sess.success_count,
                        "failure_count": sess.failure_count,
                        "last_cycle_id": sess.last_cycle_id,
                        "started_at": sess.started_at,
                        "stopped_at": sess.stopped_at,
                    }
                    
                    if sess.status == SessionStatus.RUNNING:
                        # Check for stale cycles
                        cycles = self.orchestration_service.list_cycles(session_id=sess.session_id)
                        for cyc in cycles:
                            total_cycles += 1
                            cycles_data[cyc.cycle_id] = {
                                "symbol": cyc.symbol,
                                "status": cyc.status.value,
                                "started_at": cyc.started_at,
                                "completed_at": cyc.completed_at,
                                "duration_ms": cyc.duration_ms,
                                "reason": cyc.reason,
                            }
                            
                            if cyc.status == CycleStatus.RUNNING:
                                active_cycles += 1
                            elif cyc.status == CycleStatus.COMPLETED:
                                completed_cycles += 1
                            elif cyc.status == CycleStatus.INTERRUPTED:
                                interrupted_cycles += 1
                            elif cyc.status == CycleStatus.FAILED:
                                failed_cycles += 1
                
            except Exception as e:  # noqa: BLE001
                # Log check failure but don't crash
                self.alert(
                    severity="error",
                    category="orchestration",
                    message=f"Watchdog system check failed: {str(e)[:200]}",
                    details={"error": str(e)},
                )
        
        # Provider health
        provider_health = self._check_provider_health()
        
        # Database health
        database_health = self._check_database_health()
        
        # Generate alerts based on thresholds
        self._generate_alerts(
            active_cycles, completed_cycles, interrupted_cycles, 
            failed_cycles, total_cycles,
            provider_health, database_health
        )
        
        snapshot = SystemSnapshot(
            timestamp=now.isoformat(),
            uptime_seconds=uptime,
            sessions=sessions_data,
            cycles=cycles_data,
            active_cycles=active_cycles,
            completed_cycles=completed_cycles,
            interrupted_cycles=interrupted_cycles,
            failed_cycles=failed_cycles,
            total_cycles=total_cycles,
            provider_health=provider_health,
            database_health=database_health,
            alert_count=len([e for e in self._events if e.severity in ("error", "critical") and not e.acknowledged]),
            unacknowledged_alerts=len([e for e in self._events if not e.acknowledged]),
        )
        
        self._last_snapshot = snapshot
        return snapshot
    
    def _check_provider_health(self) -> dict[str, Any]:
        """Check provider health status."""
        # Placeholder - in production would check actual providers
        return {
            "status": "unknown",
            "providers": {},
            "overall_rate": 1.0,
        }
    
    def _check_database_health(self) -> dict[str, Any]:
        """Check database integrity health."""
        result = {"status": "ok", "databases": {}, "issues": []}
        # Placeholder - would check actual databases
        return result
    
    def _generate_alerts(self, 
                         active_cycles: int, completed_cycles: int,
                         interrupted_cycles: int, failed_cycles: int,
                         total_cycles: int,
                         provider_health: dict[str, Any],
                         database_health: dict[str, Any]):
        """Generate alerts based on current system state and thresholds."""
        
        thresholds = self._thresholds
        
        # Stalled cycles alert
        if active_cycles > thresholds["max_stalled_cycles"]:
            self.alert(
                severity="warning",
                category="cycle",
                message=f"{active_cycles} active cycles detected (threshold: {thresholds['max_stalled_cycles']})",
                details={"active_cycles": active_cycles, "threshold": thresholds["max_stalled_cycles"]},
            )
        
        # High failure rate
        if failed_cycles > thresholds["max_failed_cycles_per_hour"]:
            self.alert(
                severity="error",
                category="cycle",
                message=f"{failed_cycles} failed cycles (threshold: {thresholds['max_failed_cycles_per_hour']} per hour)",
                details={"failed_cycles": failed_cycles, "threshold": thresholds["max_failed_cycles_per_hour"]},
            )
        
        # Circuit breaker / provider issues
        if provider_health.get("status") == "degraded":
            self.alert(
                severity="warning",
                category="provider",
                message="Provider health degraded",
                details=provider_health,
            )
        
        # Database issues
        if database_health.get("status") != "ok":
            self.alert(
                severity="error",
                category="database",
                message="Database health issue detected",
                details=database_health,
            )
        
        # Consecutive failures
        if failed_cycles >= thresholds["max_consecutive_failures"]:
            self.alert(
                severity="critical",
                category="orchestration",
                message=f"{failed_cycles} consecutive cycle failures",
                details={"consecutive_failures": failed_cycles, "threshold": thresholds["max_consecutive_failures"]},
            )
    
    def alert(self, *, severity: str, category: str, message: str, details: dict[str, Any] | None = None) -> WatchdogEvent:
        """Generate a watchdog event/alert.
        
        Args:
            severity: "info", "warning", "error", "critical"
            category: "session", "cycle", "provider", "database", "account", "orchestration"
            message: Human-readable alert message
            details: Additional structured details
        
        Returns the created WatchdogEvent.
        """
        event_id = f"evt_{hashlib.sha256(f'{time.time()}{severity}{category}'.encode()).hexdigest()[:16]}"
        now = datetime.now(UTC).isoformat()
        
        event = WatchdogEvent(
            event_id=event_id,
            timestamp=now,
            severity=severity,
            category=category,
            message=message,
            details=details or {},
        )
        
        self._events.append(event)
        return event
    
    def acknowledge_event(self, event_id: str) -> bool:
        """Acknowledge a watchdog event."""
        for event in self._events:
            if event.event_id == event_id:
                event.acknowledged = True
                self._acknowledged_events.add(event_id)
                return True
        return False
    
    def resolve_event(self, event_id: str, resolved_by: str = "system") -> bool:
        """Resolve a watchdog event."""
        for event in self._events:
            if event.event_id == event_id:
                event.resolved = True
                event.resolution_timestamp = datetime.now(UTC).isoformat()
                event.resolution_by = resolved_by
                return True
        return False
    
    def get_unacknowledged(self) -> list[WatchdogEvent]:
        """Get all unacknowledged events."""
        return [e for e in self._events if not e.acknowledged]
    
    def get_events_by_category(self, category: str) -> list[WatchdogEvent]:
        """Get events by category."""
        return [e for e in self._events if e.category == category]
    
    def get_events_by_severity(self, severity: str) -> list[WatchdogEvent]:
        """Get events by severity."""
        return [e for e in self._events if e.severity == severity]
    
    def export_events(self, *, acknowledged: bool = False) -> list[dict[str, Any]]:
        """Export events as dicts."""
        events = self.get_unacknowledged() if not acknowledged else [e for e in self._events if e.acknowledged]
        return [e.to_dict() if hasattr(e, 'to_dict') else {
            "event_id": e.event_id,
            "timestamp": e.timestamp,
            "severity": e.severity,
            "category": e.category,
            "message": e.message,
            "details": e.details,
            "acknowledged": e.acknowledged,
            "resolved": e.resolved,
        } for e in events]
    
    def snapshot(self) -> SystemSnapshot:
        """Return the last snapshot."""
        return self._last_snapshot
    
    def reset(self):
        """Reset all events (for testing)."""
        self._events = []
        self._acknowledged_events = set()


# Global watchdog instance for CLI access
_watchdog_instance: Watchdog | None = None


def get_watchdog() -> Watchdog:
    """Get the global watchdog instance."""
    global _watchdog_instance
    if _watchdog_instance is None:
        _watchdog_instance = Watchdog(orchestration_service=None)
    return _watchdog_instance


def set_watchdog(instance: Watchdog):
    """Set the global watchdog instance."""
    global _watchdog_instance
    _watchdog_instance = instance