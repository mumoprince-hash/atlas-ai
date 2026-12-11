"""Drift event framework.

Every drift event includes an ID, type, model, instrument, timeframe,
detection timestamp, windows, statistic, threshold, severity, evidence,
recommended action and resolution status.  Events are persisted durably and
support acknowledgement and resolution without destroying original evidence.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, replace
from typing import Any

from .interfaces import DriftDomain, DriftSeverity

_EVENT_SUFFIX = ".json"


@dataclass(frozen=True)
class DriftEvent:
    """A single detected drift event."""

    event_id: str
    event_type: str
    domain: DriftDomain
    model_id: str | None
    instrument: str
    timeframe: str
    detection_timestamp: float
    reference_window: tuple[int, int]
    monitoring_window: tuple[int, int]
    statistic: float
    threshold: float
    severity: DriftSeverity
    evidence: dict[str, Any]
    recommended_action: str
    resolution_status: str = "open"
    """open | acknowledged | resolved | rejected"""
    resolved_at: float | None = None
    acknowledged_at: float | None = None
    acknowledged_by: str | None = None
    resolved_by: str | None = None
    resolution_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "domain": self.domain.value,
            "model_id": self.model_id,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "detection_timestamp": float(self.detection_timestamp),
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "statistic": float(self.statistic),
            "threshold": float(self.threshold),
            "severity": self.severity.value,
            "evidence": dict(self.evidence),
            "recommended_action": self.recommended_action,
            "resolution_status": self.resolution_status,
            "resolved_at": self.resolved_at,
            "acknowledged_at": self.acknowledged_at,
            "acknowledged_by": self.acknowledged_by,
            "resolved_by": self.resolved_by,
            "resolution_note": self.resolution_note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DriftEvent:
        return cls(
            event_id=str(data["event_id"]),
            event_type=str(data["event_type"]),
            domain=DriftDomain(str(data["domain"])),
            model_id=data.get("model_id"),
            instrument=str(data["instrument"]),
            timeframe=str(data["timeframe"]),
            detection_timestamp=float(data["detection_timestamp"]),
            reference_window=tuple(int(v) for v in data.get("reference_window", [0, 0])),
            monitoring_window=tuple(int(v) for v in data.get("monitoring_window", [0, 0])),
            statistic=float(data["statistic"]),
            threshold=float(data["threshold"]),
            severity=DriftSeverity(str(data.get("severity", DriftSeverity.NONE.value))),
            evidence=dict(data.get("evidence") or {}),
            recommended_action=str(data.get("recommended_action", "")),
            resolution_status=str(data.get("resolution_status", "open")),
            resolved_at=data.get("resolved_at"),
            acknowledged_at=data.get("acknowledged_at"),
            acknowledged_by=data.get("acknowledged_by"),
            resolved_by=data.get("resolved_by"),
            resolution_note=str(data.get("resolution_note", "")),
        )

    def acknowledge(self, *, by: str, note: str = "") -> DriftEvent:
        return replace(
            self,
            resolution_status="acknowledged",
            acknowledged_at=time.time(),
            acknowledged_by=by,
            resolution_note=note,
        )

    def resolve(self, *, by: str, note: str = "") -> DriftEvent:
        return replace(
            self,
            resolution_status="resolved",
            resolved_at=time.time(),
            resolved_by=by,
            resolution_note=note,
        )


class DriftEventStore:
    """Durable JSON store for drift events."""

    def __init__(self, storage_dir: str) -> None:
        self.storage_dir = storage_dir
        self.events_dir = os.path.join(storage_dir, "drift_events")
        os.makedirs(self.events_dir, exist_ok=True)

    def _path(self, event_id: str) -> str:
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in event_id)
        return os.path.join(self.events_dir, f"{safe}{_EVENT_SUFFIX}")

    def save(self, event: DriftEvent) -> DriftEvent:
        path = self._path(event.event_id)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(event.to_dict(), handle, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
        return event

    def load(self, event_id: str) -> DriftEvent | None:
        path = self._path(event_id)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return DriftEvent.from_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None

    def list_events(self) -> list[DriftEvent]:
        events: list[DriftEvent] = []
        if not os.path.exists(self.events_dir):
            return events
        for name in sorted(os.listdir(self.events_dir)):
            if not name.endswith(_EVENT_SUFFIX):
                continue
            event = self.load(name[: -len(_EVENT_SUFFIX)])
            if event is not None:
                events.append(event)
        events.sort(key=lambda e: e.detection_timestamp)
        return events

    def filter(
        self,
        *,
        domain: DriftDomain | None = None,
        model_id: str | None = None,
        instrument: str | None = None,
        resolution_status: str | None = None,
    ) -> list[DriftEvent]:
        events = self.list_events()
        if domain is not None:
            events = [e for e in events if e.domain == domain]
        if model_id is not None:
            events = [e for e in events if e.model_id == model_id]
        if instrument is not None:
            events = [e for e in events if e.instrument == instrument]
        if resolution_status is not None:
            events = [e for e in events if e.resolution_status == resolution_status]
        return events

    def acknowledge(self, event_id: str, *, by: str, note: str = "") -> DriftEvent | None:
        event = self.load(event_id)
        if event is None:
            return None
        updated = event.acknowledge(by=by, note=note)
        return self.save(updated)

    def resolve(self, event_id: str, *, by: str, note: str = "") -> DriftEvent | None:
        event = self.load(event_id)
        if event is None:
            return None
        updated = event.resolve(by=by, note=note)
        return self.save(updated)
