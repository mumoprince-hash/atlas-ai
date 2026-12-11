"""Persistent job history for controlled retraining.

Tracks every retraining job (propose, run, evaluate) durably in JSON so the
history survives process restarts.  No job is ever silently deleted.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

_JOB_SUFFIX = ".json"


@dataclass(frozen=True)
class RetrainingJob:
    """A single retraining job record."""

    job_id: str
    candidate_id: str
    model_id: str
    architecture: str
    instrument: str
    timeframe: str
    status: str
    created_at: float
    started_at: float | None = None
    completed_at: float | None = None
    trigger: str = ""
    """manual | event_driven | scheduled"""
    source_event_id: str | None = None
    error: str | None = None
    result_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "candidate_id": self.candidate_id,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "status": self.status,
            "created_at": float(self.created_at),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "trigger": self.trigger,
            "source_event_id": self.source_event_id,
            "error": self.error,
            "result_summary": dict(self.result_summary),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrainingJob:
        return cls(
            job_id=str(data["job_id"]),
            candidate_id=str(data["candidate_id"]),
            model_id=str(data["model_id"]),
            architecture=str(data["architecture"]),
            instrument=str(data["instrument"]),
            timeframe=str(data["timeframe"]),
            status=str(data["status"]),
            created_at=float(data.get("created_at", 0.0)),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            trigger=str(data.get("trigger", "")),
            source_event_id=data.get("source_event_id"),
            error=data.get("error"),
            result_summary=dict(data.get("result_summary") or {}),
        )


class RetrainingJobHistory:
    """Durable store of retraining jobs."""

    def __init__(self, storage_dir: str) -> None:
        self.storage_dir = storage_dir
        self.jobs_dir = os.path.join(storage_dir, "retraining_jobs")
        os.makedirs(self.jobs_dir, exist_ok=True)

    def _path(self, job_id: str) -> str:
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in job_id)
        return os.path.join(self.jobs_dir, f"{safe}.json")

    def save(self, job: RetrainingJob) -> RetrainingJob:
        path = self._path(job.job_id)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(job.to_dict(), handle, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
        return job

    def load(self, job_id: str) -> RetrainingJob | None:
        path = self._path(job_id)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return RetrainingJob.from_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None

    def list_jobs(self) -> list[RetrainingJob]:
        jobs: list[RetrainingJob] = []
        if not os.path.exists(self.jobs_dir):
            return jobs
        for name in sorted(os.listdir(self.jobs_dir)):
            if not name.endswith(_JOB_SUFFIX):
                continue
            job = self.load(name[: -len(_JOB_SUFFIX)])
            if job is not None:
                jobs.append(job)
        jobs.sort(key=lambda j: j.created_at)
        return jobs

    def filter(self, *, model_id: str | None = None, status: str | None = None) -> list[RetrainingJob]:
        jobs = self.list_jobs()
        if model_id is not None:
            jobs = [j for j in jobs if j.model_id == model_id]
        if status is not None:
            jobs = [j for j in jobs if j.status == status]
        return jobs


def uuid4_hex() -> str:

    return uuid.uuid4().hex[:12]
