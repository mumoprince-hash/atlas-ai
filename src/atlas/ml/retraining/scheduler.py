"""Retraining scheduler.

Supports manual retraining requests, event-triggered proposals, configurable
review intervals, duplicate-job prevention and failed-job recovery.  No
uncontrolled background training is introduced.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .candidate import CandidateStatus, RetrainingCandidate
from .config import RetrainingConfig
from .history import RetrainingJob, RetrainingJobHistory, uuid4_hex
from .promotion import PromotionDecision
from .rollback import RollbackProposal


class RetrainingScheduler:
    """Schedules and tracks controlled retraining jobs."""

    def __init__(
        self,
        storage_dir: str,
        *,
        config: RetrainingConfig | None = None,
    ) -> None:
        self.storage_dir = storage_dir
        self.config = config or RetrainingConfig()
        self.history = RetrainingJobHistory(storage_dir)
        self._jobs: dict[str, RetrainingJob] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for job in self.history.list_jobs():
            self._jobs[job.job_id] = job

    def propose_manual(
        self,
        *,
        model_id: str,
        architecture: str,
        model_type: str,
        instrument: str,
        timeframe: str,
        horizon_bars: int,
        trigger: str = "manual",
        source_event_id: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> RetrainingCandidate:
        """Create a manual retraining proposal for a model."""
        candidate_id = f"cand_{uuid4_hex()}"
        candidate = RetrainingCandidate(
            candidate_id=candidate_id,
            model_id=model_id,
            architecture=architecture,
            model_type=model_type,
            instrument=instrument,
            timeframe=timeframe,
            horizon_bars=int(horizon_bars),
            status=CandidateStatus.PROPOSED,
            created_at=__import__("time").time(),
            reference_model_id=model_id,
            provenance=dict(provenance or {}),
        )
        job = RetrainingJob(
            job_id=f"job_{uuid4_hex()}",
            candidate_id=candidate_id,
            model_id=model_id,
            architecture=architecture,
            instrument=instrument,
            timeframe=timeframe,
            status="proposed",
            created_at=candidate.created_at,
            trigger=trigger,
            source_event_id=source_event_id,
        )
        self.history.save(job)
        self._jobs[job.job_id] = job
        return candidate

    def propose_from_event(
        self,
        *,
        model_id: str,
        architecture: str,
        model_type: str,
        instrument: str,
        timeframe: str,
        horizon_bars: int,
        source_event_id: str,
        provenance: dict[str, Any] | None = None,
    ) -> RetrainingCandidate:
        """Create an event-triggered retraining proposal."""
        return self.propose_manual(
            model_id=model_id,
            architecture=architecture,
            model_type=model_type,
            instrument=instrument,
            timeframe=timeframe,
            horizon_bars=horizon_bars,
            trigger="event_driven",
            source_event_id=source_event_id,
            provenance=provenance,
        )

    def _duplicate_job_exists(
        self,
        *,
        candidate_id: str,
        status: str,
    ) -> bool:
        for job in self._jobs.values():
            if job.candidate_id == candidate_id and job.status == status:
                return True
        return False

    def start_job(
        self,
        *,
        job_id: str,
    ) -> RetrainingJob | None:
        """Mark a proposed job as started (training).  Prevents duplicates."""
        job = self._jobs.get(job_id) or self.history.load(job_id)
        if job is None:
            return None
        if job.status != "proposed":
            return None
        if self._duplicate_job_exists(candidate_id=job.candidate_id, status="training"):
            return None
        updated = replace(job, status="training", started_at=__import__("time").time())
        self.history.save(updated)
        self._jobs[job_id] = updated
        return updated

    def complete_job(
        self,
        *,
        job_id: str,
        status: str,
        result_summary: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> RetrainingJob | None:
        """Mark a job as completed/failed."""
        job = self._jobs.get(job_id) or self.history.load(job_id)
        if job is None:
            return None
        updated = replace(
            job,
            status=status,
            completed_at=__import__("time").time(),
            result_summary=dict(result_summary or {}),
            error=error,
        )
        self.history.save(updated)
        self._jobs[job_id] = updated
        return updated

    def list_jobs(self) -> list[RetrainingJob]:
        return sorted(self.history.list_jobs(), key=lambda j: j.created_at)

    def get_job(self, job_id: str) -> RetrainingJob | None:
        return self._jobs.get(job_id) or self.history.load(job_id)

    def recovery_candidates(self) -> list[RetrainingJob]:
        """Jobs that may be retried after failure."""
        if not self.config.failed_job_recovery:
            return []
        return [j for j in self.list_jobs() if j.status == "failed"]

    def make_rollback_proposal(
        self,
        *,
        model_id: str,
        current_version: str,
        target_version: str,
        reason: str,
        previous_artifact_path: str | None = None,
        previous_artifact_checksum: str | None = None,
        previous_calibration_artifact_id: str | None = None,
        previous_calibration_checksum: str | None = None,
        registry_snapshot: dict[str, Any] | None = None,
    ) -> RollbackProposal:
        """Create a rollback proposal (does not execute automatically)."""
        return RollbackProposal(
            proposal_id=f"rollback_{uuid4_hex()}",
            model_id=model_id,
            current_version=current_version,
            target_version=target_version,
            reason=reason,
            proposed_at=__import__("time").time(),
            previous_artifact_path=previous_artifact_path,
            previous_artifact_checksum=previous_artifact_checksum,
            previous_calibration_artifact_id=previous_calibration_artifact_id,
            previous_calibration_checksum=previous_calibration_checksum,
            registry_snapshot=dict(registry_snapshot or {}),
        )

    def make_promotion_decision(
        self,
        *,
        candidate_id: str,
        model_id: str,
        decision: str,
        reasons: tuple[str, ...] = (),
        checks: dict[str, Any] | None = None,
    ) -> PromotionDecision:
        """Record a promotion decision.  Acceptance for review is not promotion."""
        return PromotionDecision(
            candidate_id=candidate_id,
            model_id=model_id,
            decision=decision,
            reasons=reasons,
            checks=dict(checks or {}),
        )
