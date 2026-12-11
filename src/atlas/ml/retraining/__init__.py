"""Controlled retraining framework for ATLAS ML.

Manages a candidate-only retraining workflow triggered by drift evidence.
Candidates are trained under chronological constraints, evaluated against the
registered model under identical conditions, and accepted for review only --
never automatically promoted.  Nothing here introduces live trading or
automatic changes to risk limits.
"""

from __future__ import annotations

from . import (
    candidate,
    config,
    evaluator,
    history,
    promotion,
    rollback,
    scheduler,
    trainer,
)
from .candidate import CandidateStatus, RetrainingCandidate
from .config import RetrainingConfig
from .evaluator import CandidateEvaluation
from .history import RetrainingJob, RetrainingJobHistory
from .promotion import PromotionDecision
from .rollback import RollbackProposal
from .scheduler import RetrainingScheduler
from .trainer import CandidateTrainer

__all__ = [
    "CandidateEvaluation",
    "CandidateStatus",
    "CandidateTrainer",
    "PromotionDecision",
    "RetrainingCandidate",
    "RetrainingConfig",
    "RetrainingJob",
    "RetrainingJobHistory",
    "RetrainingScheduler",
    "RollbackProposal",
    "candidate",
    "config",
    "evaluator",
    "history",
    "promotion",
    "rollback",
    "scheduler",
    "trainer",
]
