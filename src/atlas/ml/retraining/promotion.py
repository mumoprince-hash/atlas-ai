"""Retraining promotion: candidate acceptance for review only.

Acceptance for review is explicitly NOT production promotion.  No candidate
may be promoted without a separate human decision and registry eligibility
check.  RiskGate is never bypassed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of a promotion review."""

    candidate_id: str
    model_id: str
    decision: str
    """accepted_for_review | rejected | insufficient_evidence | failed"""
    promotion_eligible: bool = False
    """Always False: acceptance for review is not promotion."""
    production_eligible: bool = False
    """Always False: no automatic production approval."""
    reasons: tuple[str, ...] = ()
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "model_id": self.model_id,
            "decision": self.decision,
            "promotion_eligible": bool(self.promotion_eligible),
            "production_eligible": bool(self.production_eligible),
            "reasons": list(self.reasons),
            "checks": dict(self.checks),
        }
