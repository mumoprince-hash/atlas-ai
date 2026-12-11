"""Competition reporting: machine-readable JSON and human-readable summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompetitionReport:
    """A human- and machine-readable competition report."""

    competition_id: str
    config: dict[str, Any]
    dataset_instrument: str
    dataset_timeframe: str
    dataset_horizon_bars: int
    competitors: dict[str, Any]
    scores: list[Any]
    slice_metrics: dict[str, Any]
    winner: str | None
    reasons: tuple[str, ...]
    insufficient_evidence: tuple[str, ...]
    holdout_isolated: bool
    leakage_checked: bool

    def to_dict(self) -> dict:
        return {
            "competition_id": self.competition_id,
            "config": dict(self.config),
            "dataset_instrument": self.dataset_instrument,
            "dataset_timeframe": self.dataset_timeframe,
            "dataset_horizon_bars": int(self.dataset_horizon_bars),
            "competitors": dict(self.competitors),
            "scores": [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in self.scores],
            "slice_metrics": dict(self.slice_metrics),
            "winner": self.winner,
            "reasons": list(self.reasons),
            "insufficient_evidence": list(self.insufficient_evidence),
            "holdout_isolated": bool(self.holdout_isolated),
            "leakage_checked": bool(self.leakage_checked),
        }

    def summary_text(self) -> str:
        lines = [
            f"Competition: {self.competition_id}",
            f"Instrument: {self.dataset_instrument}",
            f"Timeframe: {self.dataset_timeframe}",
            f"Horizon: {self.dataset_horizon_bars} bar(s)",
            f"Competitors: {len(self.competitors)}",
            f"Winner: {self.winner or 'none (insufficient evidence)'}",
            f"Holdout isolated: {self.holdout_isolated}",
            f"Leakage checked: {self.leakage_checked}",
            "",
            "Scores:",
        ]
        for s in self.scores:
            cid = getattr(s, "competitor_id", s.get("competitor_id") if isinstance(s, dict) else "?")
            score = getattr(s, "score", s.get("score") if isinstance(s, dict) else "?")
            lines.append(f"  {cid}: {score:.4f}")
        if self.reasons:
            lines.append("")
            lines.append("Reasons:")
            for r in self.reasons:
                lines.append(f"  - {r}")
        return "\n".join(lines)


def build_competition_report(result: Any) -> CompetitionReport:
    """Build a CompetitionReport from a CompetitionResult-like object."""
    return CompetitionReport(
        competition_id=getattr(result, "competition_id", "unknown"),
        config=getattr(result, "config", {}),
        dataset_instrument=getattr(result, "dataset_instrument", "unknown"),
        dataset_timeframe=getattr(result, "dataset_timeframe", "unknown"),
        dataset_horizon_bars=getattr(result, "dataset_horizon_bars", 1),
        competitors=getattr(result, "competitors", {}),
        scores=getattr(result, "scores", []),
        slice_metrics=getattr(result, "slice_metrics", {}),
        winner=getattr(result, "winner", None),
        reasons=tuple(getattr(result, "reasons", ())),
        insufficient_evidence=tuple(getattr(result, "insufficient_evidence", ())),
        holdout_isolated=bool(getattr(result, "holdout_isolated", True)),
        leakage_checked=bool(getattr(result, "leakage_checked", True)),
    )
