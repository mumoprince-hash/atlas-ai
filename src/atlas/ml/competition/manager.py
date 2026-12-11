"""Competition manager: orchestrates competition runs and persistence.

Coordinates dataset construction, competitor evaluation, scoring and
persistence. All competitions run under identical chronological conditions
with the final holdout isolated until final evaluation.
"""

from __future__ import annotations

from typing import Any

from atlas.ml.competition.configuration import CompetitionConfig
from atlas.ml.competition.datasets import build_competition_dataset
from atlas.ml.competition.interfaces import (
    Competitor,
)
from atlas.ml.competition.persistence import (
    CompetitionArtifact,
    build_competition_artifact,
    save_competition_artifact,
)


class CompetitionManager:
    """Runs and persists competition evaluations."""

    def __init__(self, storage_dir: str, config: CompetitionConfig | None = None):
        self.storage_dir = storage_dir
        self.config = config or CompetitionConfig()

    def run_competition(
        self,
        *,
        competitors: list[Competitor],
        n_bars: int = 400,
        seed: int = 42,
        instrument: str = "TEST/USD",
        timeframe: str = "1d",
        horizon: int = 1,
        lookback: int = 5,
    ) -> Any:
        """Run a full competition: build dataset, evaluate competitors, score.

        Returns a CompetitionResult-like dict.
        """
        dataset = build_competition_dataset(
            n_bars=n_bars,
            seed=seed,
            horizon=horizon,
            lookback=lookback,
            instrument=instrument,
            timeframe=timeframe,
        )
        from atlas.ml.competition.comparison import compare_competitors

        result = compare_competitors(
            competitors=competitors,
            dataset=dataset,
            config=self.config,
        )
        return result

    def persist_result(self, result: Any) -> CompetitionArtifact:
        """Persist a competition result as a durable artifact."""
        artifact = build_competition_artifact(
            storage_dir=self.storage_dir,
            competition_id=result.competition_id,
            config=self.config,
            competitors=result.competitors,
            scores=result.scores,
            slice_metrics=result.slice_metrics,
            winner=result.winner,
            reasons=result.reasons,
            insufficient_evidence=result.insufficient_evidence,
            holdout_isolated=result.holdout_isolated,
            leakage_checked=result.leakage_checked,
        )
        return save_competition_artifact(artifact, self.storage_dir)
