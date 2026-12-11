"""Unified model competition framework for ATLAS ML.

Allows every ATLAS model family (strategies, XGBoost, LightGBM, PyTorch) to
compete under identical, reproducible chronological evaluation conditions.
Nothing here executes trades, promotes models, or bypasses RiskGate.
"""

from __future__ import annotations

from .comparison import CompetitionResult, compare_competitors
from .configuration import CompetitionConfig
from .datasets import CompetitionDataset, build_competition_dataset
from .evaluator import CompetitorMetrics, evaluate_competitor
from .interfaces import (
    CompetitionDomain,
    Competitor,
    CompetitorAdapter,
    CompetitorFamily,
    CompetitorStatus,
    EvaluationSlice,
    ModelCompetitor,
    StrategyCompetitor,
)
from .manager import CompetitionManager
from .persistence import (
    COMPETITION_FORMAT_VERSION,
    CompetitionArtifact,
    load_competition_artifact,
    save_competition_artifact,
    verify_competition_artifact_integrity,
)
from .reporting import CompetitionReport, build_competition_report
from .robustness import RobustnessResult, run_robustness_tests
from .scoring import ScoredCompetitor, score_competitors
from .walkforward import WalkForwardResult, run_walk_forward

__all__ = [
    "COMPETITION_FORMAT_VERSION",
    "ComparisonResult",
    "CompetitionArtifact",
    "CompetitionConfig",
    "CompetitionDataset",
    "CompetitionDomain",
    "CompetitionManager",
    "CompetitionReport",
    "CompetitionResult",
    "Competitor",
    "CompetitorAdapter",
    "CompetitorFamily",
    "CompetitorMetrics",
    "CompetitorStatus",
    "EvaluationSlice",
    "ModelCompetitor",
    "RobustnessResult",
    "ScoredCompetitor",
    "StrategyCompetitor",
    "WalkForwardResult",
    "build_competition_dataset",
    "build_competition_report",
    "compare_competitors",
    "evaluate_competitor",
    "load_competition_artifact",
    "run_robustness_tests",
    "run_walk_forward",
    "save_competition_artifact",
    "score_competitors",
    "verify_competition_artifact_integrity",
]
