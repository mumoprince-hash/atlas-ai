"""Core contracts for ATLAS model competition.

Defines the competitor interfaces, families, domains and evaluation slices
used throughout the competition package. All competitors produce predictions
through a common interface so they can be compared under identical conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CompetitorFamily(str, Enum):
    """ATLAS model families that can compete."""

    STRATEGY = "strategy"
    QUANT = "quant"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    PYTORCH = "pytorch"
    PYTORCH_MLP = "pytorch_mlp"
    PYTORCH_LSTM = "pytorch_lstm"
    PYTORCH_GRU = "pytorch_gru"
    PYTORCH_CNN = "pytorch_temporal_cnn"
    PYTORCH_TRANSFORMER = "pytorch_transformer"


class CompetitorStatus(str, Enum):
    """Lifecycle status of a competitor registration."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"  # optional dependency missing or failed to load
    EVALUATED = "evaluated"


class CompetitionDomain(str, Enum):
    """Prediction target domain used for comparisons."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class EvaluationSlice(str, Enum):
    """Which portion of a chronological evaluation is being measured."""

    TRAIN = "train"
    VALIDATION = "validation"
    CALIBRATION = "calibration"
    TEST = "test"
    HOLDOUT = "holdout"


@dataclass(frozen=True)
class Competitor:
    """A competitor registered for unified evaluation."""

    family: CompetitorFamily | None = None
    name: str = ""
    architecture: str | None = None
    label_type: str = "direction"
    horizon_bars: int = 1
    available: bool = True
    unavailable_reason: str | None = None

    @property
    def status(self) -> CompetitorStatus:
        return CompetitorStatus.AVAILABLE if self.available else CompetitorStatus.UNAVAILABLE


@dataclass(frozen=True)
class StrategyCompetitor(Competitor):
    """A traditional ATLAS strategy competitor."""

    strategy_name: str = ""

    def __post_init__(self) -> None:
        if not self.strategy_name:
            object.__setattr__(self, "strategy_name", self.name)
        object.__setattr__(self, "family", CompetitorFamily.STRATEGY)


@dataclass(frozen=True)
class ModelCompetitor(Competitor):
    """A trained ML model competitor."""

    model_id: str = ""
    model_family: str | None = None
    artifact_checksum: str | None = None
    feature_set_version: str | None = None

    def __post_init__(self) -> None:
        if not self.model_id:
            object.__setattr__(self, "model_id", self.name)
        if not self.model_family:
            object.__setattr__(
                self,
                "model_family",
                self.family.value if isinstance(self.family, CompetitorFamily) else str(self.family),
            )
        if self.family is None:
            object.__setattr__(self, "family", CompetitorFamily.PYTORCH)


@dataclass(frozen=True)
class CompetitorAdapter:
    """Wraps a competitor so it can produce predictions under the competition
    protocol. The adapter owns the prediction call so the competition harness
    never depends on a competitor's concrete class."""

    competitor: Competitor
    predict_fn: Any  # callable(X, as_of) -> Prediction | None

    def predict(self, X, as_of) -> Any:
        return self.predict_fn(X, as_of)


@dataclass(frozen=True)
class ComparisonResult:
    """Result of comparing two competitors on the same slice."""

    competitor_a: str
    competitor_b: str
    domain: CompetitionDomain
    metric_name: str
    value_a: float | None
    value_b: float | None
    winner: str | None  # competitor name, or None for tie/insufficient
    margin: float | None
    n_samples: int
    slice: EvaluationSlice


@dataclass(frozen=True)
class EvaluationWindow:
    """A chronological evaluation slice with provenance."""

    name: str
    slice: EvaluationSlice
    start_row: int
    end_row: int
    start_bar: int
    end_bar: int
    horizon_bars: int
    n_samples: int
    purge_bars: int = 0
    embargo_bars: int = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "slice": self.slice.value,
            "start_row": self.start_row,
            "end_row": self.end_row,
            "start_bar": self.start_bar,
            "end_bar": self.end_bar,
            "horizon_bars": self.horizon_bars,
            "n_samples": self.n_samples,
            "purge_bars": self.purge_bars,
            "embargo_bars": self.embargo_bars,
        }
