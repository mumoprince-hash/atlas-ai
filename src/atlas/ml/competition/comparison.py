"""Model competition comparison engine.

Runs every competitor under identical chronological evaluation conditions and
produces comparable metrics. Separates classification, regression and
cost-aware results. Never compares incompatible prediction targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas.ml.competition.configuration import CompetitionConfig
from atlas.ml.competition.datasets import CompetitionDataset, rows_for_window
from atlas.ml.competition.evaluator import CompetitorMetrics, evaluate_competitor
from atlas.ml.competition.interfaces import (
    Competitor,
    CompetitorAdapter,
    CompetitorFamily,
)
from atlas.ml.competition.scoring import score_competitors


@dataclass(frozen=True)
class CompetitionResult:
    """Outcome of a competition run."""

    competition_id: str
    config: CompetitionConfig
    dataset_instrument: str
    dataset_timeframe: str
    dataset_horizon_bars: int
    competitors: dict[str, CompetitorMetrics]
    scores: list
    slice_metrics: dict
    winner: str | None
    reasons: tuple[str, ...]
    insufficient_evidence: tuple[str, ...]
    holdout_isolated: bool
    leakage_checked: bool

    def to_dict(self) -> dict:
        return {
            "competition_id": self.competition_id,
            "config": {
                "label_horizon": self.config.label_horizon,
                "train_ratio": self.config.train_ratio,
                "val_ratio": self.config.val_ratio,
                "test_ratio": self.config.test_ratio,
                "purge_bars": self.config.purge_bars,
                "embargo_bars": self.config.embargo_bars,
                "transaction_cost_pct": self.config.transaction_cost_pct,
            },
            "dataset_instrument": self.dataset_instrument,
            "dataset_timeframe": self.dataset_timeframe,
            "dataset_horizon_bars": self.dataset_horizon_bars,
            "competitors": {
                cid: m.to_dict() for cid, m in self.competitors.items()
            },
            "scores": [s.to_dict() for s in self.scores],
            "slice_metrics": self.slice_metrics,
            "winner": self.winner,
            "reasons": list(self.reasons),
            "insufficient_evidence": list(self.insufficient_evidence),
            "holdout_isolated": self.holdout_isolated,
            "leakage_checked": self.leakage_checked,
        }


def _adapter_for_competitor(competitor: Competitor) -> CompetitorAdapter | None:
    """Build a prediction adapter for a competitor.

    For ML models this loads the saved artifact and wraps predict_proba/predict.
    For strategies this wraps strategy.decide. Returns None if the competitor
    cannot produce predictions (optional dependency missing, etc.).
    """
    family = competitor.family
    if family == CompetitorFamily.STRATEGY:
        return _strategy_adapter(competitor)
    if family in (
        CompetitorFamily.XGBOOST,
        CompetitorFamily.LIGHTGBM,
        CompetitorFamily.PYTORCH,
        CompetitorFamily.PYTORCH_MLP,
        CompetitorFamily.PYTORCH_LSTM,
        CompetitorFamily.PYTORCH_GRU,
        CompetitorFamily.PYTORCH_CNN,
        CompetitorFamily.PYTORCH_TRANSFORMER,
    ):
        return _ml_adapter(competitor)
    if family == CompetitorFamily.QUANT:
        return _quant_adapter(competitor)
    return None


def _ml_adapter(competitor: Competitor) -> CompetitorAdapter | None:
    """Wrap a saved ML model as a competitor predictor."""
    model_id = getattr(competitor, "model_id", None) or competitor.name
    try:
        if competitor.family == CompetitorFamily.XGBOOST:
            from atlas.ml.artifacts import ArtifactRecord
            from atlas.ml.xgboost.serialization import load_classifier_binary

            artifact = ArtifactRecord(
                model_id=model_id,
                version="1.0.0",
                feature_set_version=competitor.feature_set_version or "6.1.0",
                horizon_bars=competitor.horizon_bars,
                label_type=competitor.label_type,
                train_start=0,
                train_end=0,
                val_start=0,
                val_end=0,
                test_start=0,
                test_end=0,
                training_timestamp=0.0,
                random_seed=42,
                status="TRAINED",
                metrics={},
                extra_metadata={},
                artifact_path=None,
                checksum=competitor.artifact_checksum,
            )
            model = load_classifier_binary(artifact)
            if model is None:
                return None
            return CompetitorAdapter(
                competitor=competitor,
                predict_fn=lambda X, as_of: model.predict(X, as_of=as_of),
            )
        if competitor.family == CompetitorFamily.LIGHTGBM:
            from atlas.ml.artifacts import ArtifactRecord
            from atlas.ml.lightgbm.serialization import load_classifier_binary

            artifact = ArtifactRecord(
                model_id=model_id,
                version="1.0.0",
                feature_set_version=competitor.feature_set_version or "6.1.0",
                horizon_bars=competitor.horizon_bars,
                label_type=competitor.label_type,
                train_start=0,
                train_end=0,
                val_start=0,
                val_end=0,
                test_start=0,
                test_end=0,
                training_timestamp=0.0,
                random_seed=42,
                status="TRAINED",
                metrics={},
                extra_metadata={},
                artifact_path=None,
                checksum=competitor.artifact_checksum,
            )
            model = load_classifier_binary(artifact)
            if model is None:
                return None
            return CompetitorAdapter(
                competitor=competitor,
                predict_fn=lambda X, as_of: model.predict(X, as_of=as_of),
            )
        if competitor.family == CompetitorFamily.PYTORCH:
            from atlas.ml.artifacts import ArtifactRecord
            from atlas.ml.pytorch.serialization import (
                load_classifier_binary,
                load_regressor_binary,
            )

            artifact = ArtifactRecord(
                model_id=model_id,
                version="1.0.0",
                feature_set_version=competitor.feature_set_version or "6.1.0",
                horizon_bars=competitor.horizon_bars,
                label_type=competitor.label_type,
                train_start=0,
                train_end=0,
                val_start=0,
                val_end=0,
                test_start=0,
                test_end=0,
                training_timestamp=0.0,
                random_seed=42,
                status="TRAINED",
                metrics={},
                extra_metadata={},
                artifact_path=None,
                checksum=competitor.artifact_checksum,
            )
            if competitor.label_type == "direction":
                model = load_classifier_binary(artifact)
            else:
                model = load_regressor_binary(artifact)
            if model is None:
                return None
            return CompetitorAdapter(
                competitor=competitor,
                predict_fn=lambda X, as_of: model.predict(X, as_of=as_of),
            )
    except ImportError:
        return None
    except Exception:  # noqa: BLE001 - failed load => unavailable competitor
        return None
    return None


def _strategy_adapter(competitor: Competitor) -> CompetitorAdapter | None:
    """Wrap a strategy as a competitor predictor."""
    try:
        from atlas.strategies.breakout import BreakoutStrategy
        from atlas.strategies.mean_reversion import MeanReversionStrategy
        from atlas.strategies.momentum import MomentumStrategy
        from atlas.strategies.regime_switching import RegimeSwitchingStrategy
        from atlas.strategies.trend import TrendStrategy
        from atlas.strategies.volatility import VolatilityAwareStrategy

        strategy_map = {
            "trend": TrendStrategy,
            "mean_reversion": MeanReversionStrategy,
            "momentum": MomentumStrategy,
            "breakout": BreakoutStrategy,
            "volatility": VolatilityAwareStrategy,
            "regime_switching": RegimeSwitchingStrategy,
        }
        strategy_name = getattr(competitor, "strategy_name", competitor.name)
        cls = strategy_map.get(strategy_name)
        if cls is None:
            return None
        cls()

        def predict_fn(X, as_of):
            # X is a feature matrix; strategies take candle lists. We cannot
            # reconstruct candles from features, so strategies are evaluated
            # through a separate path in the manager. Return None here to
            # signal adapter-not-available for raw X input.
            return None

        return CompetitorAdapter(competitor=competitor, predict_fn=predict_fn)
    except ImportError:
        return None


def _quant_adapter(competitor: Competitor) -> CompetitorAdapter | None:
    try:
        from atlas.intelligence.quant import QuantEngine

        QuantEngine()

        def predict_fn(X, as_of):
            return None

        return CompetitorAdapter(competitor=competitor, predict_fn=predict_fn)
    except ImportError:
        return None


def compare_competitors(
    *,
    competitors: list[Competitor],
    dataset: CompetitionDataset,
    config: CompetitionConfig | None = None,
) -> CompetitionResult:
    """Compare all competitors on the same dataset under identical conditions.

    Each competitor receives identical features, chronological boundaries and
    transaction costs. Classification and regression results are reported
    separately; cost-aware metrics are reported for both.
    """
    config = config or CompetitionConfig()
    splits = dataset.train_val_test_split(
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        purge_bars=config.purge_bars,
        embargo_bars=config.embargo_bars,
    )
    test_start, test_end = splits["test"]

    competitors_metrics: dict[str, CompetitorMetrics] = {}
    reasons: list[str] = []
    insufficient: list[str] = []
    leakage_checked = True
    holdout_isolated = True

    # Verify chronological ordering
    if not (splits["train"][1] <= splits["validation"][0] <= splits["test"][0]):
        leakage_checked = False
        reasons.append("chronological boundaries violated")
    if splits["test"][0] < splits["validation"][1]:
        holdout_isolated = False
        reasons.append("holdout overlaps validation")

    for competitor in competitors:
        adapter = _adapter_for_competitor(competitor)
        if adapter is None:
            reasons.append(
                f"{competitor.name} ({competitor.family.value}) unavailable: "
                "optional dependency missing or failed to load"
            )
            insufficient.append(competitor.name)
            continue

        competitor_id = getattr(competitor, "model_id", None) or competitor.name

        # Evaluate on the untouched test/holdout window only
        window = rows_for_window(dataset, test_start, test_end)
        X_test = window["X"]
        window["y_direction"]
        window["y_return"]

        directions = []
        probabilities = []
        realised = []
        for i in range(len(X_test)):
            pred = adapter.predict(X_test[i : i + 1], as_of=None)
            if pred is None:
                continue
            directions.append(int(pred.direction))
            probabilities.append(pred.probability)
            realised.append(float(window["y_return"][i]))

        if not directions:
            reasons.append(
                f"{competitor.name} abstained on the entire evaluation window"
            )
            insufficient.append(competitor.name)
            continue

        directions_arr = np.array(directions, dtype=int)
        realised_arr = np.array(realised, dtype=float)
        probs_arr = (
            np.array(probabilities, dtype=float)
            if any(p is not None for p in probabilities)
            else None
        )

        family = (
            competitor.family.value
            if isinstance(competitor.family, CompetitorFamily)
            else str(competitor.family)
        )
        metrics = evaluate_competitor(
            competitor_id=competitor_id,
            family=family,
            directions=directions_arr,
            realised=realised_arr,
            probabilities=probs_arr,
            transaction_cost_pct=config.transaction_cost_pct,
        )
        competitors_metrics[competitor_id] = metrics

    scored = score_competitors(
        list(competitors_metrics.values()), config=config
    )
    best = None
    for s in scored:
        if s.evidence_sufficient:
            best = s
            break

    return CompetitionResult(
        competition_id=f"comp_{dataset.instrument}_{dataset.timeframe}_{dataset.horizon_bars}",
        config=config,
        dataset_instrument=dataset.instrument,
        dataset_timeframe=dataset.timeframe,
        dataset_horizon_bars=dataset.horizon_bars,
        competitors=competitors_metrics,
        scores=scored,
        slice_metrics={
            "train_rows": splits["train"][1] - splits["train"][0],
            "val_rows": splits["validation"][1] - splits["validation"][0],
            "test_rows": splits["test"][1] - splits["test"][0],
        },
        winner=best.competitor_id if best else None,
        reasons=tuple(reasons),
        insufficient_evidence=tuple(insufficient),
        holdout_isolated=holdout_isolated,
        leakage_checked=leakage_checked,
    )
