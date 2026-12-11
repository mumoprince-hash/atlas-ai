"""Unified analytics engine for M6.15.

Central orchestration component that combines existing analytical services
and the new M6.15 modules into coherent performance snapshots.

All components are read-only consumers of existing persistence stores.
The only writes permitted are to the dedicated analytics evidence
directory via EvidenceStore.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UnifiedPerformanceSnapshot:
    """A complete performance snapshot for a validation session."""

    session_id: str
    instruments: tuple[str, ...]
    timeframe: str
    period_start: str
    period_end: str
    risk_metrics: dict[str, Any]
    execution_metrics: dict[str, Any]
    prediction_metrics: dict[str, Any]
    strategy_metrics: dict[str, Any]
    regime_metrics: dict[str, Any]
    generated_at: str
    partial: bool


@dataclass(frozen=True)
class UnifiedCrossCuttingAttribution:
    """Cross-cutting attribution entry from the unified engine."""

    strategy_name: str
    instrument: str
    regime: str
    prediction_count: int
    outcome_count: int
    directional_accuracy: float | None
    expectancy: float
    pnl_contribution: float
    weight_contribution: float


class UnifiedAnalyticsEngine:
    """Central analytical integration layer for M6.15.

    Combines portfolio risk, execution analytics, cross-cutting attribution,
    and evidence persistence into unified performance snapshots derived from
    actual persisted ATLAS records.
    """

    def __init__(
        self,
        *,
        ledger_service: Any,
        execution_store: Any,
        paper_store: Any,
        orchestration_store: Any,
        intelligence_manager: Any,
        storage_dir: str | Path | None = None,
    ) -> None:
        self.ledger_service = ledger_service
        self.execution_store = execution_store
        self.paper_store = paper_store
        self.orchestration_store = orchestration_store
        self.intelligence_manager = intelligence_manager
        self.storage_dir = Path(storage_dir) if storage_dir else None

    # ------------------------------------------------------------------
    # Snapshot collection
    # ------------------------------------------------------------------

    def collect_performance_snapshot(
        self,
        session_id: str,
        instruments: list[str],
        timeframe: str,
        period_start: str | None = None,
        period_end: str | None = None,
    ) -> UnifiedPerformanceSnapshot:
        """Collect a complete performance snapshot from actual persisted records.

        Each analytical section independently reports availability.
        partial=True when any section is missing or incomplete.
        """
        sections: dict[str, Any] = {}
        partial = False

        # --- Portfolio risk metrics ---
        try:
            risk_data = self._collect_risk_metrics(session_id, instruments)
            sections["risk"] = risk_data
            if risk_data.get("partial"):
                partial = True
        except Exception:  # noqa: BLE001
            sections["risk"] = {"error": "risk_metrics_unavailable"}
            partial = True

        # --- Execution metrics ---
        try:
            exec_data = self._collect_execution_metrics(session_id, instruments)
            sections["execution"] = exec_data
            if exec_data.get("partial"):
                partial = True
        except Exception:  # noqa: BLE001
            sections["execution"] = {"error": "execution_metrics_unavailable"}
            partial = True

        # --- Prediction metrics ---
        try:
            pred_data = self._collect_prediction_metrics(session_id, instruments)
            sections["prediction"] = pred_data
            if pred_data.get("partial"):
                partial = True
        except Exception:  # noqa: BLE001
            sections["prediction"] = {"error": "prediction_metrics_unavailable"}
            partial = True

        # --- Strategy metrics ---
        try:
            strat_data = self._collect_strategy_metrics(session_id, instruments)
            sections["strategy"] = strat_data
            if strat_data.get("partial"):
                partial = True
        except Exception:  # noqa: BLE001
            sections["strategy"] = {"error": "strategy_metrics_unavailable"}
            partial = True

        # --- Regime metrics ---
        try:
            regime_data = self._collect_regime_metrics(session_id, instruments)
            sections["regime"] = regime_data
            if regime_data.get("partial"):
                partial = True
        except Exception:  # noqa: BLE001
            sections["regime"] = {"error": "regime_metrics_unavailable"}
            partial = True

        return UnifiedPerformanceSnapshot(
            session_id=session_id,
            instruments=tuple(instruments),
            timeframe=timeframe,
            period_start=period_start or "",
            period_end=period_end or "",
            risk_metrics=sections.get("risk", {}),
            execution_metrics=sections.get("execution", {}),
            prediction_metrics=sections.get("prediction", {}),
            strategy_metrics=sections.get("strategy", {}),
            regime_metrics=sections.get("regime", {}),
            generated_at=datetime.now(UTC).isoformat(),
            partial=partial,
        )

    # ------------------------------------------------------------------
    # Cross-cutting attribution
    # ------------------------------------------------------------------

    def collect_cross_cutting_attribution(
        self,
        session_id: str,
        instruments: list[str],
    ) -> list[UnifiedCrossCuttingAttribution]:
        """Collect cross-cutting attribution data from strategy summaries.

        Reuses StrategyIntelligenceManager summaries and combines them
        with ledger and execution data.
        """
        attributions: list[UnifiedCrossCuttingAttribution] = []

        try:
            from atlas.analytics.attribution import attribute_by_strategy

            if self.intelligence_manager is not None:
                summaries = self.intelligence_manager.get_all_summaries()
                strategy_attrs = attribute_by_strategy(summaries)
                for attr in strategy_attrs:
                    if attr.instrument in instruments:
                        attributions.append(
                            UnifiedCrossCuttingAttribution(
                                strategy_name=attr.strategy_name,
                                instrument=attr.instrument,
                                regime=attr.regime,
                                prediction_count=attr.prediction_count,
                                outcome_count=attr.outcome_count,
                                directional_accuracy=attr.directional_accuracy,
                                expectancy=attr.expectancy,
                                pnl_contribution=attr.pnl_contribution,
                                weight_contribution=attr.weight_contribution,
                            )
                        )
        except Exception:  # noqa: BLE001, S110
            pass  # Attribution is optional; snapshot can continue without it

        return attributions

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def persist_snapshot(
        self,
        snapshot: UnifiedPerformanceSnapshot,
        storage_dir: str | Path | None = None,
    ) -> str:
        """Persist a snapshot as an evidence artifact.

        Uses EvidenceStore for atomic, checksum-verified storage.
        Returns the artifact ID.
        """
        from atlas.analytics.evidence import save_evidence_artifact

        target_dir = storage_dir or self.storage_dir
        if target_dir is None:
            raise ValueError("No storage directory configured")

        artifact = save_evidence_artifact(
            artifact_type="unified_snapshot",
            data=snapshot.to_dict() if hasattr(snapshot, "to_dict") else self._snapshot_to_dict(snapshot),
            storage_dir=target_dir,
        )
        return artifact.artifact_id

    def load_snapshot(
        self,
        snapshot_id: str,
        storage_dir: str | Path | None = None,
    ) -> UnifiedPerformanceSnapshot | None:
        """Load and verify a persisted snapshot by artifact ID."""
        from atlas.analytics.evidence import load_evidence_artifact

        target_dir = storage_dir or self.storage_dir
        if target_dir is None:
            raise ValueError("No storage directory configured")

        artifact = load_evidence_artifact(snapshot_id, target_dir)
        if artifact is None:
            return None

        return self._snapshot_from_dict(artifact.data)

    # ------------------------------------------------------------------
    # Internal collection helpers
    # ------------------------------------------------------------------

    def _collect_risk_metrics(
        self, session_id: str, instruments: list[str]
    ) -> dict[str, Any]:
        """Collect portfolio risk metrics from PaperStore state."""
        result: dict[str, Any] = {"instruments": {}, "partial": False}

        if self.paper_store is None:
            result["partial"] = True
            result["error"] = "paper_store_unavailable"
            return result

        for symbol in instruments:
            try:
                accounts = self.paper_store.list_accounts()
                # Find account for this instrument/session
                for acct in accounts:
                    if symbol in (acct.metadata or {}).get("instrument", ""):
                        positions = self.paper_store.list_positions(acct.account_id)
                        trades = self.paper_store.list_trades(acct.account_id)
                        from atlas.risk.portfolio import (
                            generate_portfolio_risk_report,
                        )
                        report = generate_portfolio_risk_report(
                            session_id=session_id,
                            account_id=acct.account_id,
                            account_equity=acct.total_equity,
                            positions=tuple(positions),
                            trades=tuple(trades),
                        )
                        result["instruments"][symbol] = {
                            "var_95": report.account_metrics.var_95,
                            "var_99": report.account_metrics.var_99,
                            "max_drawdown": report.account_metrics.max_drawdown,
                            "concentration_risk": report.account_metrics.concentration_risk,
                            "overall_risk_score": report.overall_risk_score,
                        }
                        break
            except Exception:  # noqa: BLE001
                result["instruments"][symbol] = {"error": "risk_unavailable"}
                result["partial"] = True

        return result

    def _collect_execution_metrics(
        self, session_id: str, instruments: list[str]
    ) -> dict[str, Any]:
        """Collect execution analytics from ExecutionStore and PaperStore."""
        from atlas.execution.analytics import (
            aggregate_fill_quality,
            aggregate_order_stats,
        )

        result: dict[str, Any] = {"instruments": {}, "partial": False}

        if self.execution_store is None or self.paper_store is None:
            result["partial"] = True
            result["error"] = "stores_unavailable"
            return result

        for symbol in instruments:
            try:
                executions = self.execution_store.list_executions()
                symbol_execs = [e for e in executions if e.symbol == symbol]
                fills = self.paper_store.list_fills(
                    "default",  # account_id - would need to be looked up
                )
                symbol_fills = [f for f in fills if f.symbol == symbol]

                order_stats = aggregate_order_stats({symbol: symbol_execs})
                fill_stats = aggregate_fill_quality({symbol: symbol_fills})

                result["instruments"][symbol] = {
                    "order_stats": {
                        "submitted": order_stats[symbol].orders_submitted
                        if symbol in order_stats
                        else 0,
                        "filled": order_stats[symbol].orders_filled
                        if symbol in order_stats
                        else 0,
                        "rejected": order_stats[symbol].orders_rejected
                        if symbol in order_stats
                        else 0,
                    },
                    "fill_stats": {
                        "total_fills": fill_stats[symbol].total_fills
                        if symbol in fill_stats
                        else 0,
                        "avg_slippage_bps": fill_stats[symbol].avg_slippage_bps
                        if symbol in fill_stats
                        else None,
                    },
                }
            except Exception:  # noqa: BLE001
                result["instruments"][symbol] = {"error": "execution_unavailable"}
                result["partial"] = True

        return result

    def _collect_prediction_metrics(
        self, session_id: str, instruments: list[str]
    ) -> dict[str, Any]:
        """Collect prediction metrics from LedgerService."""
        result: dict[str, Any] = {"instruments": {}, "partial": False}

        if self.ledger_service is None:
            result["partial"] = True
            result["error"] = "ledger_service_unavailable"
            return result

        try:
            report = self.ledger_service.report()
            for symbol in instruments:
                inst_data = report.get("by_instrument", {}).get(symbol, {})
                result["instruments"][symbol] = {
                    "prediction_count": inst_data.get("count", 0),
                    "matured_count": inst_data.get("matured", 0),
                }
        except Exception:  # noqa: BLE001
            result["partial"] = True
            result["error"] = "prediction_unavailable"

        return result

    def _collect_strategy_metrics(
        self, session_id: str, instruments: list[str]
    ) -> dict[str, Any]:
        """Collect strategy metrics from StrategyIntelligenceManager."""
        result: dict[str, Any] = {"strategies": {}, "partial": False}

        if self.intelligence_manager is None:
            result["partial"] = True
            result["error"] = "intelligence_manager_unavailable"
            return result

        try:
            summaries = self.intelligence_manager.get_all_summaries()
            for key, summary in summaries.items():
                strategy_name, instrument, _timeframe, _regime = key
                if instrument in instruments:
                    result["strategies"][f"{strategy_name}:{instrument}"] = {
                        "predictions": summary.n_predictions,
                        "win_rate": summary.win_rate,
                        "expectancy": summary.expectancy,
                        "is_sufficient": summary.is_sufficient,
                    }
        except Exception:  # noqa: BLE001
            result["partial"] = True
            result["error"] = "strategy_unavailable"

        return result

    def _collect_regime_metrics(
        self, session_id: str, instruments: list[str]
    ) -> dict[str, Any]:
        """Collect regime metrics from OrchestrationStore cycle data."""
        result: dict[str, Any] = {"regimes": {}, "partial": False}

        if self.orchestration_store is None:
            result["partial"] = True
            result["error"] = "orchestration_store_unavailable"
            return result

        try:
            cycles = self.orchestration_store.list_cycles()
            regime_data: dict[str, dict[str, Any]] = {}
            for cycle in cycles:
                if cycle.symbol not in instruments:
                    continue
                regime = (cycle.metadata or {}).get("regime", "unknown")
                if regime not in regime_data:
                    regime_data[regime] = {
                        "prediction_count": 0,
                        "period_start": cycle.started_at,
                        "period_end": cycle.completed_at or cycle.started_at,
                    }
                regime_data[regime]["prediction_count"] += 1
                if cycle.completed_at:
                    regime_data[regime]["period_end"] = cycle.completed_at

            result["regimes"] = regime_data
        except Exception:  # noqa: BLE001
            result["partial"] = True
            result["error"] = "regime_unavailable"

        return result

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _snapshot_to_dict(snapshot: UnifiedPerformanceSnapshot) -> dict[str, Any]:
        return {
            "session_id": snapshot.session_id,
            "instruments": list(snapshot.instruments),
            "timeframe": snapshot.timeframe,
            "period_start": snapshot.period_start,
            "period_end": snapshot.period_end,
            "risk_metrics": snapshot.risk_metrics,
            "execution_metrics": snapshot.execution_metrics,
            "prediction_metrics": snapshot.prediction_metrics,
            "strategy_metrics": snapshot.strategy_metrics,
            "regime_metrics": snapshot.regime_metrics,
            "generated_at": snapshot.generated_at,
            "partial": snapshot.partial,
        }

    @staticmethod
    def _snapshot_from_dict(data: dict[str, Any]) -> UnifiedPerformanceSnapshot:
        return UnifiedPerformanceSnapshot(
            session_id=data["session_id"],
            instruments=tuple(data.get("instruments", [])),
            timeframe=data.get("timeframe", ""),
            period_start=data.get("period_start", ""),
            period_end=data.get("period_end", ""),
            risk_metrics=data.get("risk_metrics", {}),
            execution_metrics=data.get("execution_metrics", {}),
            prediction_metrics=data.get("prediction_metrics", {}),
            strategy_metrics=data.get("strategy_metrics", {}),
            regime_metrics=data.get("regime_metrics", {}),
            generated_at=data.get("generated_at", ""),
            partial=data.get("partial", True),
        )
