from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

from atlas.data.ingestion import MarketDataService
from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
from atlas.intelligence.ensemble import IntelligenceOrchestrator
from atlas.ledger import LedgerService, LedgerStore
from atlas.paper import PaperExecutionEngine, PaperStore
from atlas.risk import RiskConfig, RiskGate

from .models import (
    CycleEvent,
    CycleRecord,
    CycleStatus,
    SessionConfig,
    SessionRecord,
    SessionStatus,
)
from .store import OrchestrationStore, OrchestrationStoreError


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class OrchestratorError(RuntimeError):
    pass


class OrchestratorService:
    """Paper-only autonomous orchestration over existing ATLAS components."""

    def __init__(
        self,
        *,
        store: OrchestrationStore,
        market_data: MarketDataService | None = None,
        ledger_service: LedgerService | None = None,
        execution_service: PaperExecutionIntegrationService | None = None,
        paper_engine: PaperExecutionEngine | None = None,
        orchestrator: IntelligenceOrchestrator | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.market_data = market_data
        self.ledger_service = ledger_service
        self.execution_service = execution_service
        self.paper_engine = paper_engine
        self.orchestrator = orchestrator or IntelligenceOrchestrator()
        self.now_fn = now_fn or (lambda: datetime.now(UTC))
        self._active = False

    @classmethod
    def from_paths(
        cls,
        *,
        orchestration_db: str = "data/orchestration/orchestration.db",
        ledger_db: str = "data/ledger/predictions.db",
        execution_db: str = "data/execution/executions.db",
        paper_db: str = "data/paper/paper.db",
        adapters: dict[str, Any] | None = None,
        risk_config: RiskConfig | None = None,
        market_data: MarketDataService | None = None,
    ) -> OrchestratorService:
        store = OrchestrationStore(orchestration_db)
        ledger = LedgerService(LedgerStore(ledger_db))
        paper_engine = PaperExecutionEngine(PaperStore(paper_db))
        execution = PaperExecutionIntegrationService(
            execution_store=ExecutionStore(execution_db),
            paper_engine=paper_engine,
            ledger_service=ledger,
            risk_gate=RiskGate(risk_config or RiskConfig()),
            risk_config=risk_config,
        )
        market = market_data if market_data is not None else (MarketDataService(adapters=adapters or {}, store=None) if adapters is not None else None)
        return cls(store=store, market_data=market, ledger_service=ledger, execution_service=execution, paper_engine=paper_engine)

    # ------------------------------------------------------------------
    def start_session(self, config: SessionConfig | dict[str, Any]) -> SessionRecord:
        cfg = self._normalize_config(config)
        if not cfg.account_id:
            raise OrchestratorError("account_id is required")
        if not cfg.symbols:
            raise OrchestratorError("at least one symbol is required")
        if self.paper_engine is None:
            raise OrchestratorError("paper engine is required")
        # Require explicit existing paper account
        self.paper_engine.get_account(cfg.account_id)
        now = self._now().isoformat()
        rec = SessionRecord(
            session_id=_id("sess"),
            account_id=cfg.account_id,
            status=SessionStatus.RUNNING,
            config=asdict(cfg) | {"symbols": list(cfg.symbols)},
            created_at=now,
            updated_at=now,
            started_at=now,
            metadata={"paper_only": True},
        )
        self.store.insert_session(rec)
        return rec

    def stop_session(self, session_id: str, *, reason: str = "stopped") -> SessionRecord:
        rec = self._require_session(session_id)
        now = self._now().isoformat()
        rec = replace(rec, status=SessionStatus.STOPPED, updated_at=now, stopped_at=now, metadata={**rec.metadata, "stop_reason": reason})
        self.store.update_session(rec)
        return rec

    def pause_session(self, session_id: str) -> SessionRecord:
        rec = self._require_session(session_id)
        rec = replace(rec, status=SessionStatus.PAUSED, updated_at=self._now().isoformat())
        self.store.update_session(rec)
        return rec

    def resume_session(self, session_id: str) -> SessionRecord:
        rec = self._require_session(session_id)
        if self.paper_engine is None:
            raise OrchestratorError("paper engine is required")
        self.paper_engine.get_account(rec.account_id)
        rec = replace(rec, status=SessionStatus.RUNNING, updated_at=self._now().isoformat(), stopped_at=None)
        self.store.update_session(rec)
        return rec

    def get_session(self, session_id: str) -> SessionRecord | None:
        return self.store.get_session(session_id)

    def list_sessions(self) -> list[SessionRecord]:
        return self.store.list_sessions()

    def list_cycles(self, *, session_id: str | None = None) -> list[CycleRecord]:
        return self.store.list_cycles(session_id=session_id)

    def get_cycle(self, cycle_id: str) -> CycleRecord | None:
        return self.store.get_cycle(cycle_id)

    def inspect_cycle(self, cycle_id: str) -> dict[str, Any]:
        cycle = self.store.get_cycle(cycle_id)
        if cycle is None:
            raise OrchestratorError(f"cycle not found: {cycle_id}")
        events = self.store.list_events(cycle_id)
        execution = None
        if cycle.execution_id and self.execution_service is not None:
            try:
                execution = self.execution_service.get_execution(cycle.execution_id)
            except Exception:  # noqa: BLE001
                execution = None
        prediction = None
        if cycle.prediction_id and self.ledger_service is not None:
            try:
                prediction = self.ledger_service.get_prediction(cycle.prediction_id)
            except Exception:  # noqa: BLE001
                prediction = None
        links = []
        if cycle.prediction_id and self.ledger_service is not None:
            try:
                links = self.ledger_service.store.list_links(cycle.prediction_id)
            except Exception:  # noqa: BLE001
                links = []
        return {
            "cycle": asdict(cycle) | {"status": cycle.status.value},
            "events": [asdict(e) for e in events],
            "execution": (asdict(execution) | {"status": execution.status.value}) if execution is not None else None,
            "prediction": (asdict(prediction) | {"status": prediction.status.value if hasattr(prediction.status, "value") else str(prediction.status), "prediction_type": prediction.prediction_type.value if hasattr(prediction.prediction_type, "value") else str(prediction.prediction_type)}) if prediction is not None else None,
            "ledger_links": [asdict(x) for x in links],
        }

    # ------------------------------------------------------------------
    def run_cycle(self, session_id: str, *, symbol: str | None = None, candles: list[Any] | None = None) -> CycleRecord:
        session = self._require_session(session_id)
        if session.status != SessionStatus.RUNNING:
            raise OrchestratorError(f"session is not running: {session.status.value}")
        cfg = SessionConfig(**{**session.config, "symbols": tuple(session.config.get("symbols", []))})
        symbols = [symbol] if symbol else list(cfg.symbols)
        if not symbols:
            raise OrchestratorError("no symbols configured")
        # one cycle record per call; if multiple symbols requested, run sequentially and return last
        last: CycleRecord | None = None
        for sym in symbols:
            last = self._run_symbol_cycle(session, cfg, sym, candles=candles)
        assert last is not None
        return last

    def run_session(self, session_id: str, *, max_cycles: int | None = None, stop_when: Callable[[], bool] | None = None, sleep_fn: Callable[[int], None] | None = None) -> list[CycleRecord]:
        out: list[CycleRecord] = []
        limit = max_cycles
        while True:
            session = self._require_session(session_id)
            if session.status == SessionStatus.STOPPED:
                break
            if session.status == SessionStatus.PAUSED:
                break
            if stop_when and stop_when():
                break
            if limit is not None and len(out) >= limit:
                break
            cfg = self._session_config(session)
            for sym in cfg.symbols:
                if stop_when and stop_when():
                    return out
                session = self._require_session(session_id)
                if session.status != SessionStatus.RUNNING:
                    return out
                out.append(self._run_symbol_cycle(session, cfg, sym))
                session = self._require_session(session_id)
                if session.status != SessionStatus.RUNNING:
                    return out
            if limit is not None and len(out) >= limit:
                break
            cfg = self._session_config(session)
            if sleep_fn is not None and cfg.interval_seconds > 0:
                sleep_fn(cfg.interval_seconds)
            if limit is None and (stop_when is None):
                # safety: no uncontrolled infinite loop in library call without stop condition
                break
        return out

    # ------------------------------------------------------------------
    def _run_symbol_cycle(self, session: SessionRecord, cfg: SessionConfig, symbol: str, *, candles: list[Any] | None = None) -> CycleRecord:
        if self.store.has_active_cycle(account_id=session.account_id, symbol=symbol, timeframe=cfg.timeframe):
            raise OrchestratorError(f"active cycle already exists for {session.account_id}/{symbol}/{cfg.timeframe}")
        now = self._now()
        cycle = CycleRecord(
            cycle_id=_id("cyc"),
            session_id=session.session_id,
            account_id=session.account_id,
            symbol=symbol,
            timeframe=cfg.timeframe,
            status=CycleStatus.RUNNING,
            started_at=now.isoformat(),
            data_source=cfg.data_source,
            metadata={"paper_only": True},
        )
        self.store.insert_cycle(cycle)
        self._event(cycle.cycle_id, "CYCLE_STARTED", {"symbol": symbol, "timeframe": cfg.timeframe})
        try:
            result = self._execute_cycle(cycle, cfg, candles=candles, now=now)
        except Exception as e:  # noqa: BLE001
            latest = self.store.get_cycle(cycle.cycle_id) or cycle
            result = self._finish(latest, CycleStatus.FAILED, reason=f"cycle_error:{e}", now=self._now())
            self._event(cycle.cycle_id, "CYCLE_FAILED", {"error": str(e)})
        self._update_session_after_cycle(session.session_id, result)
        return result

    def _execute_cycle(self, cycle: CycleRecord, cfg: SessionConfig, *, candles: list[Any] | None, now: datetime) -> CycleRecord:
        # Stage 1: market data
        data_candles = list(candles) if candles is not None else self._fetch_candles(cfg, cycle.symbol)
        if not data_candles:
            return self._finish(cycle, CycleStatus.SKIPPED, reason="no_market_data", now=self._now())
        data_err = self._validate_candles(data_candles)
        if data_err is not None:
            return self._finish(cycle, CycleStatus.REJECTED, reason=f"data_invalid:{data_err}", now=self._now())
        last = data_candles[-1]
        if getattr(last, "symbol", None) not in (None, "", cycle.symbol):
            return self._finish(cycle, CycleStatus.REJECTED, reason="data_symbol_mismatch", now=self._now())
        last_ts = last.timestamp if last.timestamp.tzinfo else last.timestamp.replace(tzinfo=UTC)
        age = (now.astimezone(UTC) - last_ts.astimezone(UTC)).total_seconds()
        if cfg.max_staleness_seconds is not None and age > cfg.max_staleness_seconds:
            return self._finish(cycle, CycleStatus.REJECTED, reason=f"stale_data:{age:.0f}s", now=self._now(), decision_candle_timestamp=last_ts.isoformat())
        self._event(cycle.cycle_id, "DATA_VALIDATED", {"candles": len(data_candles), "last_ts": last_ts.isoformat()})

        # Stage 2: prediction
        if self.orchestrator is None:
            return self._finish(cycle, CycleStatus.FAILED, reason="orchestrator_unavailable", now=self._now())
        pred = self.orchestrator.analyze(data_candles)
        # enforce decision timestamp/bar integrity from actual last candle
        decision_candle_ts = last_ts.isoformat()
        prediction_id = None
        if self.ledger_service is not None:
            rec = self.ledger_service.record_prediction({
                "instrument": cycle.symbol,
                "asset_class": getattr(last, "asset_class", "unknown") or "unknown",
                "timeframe": cycle.timeframe,
                "direction": pred.direction,
                "prediction_type": "classification",
                "predicted_probability": pred.probability,
                "predicted_confidence": pred.confidence,
                "model_family": "intelligence_ensemble",
                "model_id": pred.engine,
                "model_version": "v1",
                "feature_schema": ["ensemble"],
                "feature_ordering": ["ensemble"],
                "feature_snapshot": {"probability": pred.probability, "confidence": pred.confidence, "direction": pred.direction, **{k: float(v) for k, v in (pred.diagnostics or {}).items() if isinstance(v, (int, float))}},
                "decision_timestamp": now.isoformat(),
                "prediction_timestamp": now.isoformat(),
                "decision_candle_timestamp": decision_candle_ts,
                "decision_bar_index": len(data_candles) - 1,
                "horizon_bars": cfg.horizon_bars,
                "intended_target_definition": f"directional_outcome_h{cfg.horizon_bars}",
                "data_source": cfg.data_source,
            })
            prediction_id = rec.prediction_id
        # persist partial progress for audit/recovery
        cycle = replace(cycle, prediction_id=prediction_id, decision_timestamp=now.isoformat(), decision_candle_timestamp=decision_candle_ts)
        self.store.update_cycle(cycle)
        self._event(cycle.cycle_id, "PREDICTION_RECORDED", {"prediction_id": prediction_id, "direction": pred.direction, "confidence": pred.confidence})

        # Stage 3: abstain/no-op
        if pred.direction == 0 or pred.confidence < cfg.min_confidence or abs(pred.probability - 0.5) < cfg.min_probability_edge:
            return self._finish(cycle, CycleStatus.COMPLETED, reason="no_actionable_prediction", prediction_id=prediction_id, decision_timestamp=now.isoformat(), decision_candle_timestamp=decision_candle_ts, now=self._now())

        # Stage 4: proposal
        proposal = self._build_proposal(cfg=cfg, cycle=cycle, prediction=pred, candles=data_candles, now=now, prediction_id=prediction_id)
        if proposal is None:
            return self._finish(cycle, CycleStatus.REJECTED, reason="proposal_invalid", prediction_id=prediction_id, decision_timestamp=now.isoformat(), decision_candle_timestamp=decision_candle_ts, now=self._now())

        # Stage 5: execute through RiskGate+paper integration
        if self.execution_service is None:
            return self._finish(cycle, CycleStatus.FAILED, reason="execution_service_unavailable", prediction_id=prediction_id, proposal_id=proposal["proposal_id"], decision_timestamp=now.isoformat(), decision_candle_timestamp=decision_candle_ts, now=self._now())
        exec_rec = self.execution_service.submit_proposal(proposal, candles=data_candles, max_staleness_seconds=cfg.max_staleness_seconds, now=now)
        status = CycleStatus.COMPLETED
        reason = exec_rec.status.value
        if exec_rec.order_id is None and exec_rec.status.value in {"RISK_REJECTED", "ACCOUNT_REJECTED", "DATA_REJECTED", "PREDICTION_REJECTED"}:
            status = CycleStatus.REJECTED
        elif exec_rec.order_id is None and exec_rec.status.value not in {"ORDER_ACCEPTED", "ORDER_PARTIALLY_FILLED", "ORDER_FILLED"}:
            status = CycleStatus.FAILED
        return self._finish(cycle, status, reason=reason, prediction_id=prediction_id, proposal_id=proposal["proposal_id"], execution_id=exec_rec.execution_id, order_id=exec_rec.order_id, risk_decision_id=exec_rec.risk_decision_id, decision_timestamp=now.isoformat(), decision_candle_timestamp=decision_candle_ts, now=self._now(), metadata={"execution_status": exec_rec.status.value, "risk_reason": exec_rec.risk_reason})


    def _validate_candles(self, candles: list[Any]) -> str | None:
        prev_ts = None
        for c in candles:
            if not hasattr(c, "is_valid") or not c.is_valid():
                return "invalid candle OHLC/timestamp"
            ts = c.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            if prev_ts is not None and ts <= prev_ts:
                return "non-chronological candles"
            prev_ts = ts
        return None
    def _build_proposal(self, *, cfg: SessionConfig, cycle: CycleRecord, prediction: Any, candles: list[Any], now: datetime, prediction_id: str | None) -> dict[str, Any] | None:
        last = candles[-1]
        price = float(last.close)
        if price <= 0:
            return None
        # deterministic stop based on ATR-like range
        lookback = max(2, cfg.stop_atr_lookback)
        window = candles[-lookback:] if len(candles) >= lookback else candles
        trs = []
        prev_close = float(window[0].close)
        for c in window:
            tr = max(float(c.high) - float(c.low), abs(float(c.high) - prev_close), abs(float(c.low) - prev_close))
            trs.append(tr)
            prev_close = float(c.close)
        atr = sum(trs) / len(trs) if trs else price * 0.01
        stop_dist = max(atr * cfg.stop_atr_mult, price * 0.001)
        side = "buy" if prediction.direction > 0 else "sell"
        if side == "buy":
            stop = price - stop_dist
            tp = price + (stop_dist * cfg.take_profit_r_multiple)
        else:
            stop = price + stop_dist
            tp = price - (stop_dist * cfg.take_profit_r_multiple)
        if stop <= 0 or tp <= 0:
            return None
        # conservative quantity from risk config and account equity
        if self.paper_engine is None:
            return None
        try:
            account = self.paper_engine.get_account(cycle.account_id)
        except Exception:  # noqa: BLE001
            return None
        risk_budget = float(account.total_equity) * float(cfg.risk_per_trade_pct)
        qty = risk_budget / stop_dist
        # cap by available cash (rough) and minimum
        max_qty_cash = float(account.available_balance) / price if price > 0 else 0.0
        qty = min(qty, max_qty_cash * 0.99)
        if qty <= 0:
            return None
        qty = round(qty, 6)
        if qty <= 0:
            return None
        proposal_id = f"prop_{uuid.uuid5(uuid.NAMESPACE_URL, cycle.cycle_id + '|' + (prediction_id or 'nopred')).hex[:16]}"
        return {
            "proposal_id": proposal_id,
            "prediction_id": prediction_id,
            "account_id": cycle.account_id,
            "symbol": cycle.symbol,
            "side": side,
            "quantity": qty,
            "order_type": "market",
            "reference_price": price,
            "stop_loss_price": round(stop, 8),
            "take_profit_price": round(tp, 8),
            "rationale": f"orchestrator:{prediction.engine} {prediction.rationale}",
            "metadata": {"cycle_id": cycle.cycle_id, "session_id": cycle.session_id, "decision_candle_timestamp": last.timestamp.isoformat()},
        }

    def _fetch_candles(self, cfg: SessionConfig, symbol: str) -> list[Any]:
        if self.market_data is None:
            raise OrchestratorError("market data service unavailable")
        result = self.market_data.fetch(symbol, timeframe=cfg.timeframe, bars=cfg.bars, persist=False)
        candles = list(result.candles or [])
        if not candles:
            if result.error:
                raise OrchestratorError(result.error)
            return []
        if result.error:
            raise OrchestratorError(result.error)
        # if report exists and is not usable, treat as invalid
        report = getattr(result, "report", None)
        if report is not None and hasattr(report, "usable") and not report.usable:
            raise OrchestratorError("market data invalid")
        return candles

    def _finish(self, cycle: CycleRecord, status: CycleStatus, *, reason: str | None = None, prediction_id: str | None = None, proposal_id: str | None = None, execution_id: str | None = None, order_id: str | None = None, risk_decision_id: str | None = None, decision_timestamp: str | None = None, decision_candle_timestamp: str | None = None, now: datetime | None = None, metadata: dict[str, Any] | None = None) -> CycleRecord:
        end = (now or self._now())
        start = datetime.fromisoformat(cycle.started_at)
        if start.tzinfo is None:
            start = start.replace(tzinfo=UTC)
        duration_ms = int((end.astimezone(UTC) - start.astimezone(UTC)).total_seconds() * 1000)
        rec = replace(
            cycle,
            status=status,
            completed_at=end.astimezone(UTC).isoformat(),
            duration_ms=duration_ms,
            reason=reason,
            prediction_id=prediction_id or cycle.prediction_id,
            proposal_id=proposal_id or cycle.proposal_id,
            execution_id=execution_id or cycle.execution_id,
            order_id=order_id or cycle.order_id,
            risk_decision_id=risk_decision_id or cycle.risk_decision_id,
            decision_timestamp=decision_timestamp or cycle.decision_timestamp,
            decision_candle_timestamp=decision_candle_timestamp or cycle.decision_candle_timestamp,
            metadata={**cycle.metadata, **(metadata or {})},
        )
        self.store.update_cycle(rec)
        self._event(rec.cycle_id, f"CYCLE_{status.value}", {"reason": reason})
        return rec

    def _update_session_after_cycle(self, session_id: str, cycle: CycleRecord) -> None:
        session = self._require_session(session_id)
        success = cycle.status in {CycleStatus.COMPLETED, CycleStatus.REJECTED, CycleStatus.SKIPPED}
        failed = cycle.status in {CycleStatus.FAILED, CycleStatus.INTERRUPTED}
        session = replace(
            session,
            updated_at=self._now().isoformat(),
            last_cycle_id=cycle.cycle_id,
            cycle_count=session.cycle_count + 1,
            success_count=session.success_count + (1 if success else 0),
            failure_count=session.failure_count + (1 if failed else 0),
        )
        self.store.update_session(session)

    def _event(self, cycle_id: str, event_type: str, payload: dict[str, Any]) -> None:
        try:
            self.store.insert_event(CycleEvent(event_id=_id("evt"), cycle_id=cycle_id, event_type=event_type, timestamp=self._now().isoformat(), payload=payload))
        except Exception:  # noqa: BLE001
            return

    def recover(self) -> dict[str, Any]:
        """Mark interrupted running cycles and reconcile executions. No order resubmission."""
        interrupted = 0
        reconciled = 0
        for cycle in self.store.list_cycles():
            if cycle.status == CycleStatus.RUNNING:
                self.store.update_cycle(replace(cycle, status=CycleStatus.INTERRUPTED, completed_at=self._now().isoformat(), reason="interrupted_restart"))
                interrupted += 1
            if cycle.execution_id and self.execution_service is not None:
                try:
                    self.execution_service.get_execution(cycle.execution_id)
                    reconciled += 1
                except Exception:  # noqa: BLE001,S110
                    pass
        if self.execution_service is not None:
            try:
                self.execution_service.reconcile()
            except Exception:  # noqa: BLE001,S110
                pass
        # mark running sessions as paused/stopped? keep conservative: mark as PAUSED with note
        paused_sessions = 0
        for session in self.store.list_sessions():
            if session.status == SessionStatus.RUNNING:
                self.store.update_session(replace(session, status=SessionStatus.PAUSED, updated_at=self._now().isoformat(), metadata={**session.metadata, "recovery_note": "paused_after_restart; manual resume required"}))
                paused_sessions += 1
        return {"interrupted_cycles": interrupted, "reconciled_cycles": reconciled, "paused_sessions": paused_sessions}

    def status(self, session_id: str) -> dict[str, Any]:
        session = self._require_session(session_id)
        cycles = self.store.list_cycles(session_id=session_id)
        return {
            "session": asdict(session) | {"status": session.status.value},
            "cycles": len(cycles),
            "running": sum(1 for c in cycles if c.status == CycleStatus.RUNNING),
            "completed": sum(1 for c in cycles if c.status == CycleStatus.COMPLETED),
            "rejected": sum(1 for c in cycles if c.status == CycleStatus.REJECTED),
            "failed": sum(1 for c in cycles if c.status in {CycleStatus.FAILED, CycleStatus.INTERRUPTED}),
            "last_cycle_id": session.last_cycle_id,
        }

    def health(self) -> dict[str, Any]:
        sessions = self.store.list_sessions()
        cycles = self.store.list_cycles()
        return {
            "paper_only": True,
            "sessions_total": len(sessions),
            "sessions_running": sum(1 for s in sessions if s.status == SessionStatus.RUNNING),
            "sessions_paused": sum(1 for s in sessions if s.status == SessionStatus.PAUSED),
            "cycles_total": len(cycles),
            "cycles_running": sum(1 for c in cycles if c.status == CycleStatus.RUNNING),
            "cycles_interrupted": sum(1 for c in cycles if c.status == CycleStatus.INTERRUPTED),
            "cycles_failed": sum(1 for c in cycles if c.status == CycleStatus.FAILED),
            "last_cycle_id": cycles[-1].cycle_id if cycles else None,
        }

    def _normalize_config(self, config: SessionConfig | dict[str, Any]) -> SessionConfig:
        if isinstance(config, SessionConfig):
            return config
        data = dict(config)
        data["symbols"] = tuple(data.get("symbols") or [])
        return SessionConfig(**data)

    def _session_config(self, session: SessionRecord) -> SessionConfig:
        return SessionConfig(**{**session.config, "symbols": tuple(session.config.get("symbols", []))})

    def _require_session(self, session_id: str) -> SessionRecord:
        rec = self.store.get_session(session_id)
        if rec is None:
            raise OrchestrationStoreError(f"session not found: {session_id}")
        return rec

    def _now(self) -> datetime:
        return self.now_fn().astimezone(UTC)
