from __future__ import annotations

import json
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

from atlas.models import Side, TradeProposal
from atlas.paper import (
    OrderSide,
    OrderStatus,
    OrderType,
    PaperExecutionEngine,
)
from atlas.risk import RiskConfig, RiskDecision, RiskGate

from .models import (
    ExecutionEvent,
    ExecutionProposal,
    ExecutionRecord,
    ExecutionStatus,
    utc_now_iso,
)
from .store import ExecutionStore, ExecutionStoreError


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class ExecutionIntegrationError(RuntimeError):
    pass


class PaperExecutionIntegrationService:
    """Controlled prediction->RiskGate->PaperExecution pathway (paper only)."""

    def __init__(
        self,
        *,
        execution_store: ExecutionStore,
        paper_engine: PaperExecutionEngine,
        ledger_service: Any | None = None,
        risk_gate: RiskGate | None = None,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.execution_store = execution_store
        self.paper_engine = paper_engine
        self.ledger_service = ledger_service
        self.risk_gate = risk_gate or RiskGate(risk_config or RiskConfig())
        self.risk_config = risk_config or self.risk_gate.config

    # ------------------------------------------------------------------
    def evaluate_proposal(
        self,
        proposal: ExecutionProposal | dict[str, Any],
        *,
        candles: list[Any] | None = None,
        max_staleness_seconds: int | None = None,
        now: datetime | None = None,
    ) -> ExecutionRecord:
        """Run validation + risk evaluation only. Never submits an order."""
        p = self._normalize_proposal(proposal)
        now_dt = now or datetime.now(UTC)
        now_iso = now_dt.astimezone(UTC).isoformat()
        idem = self._idempotency_key(p)
        checksum = self._proposal_checksum(p)
        existing, _ = self._find_existing(p)
        if existing is not None:
            existing_checksum = str((existing.metadata or {}).get("proposal_checksum") or "")
            if existing_checksum and existing_checksum != checksum:
                return self._conflict_record(p, existing, checksum)
            if not existing_checksum and not self._matches_canonical(existing, p):
                # Legacy/no-checksum record: compare canonical fields.
                return self._conflict_record(p, existing, checksum)
            return self._refresh_execution_state(existing)
        rec = ExecutionRecord(
            execution_id=_id("exec"), proposal_id=p.proposal_id, prediction_id=p.prediction_id,
            account_id=p.account_id, symbol=p.symbol, side=p.side.lower(), quantity=float(p.quantity),
            order_type=p.order_type.lower(), status=ExecutionStatus.RECEIVED, idempotency_key=idem,
            created_at=now_iso, updated_at=now_iso,
            metadata={"rationale": p.rationale, **(p.metadata or {}), "mode": "evaluate_only", "evaluation_only": True, "proposal_checksum": checksum, "proposal_payload": self._canonical_proposal_payload(p)},
        )
        try:
            self.execution_store.insert_execution(rec)
        except Exception:
            existing, _ = self._find_existing(p)
            if existing is not None:
                existing_checksum = str((existing.metadata or {}).get("proposal_checksum") or "")
                if (existing_checksum and existing_checksum != checksum) or (not existing_checksum and not self._matches_canonical(existing, p)):
                    return self._conflict_record(p, existing, checksum)
                return self._refresh_execution_state(existing)
            raise
        rec = self._set_status(rec, ExecutionStatus.VALIDATING)
        err = self._validate_proposal(p)
        if err is not None:
            return self._reject(rec, ExecutionStatus.DATA_REJECTED, err, link_ledger=True)
        mkt_err = self._validate_market_data(p, candles=candles, now=now_dt, max_staleness_seconds=max_staleness_seconds)
        if mkt_err is not None:
            return self._reject(rec, ExecutionStatus.DATA_REJECTED, mkt_err, link_ledger=True)
        pred_err, prediction = self._validate_prediction(p)
        if pred_err is not None:
            return self._reject(rec, ExecutionStatus.PREDICTION_REJECTED, pred_err, link_ledger=True)
        risk_decision, risk_err = self._evaluate_risk(p, prediction, now_dt=now_dt)
        if risk_err is not None:
            rec = self._update(rec, risk_decision_id=_id("risk"), risk_approved=False, risk_reason=risk_err)
            return self._reject(rec, ExecutionStatus.RISK_REJECTED, risk_err, link_ledger=True)
        assert risk_decision is not None
        risk_decision_id = _id("risk")
        rec = self._update(rec, risk_decision_id=risk_decision_id, risk_approved=risk_decision.approved, risk_reason=risk_decision.reason)
        rec = self._link_ledger_safe(rec, risk_decision_id=risk_decision_id)
        if not risk_decision.approved:
            return self._reject(rec, ExecutionStatus.RISK_REJECTED, risk_decision.reason, link_ledger=False)
        acct_err = self._validate_account(p)
        if acct_err is not None:
            return self._reject(rec, ExecutionStatus.ACCOUNT_REJECTED, acct_err, link_ledger=False)
        # Approved but not submitted (evaluate-only)
        return self._set_status(rec, ExecutionStatus.APPROVED)

    def submit_proposal(
        self,
        proposal: ExecutionProposal | dict[str, Any],
        *,
        candles: list[Any] | None = None,
        max_staleness_seconds: int | None = None,
        now: datetime | None = None,
    ) -> ExecutionRecord:
        p = self._normalize_proposal(proposal)
        now_dt = now or datetime.now(UTC)
        now_iso = now_dt.astimezone(UTC).isoformat()
        idem = self._idempotency_key(p)
        checksum = self._proposal_checksum(p)
        existing, _ = self._find_existing(p)
        rec: ExecutionRecord | None = None
        if existing is not None:
            existing_checksum = str((existing.metadata or {}).get("proposal_checksum") or "")
            if existing_checksum and existing_checksum != checksum:
                return self._conflict_record(p, existing, checksum)
            if not existing_checksum and not self._matches_canonical(existing, p):
                return self._conflict_record(p, existing, checksum)
            existing = self._refresh_execution_state(existing)
            # Same identity + same payload: never create duplicate order.
            if existing.order_id is not None:
                return existing
            if existing.status in {ExecutionStatus.ORDER_ACCEPTED, ExecutionStatus.ORDER_PARTIALLY_FILLED, ExecutionStatus.ORDER_FILLED, ExecutionStatus.ORDER_CANCELLED, ExecutionStatus.RECONCILIATION_REQUIRED}:
                return existing
            is_eval_only = bool((existing.metadata or {}).get("evaluation_only")) and existing.order_id is None
            if is_eval_only and existing.status == ExecutionStatus.APPROVED and existing.risk_approved is True:
                # Promote approved evaluate-only record to actual submission (no duplicate order).
                rec = self._update(existing, metadata={**dict(existing.metadata or {}), "mode": "submit", "evaluation_only": False, "promoted_from_evaluation": True, "proposal_checksum": checksum, "proposal_payload": self._canonical_proposal_payload(p)})
            elif is_eval_only:
                # Previous was evaluation-only (not submitted). Allow submit to run full pipeline on same identity.
                rec = self._update(existing, metadata={**dict(existing.metadata or {}), "mode": "submit", "evaluation_only": False, "promoted_from_evaluation": False, "proposal_checksum": checksum, "proposal_payload": self._canonical_proposal_payload(p)})
                # reset status for fresh submit evaluation; keep same execution record (no new order/identity)
                rec = self._update(rec, status=ExecutionStatus.RECEIVED, rejection_reason=None, risk_decision_id=None, risk_approved=None, risk_reason=None)
            else:
                # Prior submit/result for same identity => return existing (no duplicate / no silent replace)
                return existing

        if rec is None:
            rec = ExecutionRecord(
                execution_id=_id("exec"),
                proposal_id=p.proposal_id,
                prediction_id=p.prediction_id,
                account_id=p.account_id,
                symbol=p.symbol,
                side=p.side.lower(),
                quantity=float(p.quantity),
                order_type=p.order_type.lower(),
                status=ExecutionStatus.RECEIVED,
                idempotency_key=idem,
                created_at=now_iso,
                updated_at=now_iso,
                metadata={"rationale": p.rationale, **(p.metadata or {}), "mode": "submit", "evaluation_only": False, "proposal_checksum": checksum, "proposal_payload": self._canonical_proposal_payload(p)},
            )
            try:
                self.execution_store.insert_execution(rec)
            except Exception:
                # race/idempotency: return existing if inserted concurrently
                existing, _ = self._find_existing(p)
                if existing is not None:
                    existing_checksum = str((existing.metadata or {}).get("proposal_checksum") or "")
                    if (existing_checksum and existing_checksum != checksum) or (not existing_checksum and not self._matches_canonical(existing, p)):
                        return self._conflict_record(p, existing, checksum)
                    existing = self._refresh_execution_state(existing)
                    if existing.order_id is None and bool((existing.metadata or {}).get("evaluation_only")) and existing.status == ExecutionStatus.APPROVED and existing.risk_approved is True:
                        rec = self._update(existing, metadata={**dict(existing.metadata or {}), "mode": "submit", "evaluation_only": False, "promoted_from_evaluation": True, "proposal_checksum": checksum})
                    else:
                        return existing
                else:
                    raise
            self._event(rec, "RECEIVED", {"proposal_id": p.proposal_id})

        promoted_approved = bool((rec.metadata or {}).get("promoted_from_evaluation")) and rec.status == ExecutionStatus.APPROVED and rec.risk_approved is True and rec.order_id is None
        if not promoted_approved:
            # Stage A: validate proposal
            rec = self._set_status(rec, ExecutionStatus.VALIDATING)
            err = self._validate_proposal(p)
            if err is not None:
                return self._reject(rec, ExecutionStatus.DATA_REJECTED, err, link_ledger=True)

            # Stage B: market data validation
            mkt_err = self._validate_market_data(p, candles=candles, now=now_dt, max_staleness_seconds=max_staleness_seconds)
            if mkt_err is not None:
                return self._reject(rec, ExecutionStatus.DATA_REJECTED, mkt_err, link_ledger=True)

            # Stage C: prediction validation
            pred_err, prediction = self._validate_prediction(p)
            if pred_err is not None:
                return self._reject(rec, ExecutionStatus.PREDICTION_REJECTED, pred_err, link_ledger=True)

            # Stage D: RiskGate (independent, mandatory)
            risk_decision, risk_err = self._evaluate_risk(p, prediction, now_dt=now_dt)
            if risk_err is not None:
                rec = self._update(rec, risk_decision_id=_id("risk"), risk_approved=False, risk_reason=risk_err)
                return self._reject(rec, ExecutionStatus.RISK_REJECTED, risk_err, link_ledger=True)
            assert risk_decision is not None
            risk_decision_id = _id("risk")
            rec = self._update(rec, risk_decision_id=risk_decision_id, risk_approved=risk_decision.approved, risk_reason=risk_decision.reason)
            self._event(rec, "RISK_EVALUATED", {"approved": risk_decision.approved, "reason": risk_decision.reason, "risk_decision_id": risk_decision_id})
            if not risk_decision.approved:
                rec = self._link_ledger_safe(rec, risk_decision_id=risk_decision_id)
                return self._reject(rec, ExecutionStatus.RISK_REJECTED, risk_decision.reason, link_ledger=False)

            # Stage E: account verification
            acct_err = self._validate_account(p)
            if acct_err is not None:
                rec = self._link_ledger_safe(rec, risk_decision_id=risk_decision_id)
                return self._reject(rec, ExecutionStatus.ACCOUNT_REJECTED, acct_err, link_ledger=False)

            # Stage F: submit approved order to paper engine only
            rec = self._set_status(rec, ExecutionStatus.APPROVED)
        else:
            # Promoted evaluate-only record: preserve prior risk approval, but re-check account at submission time.
            risk_decision_id = rec.risk_decision_id or _id("risk")
            acct_err = self._validate_account(p)
            if acct_err is not None:
                rec = self._link_ledger_safe(rec, risk_decision_id=risk_decision_id)
                return self._reject(rec, ExecutionStatus.ACCOUNT_REJECTED, acct_err, link_ledger=False)
        try:
            order = self.paper_engine.submit_order(
                account_id=p.account_id,
                symbol=p.symbol,
                side=OrderSide(p.side.lower()),
                order_type=OrderType(p.order_type.lower()),
                quantity=p.quantity,
                idempotency_key=idem,
                limit_price=p.limit_price,
                stop_loss_price=p.stop_loss_price,
                take_profit_price=p.take_profit_price,
                reference_price=p.reference_price,
                requested_price=p.limit_price or p.reference_price,
                note=f"execution:{rec.execution_id} proposal:{p.proposal_id}",
                metadata={
                    "execution_id": rec.execution_id,
                    "proposal_id": p.proposal_id,
                    "prediction_id": p.prediction_id,
                    "risk_decision_id": risk_decision_id,
                },
            )
        except Exception as e:  # noqa: BLE001 - fail closed on submission boundary
            rec = self._update(rec, rejection_reason=f"submission_failed:{e}")
            self._event(rec, "SUBMISSION_FAILED", {"error": str(e)})
            rec = self._link_ledger_safe(rec, risk_decision_id=risk_decision_id)
            return self._set_status(rec, ExecutionStatus.SUBMISSION_FAILED, rejection_reason=f"submission_failed:{e}")

        rec = self._update(rec, order_id=order.order_id)
        rec = self._sync_order_state(rec, order)
        # Ledger linkage after order exists. Failure must not create duplicate orders; reconcile can retry.
        # Manual orders (no prediction reference) do not require ledger linkage.
        try:
            rec = self._link_ledger_safe(rec, risk_decision_id=risk_decision_id, require=bool(p.prediction_id))
        except Exception as e:  # noqa: BLE001 - cross-db boundary; do not duplicate order
            rec = self._update(rec, rejection_reason=f"ledger_link_failed:{e}")
            self._event(rec, "LEDGER_LINK_FAILED", {"error": str(e), "order_id": rec.order_id})
            rec = self._set_status(rec, ExecutionStatus.RECONCILIATION_REQUIRED, rejection_reason=f"ledger_link_failed:{e}")
            return rec
        return rec

    def cancel_order(self, execution_id: str, *, reason: str = "cancelled by user") -> ExecutionRecord:
        """Cancel an open order by execution id. Fail closed if the order is not cancellable."""
        rec = self.execution_store.get_execution(execution_id)
        if rec is None:
            raise ExecutionStoreError(f"execution not found: {execution_id}")
        if rec.order_id is None:
            # No order was ever submitted to the paper engine; nothing to cancel.
            return self._set_status(rec, ExecutionStatus.ORDER_CANCELLED, rejection_reason="no order submitted")
        if rec.status in {ExecutionStatus.ORDER_FILLED, ExecutionStatus.ORDER_CANCELLED}:
            return rec  # already terminal; idempotent
        try:
            self.paper_engine.cancel_order(rec.account_id, rec.order_id, reason=reason)
        except Exception as e:  # noqa: BLE001 - fail closed on cancel boundary
            rec = self._update(rec, rejection_reason=f"cancel_failed:{e}")
            self._event(rec, "CANCEL_FAILED", {"error": str(e), "order_id": rec.order_id})
            return self._set_status(rec, ExecutionStatus.RECONCILIATION_REQUIRED, rejection_reason=f"cancel_failed:{e}")
        rec = self._set_status(rec, ExecutionStatus.ORDER_CANCELLED)
        self._event(rec, "ORDER_CANCELLED", {"order_id": rec.order_id, "reason": reason})
        return rec

    # ------------------------------------------------------------------
    def _normalize_proposal(self, proposal: ExecutionProposal | dict[str, Any]) -> ExecutionProposal:
        if isinstance(proposal, ExecutionProposal):
            return proposal
        if not isinstance(proposal, dict):
            raise ExecutionIntegrationError("proposal must be dict or ExecutionProposal")
        required = ["proposal_id", "prediction_id", "account_id", "symbol", "side", "quantity"]
        missing = [k for k in required if k not in proposal or proposal[k] in (None, "")]
        if missing:
            raise ExecutionIntegrationError(f"missing proposal fields: {missing}")
        return ExecutionProposal(
            proposal_id=str(proposal["proposal_id"]),
            prediction_id=str(proposal["prediction_id"]),
            account_id=str(proposal["account_id"]),
            symbol=str(proposal["symbol"]),
            side=str(proposal["side"]).lower(),
            quantity=float(proposal["quantity"]),
            order_type=str(proposal.get("order_type", "market")).lower(),
            limit_price=float(proposal["limit_price"]) if proposal.get("limit_price") is not None else None,
            reference_price=float(proposal["reference_price"]) if proposal.get("reference_price") is not None else None,
            stop_loss_price=float(proposal["stop_loss_price"]) if proposal.get("stop_loss_price") is not None else None,
            take_profit_price=float(proposal["take_profit_price"]) if proposal.get("take_profit_price") is not None else None,
            rationale=str(proposal.get("rationale", "")),
            metadata=dict(proposal.get("metadata") or {}),
        )

    def _validate_proposal(self, p: ExecutionProposal) -> str | None:
        if p.side not in {"buy", "sell"}:
            return f"unsupported side: {p.side}"
        if p.order_type not in {"market", "limit"}:
            return f"unsupported order_type: {p.order_type}"
        if not (p.quantity > 0):
            return "quantity must be positive"
        if p.order_type == "limit" and (p.limit_price is None or p.limit_price <= 0):
            return "limit_price is required for limit orders"
        if p.reference_price is None or p.reference_price <= 0:
            return "reference_price is required and must be positive"
        if p.stop_loss_price is None or p.stop_loss_price <= 0:
            return "stop_loss_price is required"
        if p.take_profit_price is not None and p.take_profit_price <= 0:
            return "take_profit_price must be positive when provided"
        # Basic instrument sanity: must look like known symbol format
        if "/" not in p.symbol and "-" not in p.symbol and len(p.symbol) < 2:
            return "invalid symbol"
        # Direction consistency checks with stop
        if p.side == "buy" and p.stop_loss_price >= (p.limit_price or p.reference_price):
            return "buy stop_loss_price must be below entry/reference price"
        if p.side == "sell" and p.stop_loss_price <= (p.limit_price or p.reference_price):
            return "sell stop_loss_price must be above entry/reference price"
        return None

    def _validate_market_data(self, p: ExecutionProposal, *, candles: list[Any] | None, now: datetime, max_staleness_seconds: int | None) -> str | None:
        if candles is None:
            # fail closed: caller must provide decision-time candles/reference context
            return "market data candles are required for execution validation"
        if not candles:
            return "market data candles are required"
        # chronology + OHLC validity
        prev_ts = None
        for c in candles:
            if not hasattr(c, 'is_valid') or not c.is_valid():
                return "market data invalid: invalid candle OHLC/timestamp"
            ts = c.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            if prev_ts is not None and ts <= prev_ts:
                return "market data invalid: non-chronological candles"
            prev_ts = ts
        last = candles[-1]
        if getattr(last, "symbol", None) not in (None, "", p.symbol):
            return "market data symbol mismatch"
        # freshness
        last_ts = last.timestamp
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=UTC)
        age = (now.astimezone(UTC) - last_ts.astimezone(UTC)).total_seconds()
        if age < -300:
            return "market data timestamp is in the future"
        if max_staleness_seconds is not None and age > max_staleness_seconds:
            return f"market data is stale ({age:.0f}s > {max_staleness_seconds}s)"
        # reference price consistency with last close
        last_close = float(last.close)
        if last_close <= 0:
            return "market data last close invalid"
        ref = float(p.reference_price)
        # fail closed on absurd mismatch (>20%)
        if abs(ref - last_close) / last_close > 0.20:
            return "reference_price inconsistent with latest candle close"
        return None

    def _validate_prediction(self, p: ExecutionProposal) -> tuple[str | None, Any | None]:
        # Manual orders (no prediction reference) skip prediction validation;
        # they still pass through the rest of RiskGate.
        if not p.prediction_id:
            return None, None
        if self.ledger_service is None:
            return "ledger service unavailable", None
        pred = self.ledger_service.get_prediction(p.prediction_id)
        if pred is None:
            return f"prediction not found: {p.prediction_id}", None
        # status / provenance checks
        if getattr(pred, "status", None) is not None and str(getattr(pred.status, "value", pred.status)) == "INVALID":
            return "prediction is invalidated", None
        if pred.instrument != p.symbol:
            return "prediction instrument mismatch", None
        # direction consistency
        if pred.direction is not None:
            if p.side == "buy" and pred.direction < 0:
                return "proposal side conflicts with prediction direction", None
            if p.side == "sell" and pred.direction > 0:
                return "proposal side conflicts with prediction direction", None
        # required provenance
        if not pred.model_id or not pred.decision_timestamp:
            return "prediction provenance incomplete"
        return None, pred

    def _calculate_realized_daily_pnl(self, account_id: str, now_dt: datetime) -> tuple[float | None, str | None]:
        """Authoritative daily realized P&L from persisted paper trades.

        Trading-day boundary: UTC day [00:00:00Z, next 00:00:00Z) based on trade.closed_at.
        Includes all closed/partially-closed realized trades for the account on that UTC day.
        Uses trade.net_pnl (gross - allocated_entry_fee - exit_fee) so fees are included once.
        Fails closed on unavailable/inconsistent accounting data.
        """
        try:
            trades = self.paper_engine.store.list_trades(account_id)
        except Exception as e:  # noqa: BLE001
            return None, f"daily pnl unavailable: {e}"
        day_start = now_dt.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start.replace(day=day_start.day)  # placeholder
        day_end = day_start + timedelta(days=1)
        total = 0.0
        for t in trades:
            try:
                closed_at = datetime.fromisoformat(t.closed_at)
            except Exception:  # noqa: BLE001
                return None, f"daily pnl unavailable: invalid trade closed_at for {t.trade_id}"
            if closed_at.tzinfo is None:
                closed_at = closed_at.replace(tzinfo=UTC)
            closed_at = closed_at.astimezone(UTC)
            if day_start <= closed_at < day_end:
                try:
                    total += float(t.net_pnl)
                except Exception:  # noqa: BLE001
                    return None, f"daily pnl unavailable: invalid net_pnl for {t.trade_id}"
        return total, None

    def _evaluate_risk(self, p: ExecutionProposal, prediction: Any, *, now_dt: datetime | None = None) -> tuple[RiskDecision | None, str | None]:
        try:
            # Build TradeProposal for existing RiskGate interface.
            entry = float(p.limit_price or p.reference_price)
            proposal = TradeProposal(
                symbol=p.symbol,
                side=Side(p.side.lower()),
                entry_price=entry,
                stop_price=float(p.stop_loss_price),
                quantity=float(p.quantity),
                rationale=p.rationale or f"prediction:{p.prediction_id}",
                created_at=datetime.now(UTC),
            )
            account = self.paper_engine.get_account(p.account_id)
            realized_daily_pnl, pnl_err = self._calculate_realized_daily_pnl(p.account_id, now_dt or datetime.now(UTC))
            if pnl_err is not None:
                return None, pnl_err
            assert realized_daily_pnl is not None
            decision = self.risk_gate.evaluate(
                proposal,
                current_equity=float(account.total_equity),
                realized_daily_pnl=float(realized_daily_pnl),
                mode="paper",
            )
        except Exception as e:  # noqa: BLE001 - fail closed on risk gate boundary
            return None, f"risk gate error: {e}"
        if not isinstance(decision, RiskDecision):
            return None, "risk gate returned invalid decision"
        if not isinstance(decision.approved, bool) or not decision.reason:
            return None, "risk gate returned invalid decision"
        return decision, None

    def _validate_account(self, p: ExecutionProposal) -> str | None:
        try:
            account = self.paper_engine.get_account(p.account_id)
        except Exception as e:  # noqa: BLE001 - fail closed on account lookup
            return f"account unavailable: {e}"
        if getattr(account, "status", "ACTIVE") != "ACTIVE":
            return f"account not active: {account.status}"
        # fail closed if reconciliation required status is represented
        if str(getattr(account, "status", "")).upper() == "RECONCILE_REQUIRED":
            return "account requires reconciliation"
        # balance check (conservative): use reference/limit price + estimated fee
        price = float(p.limit_price or p.reference_price)
        est_notional = price * float(p.quantity)
        est_fee = est_notional * 0.0001
        # only block buys for insufficient cash; sells/closing checks handled by engine but we fail closed for obvious insufficiency
        if p.side == "buy" and float(account.available_balance) < (est_notional + est_fee):
            return "insufficient available balance"
        return None

    def _sync_order_state(self, rec: ExecutionRecord, order: Any) -> ExecutionRecord:
        fills = self.paper_engine.store.list_fills(rec.account_id, order_id=order.order_id)
        fill_ids = tuple(f.fill_id for f in fills)
        # position/trade linkage best-effort from stores
        pos = self.paper_engine.store.get_open_position(rec.account_id, rec.symbol)
        position_id = pos.position_id if pos is not None else rec.position_id
        trades = [t for t in self.paper_engine.store.list_trades(rec.account_id) if t.exit_order_id == order.order_id]
        closed_trade_ids = tuple(t.trade_id for t in trades) or rec.closed_trade_ids
        status = rec.status
        if order.status == OrderStatus.FILLED:
            status = ExecutionStatus.ORDER_FILLED
        elif order.status == OrderStatus.PARTIALLY_FILLED:
            status = ExecutionStatus.ORDER_PARTIALLY_FILLED
        elif order.status == OrderStatus.ACCEPTED:
            status = ExecutionStatus.ORDER_ACCEPTED
        elif order.status == OrderStatus.CANCELLED:
            status = ExecutionStatus.ORDER_CANCELLED
        elif order.status == OrderStatus.REJECTED:
            status = ExecutionStatus.SUBMISSION_FAILED
            rec = self._update(rec, rejection_reason=order.reject_reason or "paper engine rejected order")
        rec = self._update(rec, order_id=order.order_id, fill_ids=fill_ids, position_id=position_id, closed_trade_ids=closed_trade_ids)
        return self._set_status(rec, status, rejection_reason=rec.rejection_reason)

    def _refresh_execution_state(self, rec: ExecutionRecord) -> ExecutionRecord:
        if rec.order_id is None:
            return rec
        order = self.paper_engine.store.get_order(rec.order_id)
        if order is None:
            return rec
        return self._sync_order_state(rec, order)

    def _reject(self, rec: ExecutionRecord, status: ExecutionStatus, reason: str, *, link_ledger: bool) -> ExecutionRecord:
        rec = self._update(rec, rejection_reason=reason)
        rec = self._set_status(rec, status, rejection_reason=reason)
        if link_ledger:
            rec = self._link_ledger_safe(rec, risk_decision_id=rec.risk_decision_id)
        return rec

    def _set_status(self, rec: ExecutionRecord, status: ExecutionStatus, *, rejection_reason: str | None = None) -> ExecutionRecord:
        updated = self._update(rec, status=status, rejection_reason=rejection_reason if rejection_reason is not None else rec.rejection_reason)
        self._event(updated, f"STATUS_{status.value}", {"reason": updated.rejection_reason})
        return updated

    def _update(self, rec: ExecutionRecord, **changes: Any) -> ExecutionRecord:
        if "status" in changes and isinstance(changes["status"], ExecutionStatus):
            pass
        updated = replace(rec, **changes, updated_at=utc_now_iso())
        self.execution_store.update_execution(updated)
        return updated

    def _event(self, rec: ExecutionRecord, event_type: str, payload: dict[str, Any]) -> None:
        try:
            self.execution_store.add_event(ExecutionEvent(event_id=_id("evt"), execution_id=rec.execution_id, event_type=event_type, timestamp=utc_now_iso(), payload=payload))
        except Exception:  # noqa: BLE001
            return

    def _canonical_proposal_payload(self, p: ExecutionProposal) -> dict[str, Any]:
        return {
            "account_id": p.account_id,
            "proposal_id": p.proposal_id,
            "prediction_id": p.prediction_id,
            "symbol": p.symbol,
            "side": p.side.lower(),
            "quantity": str(p.quantity),
            "order_type": p.order_type.lower(),
            "limit_price": None if p.limit_price is None else str(p.limit_price),
            "reference_price": None if p.reference_price is None else str(p.reference_price),
            "stop_loss_price": None if p.stop_loss_price is None else str(p.stop_loss_price),
            "take_profit_price": None if p.take_profit_price is None else str(p.take_profit_price),
            "rationale": p.rationale or "",
        }

    def _proposal_checksum(self, p: ExecutionProposal) -> str:
        payload = self._canonical_proposal_payload(p)
        return uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(payload, sort_keys=True, separators=(",", ":"))).hex

    def _idempotency_key(self, p: ExecutionProposal) -> str:
        # Immutable logical proposal identity (account-scoped). Mutable execution params
        # must not create a second order for the same proposal identity.
        raw = f"{p.account_id}|{p.proposal_id}"
        return "exec_" + uuid.uuid5(uuid.NAMESPACE_URL, raw).hex

    def _find_existing(self, p: ExecutionProposal) -> tuple[ExecutionRecord | None, str]:
        checksum = self._proposal_checksum(p)
        rec = self.execution_store.get_by_account_proposal(p.account_id, p.proposal_id)
        if rec is None:
            rec = self.execution_store.get_by_idempotency(p.account_id, self._idempotency_key(p))
        return rec, checksum

    def _matches_canonical(self, existing: ExecutionRecord, p: ExecutionProposal) -> bool:
        payload = (existing.metadata or {}).get("proposal_payload")
        if isinstance(payload, dict):
            return payload == self._canonical_proposal_payload(p)
        # Fallback for legacy records without stored payload/checksum.
        return (
            existing.account_id == p.account_id
            and existing.proposal_id == p.proposal_id
            and existing.prediction_id == p.prediction_id
            and existing.symbol == p.symbol
            and existing.side == p.side.lower()
            and float(existing.quantity) == float(p.quantity)
            and existing.order_type == p.order_type.lower()
        )

    def _conflict_record(self, p: ExecutionProposal, existing: ExecutionRecord, checksum: str) -> ExecutionRecord:
        # Never silently replace existing proposal; never create a second order.
        existing_checksum = str((existing.metadata or {}).get("proposal_checksum") or "")
        reason = (
            "conflicting duplicate proposal: same account/proposal identity submitted with different parameters"
        )
        self._event(existing, "CONFLICTING_DUPLICATE", {"proposal_id": p.proposal_id, "existing_execution_id": existing.execution_id, "conflict_checksum": checksum, "existing_checksum": existing_checksum})
        # Return an explicit non-persisted rejection result; do not mutate the original execution record.
        return ExecutionRecord(
            execution_id=existing.execution_id,
            proposal_id=existing.proposal_id,
            prediction_id=existing.prediction_id,
            account_id=existing.account_id,
            symbol=existing.symbol,
            side=existing.side,
            quantity=existing.quantity,
            order_type=existing.order_type,
            status=ExecutionStatus.DATA_REJECTED,
            idempotency_key=existing.idempotency_key,
            risk_decision_id=existing.risk_decision_id,
            risk_approved=existing.risk_approved,
            risk_reason=existing.risk_reason,
            order_id=existing.order_id,
            fill_ids=existing.fill_ids,
            position_id=existing.position_id,
            closed_trade_ids=existing.closed_trade_ids,
            rejection_reason=reason,
            created_at=existing.created_at,
            updated_at=utc_now_iso(),
            metadata={**dict(existing.metadata or {}), "conflict_detected": True, "conflict_checksum": checksum},
        )

    def _link_ledger_safe(self, rec: ExecutionRecord, *, risk_decision_id: str | None, require: bool = False) -> ExecutionRecord:
        if self.ledger_service is None:
            if require:
                raise ExecutionIntegrationError("ledger service unavailable for linkage")
            return rec
        try:
            self.ledger_service.link_prediction(
                rec.prediction_id,
                account_id=rec.account_id,
                trade_proposal_id=rec.proposal_id,
                risk_decision_id=risk_decision_id,
                order_id=rec.order_id,
                fill_id=rec.fill_ids[0] if rec.fill_ids else None,
                position_id=rec.position_id,
                closed_trade_id=rec.closed_trade_ids[0] if rec.closed_trade_ids else None,
                link_type="paper_execution",
                metadata={
                    "execution_id": rec.execution_id,
                    "status": rec.status.value,
                    "risk_approved": rec.risk_approved,
                    "risk_reason": rec.risk_reason,
                    "rejection_reason": rec.rejection_reason,
                },
            )
            meta = dict(rec.metadata)
            if not meta.get("ledger_linked"):
                meta["ledger_linked"] = True
                meta["ledger_linked_at"] = utc_now_iso()
                rec = self._update(rec, metadata=meta)
            return rec
        except Exception:
            if require:
                raise
            return rec

    # ------------------------------------------------------------------
    def get_execution(self, execution_id: str) -> ExecutionRecord | None:
        rec = self.execution_store.get_execution(execution_id)
        return self._refresh_execution_state(rec) if rec else None

    def list_executions(self, *, account_id: str | None = None) -> list[ExecutionRecord]:
        return [self._refresh_execution_state(r) for r in self.execution_store.list_executions(account_id=account_id)]

    def reconcile(self) -> dict[str, Any]:
        # best-effort: refresh orders/fills and retry missing ledger linkage markers
        recs = self.execution_store.list_executions()
        updated = 0
        link_errors = 0
        for rec in recs:
            before = rec
            rec = self._refresh_execution_state(rec)
            if rec.order_id is not None and self.ledger_service is not None:
                needs_link = (
                    before.status == ExecutionStatus.RECONCILIATION_REQUIRED
                    or rec.status == ExecutionStatus.RECONCILIATION_REQUIRED
                    or not bool(rec.metadata.get("ledger_linked"))
                )
                if needs_link:
                    try:
                        rec = self._link_ledger_safe(rec, risk_decision_id=rec.risk_decision_id, require=True)
                        # recover status from actual order after successful linkage
                        order = self.paper_engine.store.get_order(rec.order_id)
                        if order is not None:
                            rec = self._sync_order_state(rec, order)
                    except Exception:  # noqa: BLE001
                        link_errors += 1
                        if rec.status != ExecutionStatus.RECONCILIATION_REQUIRED:
                            rec = self._set_status(rec, ExecutionStatus.RECONCILIATION_REQUIRED, rejection_reason=rec.rejection_reason or "ledger_link_retry_failed")
            if rec != before:
                updated += 1
        return {"executions": len(recs), "updated": updated, "link_errors": link_errors}
