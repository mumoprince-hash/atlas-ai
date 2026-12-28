"""Whop venue integration for the platform's existing broker/execution routes.

Whop is not a separate product here: it supplies the missing live capabilities
(subaccounts, deposits, markets, order execution/cancellation, real balances and
positions) inside ATLAS's unified broker layer. Every live order still passes
through RiskGate before a Whop request is sent, and every Whop trade/cancel
carries an ``Idempotency-Key``.

Endpoints mounted under ``/elite`` so the existing Trade Desk, Portfolio,
Execution Monitor and Settings pages consume one venue API.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from atlas.application import whop_routes
from atlas.application.auth import AuthenticatedUser
from atlas.application.whop_client import (
    WhopAPIError,
    WhopConfigurationError,
    new_idempotency_key,
    whop_api_key,
    whop_api_version_date,
    whop_base_url,
    whop_environment,
    whop_platform_account_id,
)
from atlas.broker.models import BrokerOrderStatus
from atlas.models import Side, TradeProposal
from atlas.risk import RiskConfig, RiskGate

router = APIRouter(prefix="/elite", tags=["whop-broker"])


class WhopVenueOrderRequest(BaseModel):
    """Whop order fields accepted by the unified ``POST /elite/broker/orders``."""

    broker: str | None = None
    venue: str | None = None
    account_id: str | None = None  # ignored: the caller's Whop subaccount is resolved server-side
    symbol: str | None = None
    market: str | None = None
    instrument_type: Literal["perpetual", "spot"] = "perpetual"
    side: Literal["buy", "sell"] = "buy"
    order_type: Literal["market", "limit", "stop_loss", "take_profit"] = "market"
    quantity: float | None = None
    size: str | float | None = None
    notional: str | float | None = None
    leverage: int = 1
    reduce_only: bool | None = None
    limit_price: float | None = None
    trigger_price: str | float | None = None
    reference_price: float | None = None
    stop_loss_price: float | None = None
    slippage_bps: int | None = None
    client_order_id: str | None = None
    idempotency_key: str | None = None


class WhopVenueDepositRequest(BaseModel):
    amount: float | None = None
    currency: Literal["usd", "cad", "mxn"] | None = None


class WhopAIOrderRequest(BaseModel):
    """Explicit opt-in for an ATLAS AI-selected live Whop order."""

    confirm: bool = False
    market: str | None = None
    side: Literal["buy", "sell"] | None = None
    notional: float | None = None
    leverage: int | None = None
    min_confidence: float = 0.55
    idempotency_key: str | None = None


def _to_broker_order(trade: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(trade, dict) or not trade.get("id"):
        return None
    status = str(trade.get("status") or "pending").lower()
    if status in {"completed", "filled"}:
        norm = BrokerOrderStatus.FILLED
    elif status in {"cancelled", "canceled"}:
        norm = BrokerOrderStatus.CANCELLED
    elif status in {"failed", "rejected"}:
        norm = BrokerOrderStatus.REJECTED
    elif status == "processing":
        norm = BrokerOrderStatus.PARTIALLY_FILLED
    else:
        norm = BrokerOrderStatus.PENDING
    qty = trade.get("size") or trade.get("notional") or trade.get("amount") or 0
    try:
        quantity = float(qty)
    except (TypeError, ValueError):
        quantity = 0.0
    return {
        "id": str(trade["id"]),
        "symbol": str(trade.get("market") or ""),
        "side": str(trade.get("side") or ""),
        "order_type": str(trade.get("order_type") or trade.get("type") or "order"),
        "quantity": quantity,
        "status": norm,
        "limit_price": None,
        "stop_price": None,
        "created_at": trade.get("created_at"),
        "whop_status": status,
    }


def _result(
    *,
    submitted: bool,
    reason: str,
    risk_approved: bool,
    max_allowed_loss: float = 0.0,
    risk_reason: str | None = None,
    order: dict[str, Any] | None = None,
    trade: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
    account_id: str | None = None,
    decision: Any = None,
) -> dict[str, Any]:
    return {
        "submitted": submitted,
        "reason": reason,
        "risk_approved": risk_approved,
        "max_allowed_loss": max_allowed_loss,
        "broker": "whop",
        "risk_reason": risk_reason,
        "order": order,
        "trade": trade,
        "idempotency_key": idempotency_key,
        "account_id": account_id,
        "decision": decision,
    }


async def submit_whop_broker_order(
    body: WhopVenueOrderRequest,
    request: Request,
    user: AuthenticatedUser | None,
) -> dict[str, Any]:
    """RiskGate-enforced Whop order submission via the unified broker endpoint."""
    try:
        mapping = await whop_routes.ensure_whop_mapping(request, user)
    except HTTPException as exc:
        return _result(submitted=False, reason=str(exc.detail), risk_approved=False)
    account_id = mapping["account_id"]
    client = whop_routes._client()
    try:
        account = await client.get_account(account_id, include_trading=True)
    except WhopAPIError as exc:
        raise whop_routes._whop_error(exc) from exc
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    equity = whop_routes.whop_account_summary(account).get("equity")
    if equity is None or equity <= 0:
        # No hyperliquid margin summary yet: fund the account before live trading.
        return _result(
            submitted=False,
            reason="Whop trading account has no equity yet. Fund it from Portfolio or Settings first.",
            risk_approved=False,
            account_id=account_id,
        )

    market = (body.market or body.symbol or "").strip().upper()
    trade_req = whop_routes.WhopTradeRequest(
        type="order",
        instrument_type=body.instrument_type,
        market=market,
        side=body.side,
        order_type=body.order_type,
        size=body.size or (body.quantity if body.notional is None and body.quantity else None),
        notional=body.notional,
        price=body.limit_price,
        trigger_price=body.trigger_price,
        leverage=body.leverage if body.instrument_type == "perpetual" and not body.reduce_only else None,
        reduce_only=body.reduce_only,
        slippage_bps=body.slippage_bps,
        client_order_id=body.client_order_id,
    )
    try:
        trade_body = whop_routes._build_trade_body(trade_req, account_id)
    except HTTPException as exc:
        return _result(submitted=False, reason=str(exc.detail), risk_approved=False, account_id=account_id)

    size_or_notional = trade_body.get("notional") or trade_body.get("size")
    try:
        amount = float(size_or_notional or 0)
    except (TypeError, ValueError):
        amount = 0.0
    entry = body.reference_price or body.limit_price
    if not entry or entry <= 0:
        # Derive an indicative entry from notional/size or Whop's market feed.
        try:
            markets = await client.list_markets(first=100)
            match = next((m for m in (markets.get("data") or []) if str(m.get("id", "")).upper() == market), None)
            price = (match or {}).get("price")
            if isinstance(price, dict):
                entry = float(price.get("amount") or 0) / (10 ** int(price.get("decimals") or 0))
        except Exception:  # noqa: BLE001 - fail closed below if no price
            entry = None
    if (not entry or entry <= 0) and trade_body.get("notional") and trade_body.get("size"):
        entry = float(trade_body["notional"]) / float(trade_body["size"])
    if not entry or entry <= 0:
        return _result(
            submitted=False,
            reason="A positive reference price (or Whop market price) is required for RiskGate evaluation.",
            risk_approved=False,
            account_id=account_id,
        )

    quantity = float(trade_body.get("size")) if trade_body.get("size") else amount / entry
    stop = body.stop_loss_price or entry * 0.999
    proposal = TradeProposal(
        symbol=market,
        side=Side(body.side.lower()),
        entry_price=float(entry),
        stop_price=float(stop),
        quantity=quantity,
        rationale="Whop order routed through ATLAS RiskGate",
        created_at=datetime.now(UTC),
    )
    decision = RiskGate(RiskConfig()).evaluate(proposal, current_equity=float(equity), mode="sandbox")
    if not decision.approved:
        return _result(
            submitted=False,
            reason=decision.reason,
            risk_approved=False,
            max_allowed_loss=decision.max_allowed_loss,
            risk_reason=decision.reason,
            account_id=account_id,
        )

    key = whop_routes._idempotency_key(body.idempotency_key or request.headers.get("idempotency-key"))
    try:
        trade = await client.create_trade(trade_body, idempotency_key=key)
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        if whop_routes._is_missing_account_error(exc):
            mapping = await whop_routes._recreate_missing_account(client, whop_routes._store(), mapping)
            trade_body["account_id"] = mapping["account_id"]
            try:
                # Error responses replay under the original idempotency key.
                trade = await client.create_trade(trade_body, idempotency_key=new_idempotency_key())
            except WhopAPIError as retry_exc:
                raise whop_routes._whop_error(retry_exc) from retry_exc
        else:
            raise whop_routes._whop_error(exc) from exc
    return _result(
        submitted=True,
        reason="RiskGate approved; order submitted to Whop",
        risk_approved=True,
        max_allowed_loss=decision.max_allowed_loss,
        risk_reason=decision.reason,
        order=_to_broker_order(trade),
        trade=trade,
        idempotency_key=key,
        account_id=trade_body["account_id"],
    )


@router.get("/broker/account")
async def whop_broker_account(
    request: Request,
    user: AuthenticatedUser | None = whop_routes.CurrentUserDep,
) -> dict[str, Any]:
    """Whop venue status + the caller's real subaccount balance and positions."""
    configured = bool(whop_api_key())
    payload: dict[str, Any] = {
        "venue": "whop",
        "configured": configured,
        "environment": whop_environment(),
        "api_version_date": whop_api_version_date(),
        "api_base_url": whop_base_url(),
        "platform_account_id": whop_platform_account_id(),
        "has_account": False,
        "summary": None,
        "fees": None,
        "provision_error": None,
    }
    if not configured:
        return payload
    owner_key = whop_routes._owner_key(request, user)
    mapping = whop_routes._store().get(owner_key, whop_environment())
    if mapping is None:
        # A registered user is inside ATLAS already: provision their Whop
        # subaccount on first venue access from their account email, so they can
        # fund and trade without a separate signup detour. Keep the dashboard
        # usable if Whop rejects the email (show an actionable setup prompt).
        try:
            mapping = await whop_routes.ensure_whop_mapping(request, user)
        except HTTPException as exc:
            payload["provision_error"] = str(exc.detail)
            payload["readiness"] = whop_routes.whop_readiness(payload)
            return payload
    payload["has_account"] = True
    payload["account_id"] = mapping["account_id"]
    client = whop_routes._client()
    try:
        account = await client.get_account(mapping["account_id"], include_trading=True)
        payload["summary"] = whop_routes.whop_account_summary(account)
    except WhopAPIError as exc:
        raise whop_routes._whop_error(exc) from exc
    try:
        payload["fees"] = await client.get_account_fees(mapping["account_id"])
    except WhopAPIError:
        payload["fees"] = None
    payload["readiness"] = whop_routes.whop_readiness(payload)
    return payload


@router.post("/broker/funding")
async def whop_broker_funding(
    body: WhopVenueDepositRequest,
    request: Request,
    user: AuthenticatedUser | None = whop_routes.CurrentUserDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    """Create a Whop hosted deposit URL for the caller's trading subaccount."""
    store = whop_routes._store()
    mapping = await whop_routes.ensure_whop_mapping(request, user)
    client = whop_routes._client()
    key = whop_routes._idempotency_key(idempotency_key)
    try:
        return await client.create_deposit(
            destination=mapping["account_id"],
            amount=body.amount,
            currency=body.currency,
            idempotency_key=key,
        )
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        if whop_routes._is_missing_account_error(exc):
            mapping = await whop_routes._recreate_missing_account(client, store, mapping)
            return await client.create_deposit(
                destination=mapping["account_id"],
                amount=body.amount,
                currency=body.currency,
                idempotency_key=new_idempotency_key(),
            )
        raise whop_routes._whop_error(exc) from exc


@router.get("/broker/orders")
async def whop_broker_orders(
    request: Request,
    user: AuthenticatedUser | None = whop_routes.CurrentUserDep,
    status: str | None = None,
    first: int = 50,
) -> dict[str, Any]:
    """Open trades and history from Whop for the caller's subaccount."""
    owner_key = whop_routes._owner_key(request, user)
    mapping = whop_routes._store().get(owner_key, whop_environment())
    if mapping is None:
        return {"venue": "whop", "has_account": False, "account_id": None, "count": 0, "data": []}
    try:
        result = await whop_routes._client().list_trades(
            account_id=mapping["account_id"],
            status=status,
            first=first,
        )
    except WhopAPIError as exc:
        raise whop_routes._whop_error(exc) from exc
    return {"venue": "whop", "has_account": True, "account_id": mapping["account_id"], **result}


@router.post("/broker/orders/{trade_id}/cancel")
async def whop_broker_cancel_order(
    trade_id: str,
    request: Request,
    user: AuthenticatedUser | None = whop_routes.CurrentUserDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    """Cancel an open Whop order, with server-side ownership verification."""
    owner_key = whop_routes._owner_key(request, user)
    mapping = whop_routes._require_mapping(whop_routes._store(), owner_key)
    client = whop_routes._client()
    try:
        trade = await client.get_trade(trade_id)
        if trade.get("account_id") != mapping["account_id"]:
            raise HTTPException(status_code=404, detail="Trade not found for this account")
        key = whop_routes._idempotency_key(idempotency_key)
        result = await client.cancel_trade(trade_id, idempotency_key=key)
        return {"trade": result, "idempotency_key": key}
    except WhopAPIError as exc:
        raise whop_routes._whop_error(exc) from exc


@router.post("/broker/ai-order")
async def whop_broker_ai_order(
    body: WhopAIOrderRequest,
    request: Request,
    user: AuthenticatedUser | None = whop_routes.CurrentUserDep,
) -> dict[str, Any]:
    """ATLAS AI picks an actionable idea and routes it through RiskGate to Whop.

    A live order is only ever placed with explicit ``confirm: true``; the
    caller's Whop subaccount is resolved server-side from their identity.
    """
    if not body.confirm:
        raise HTTPException(
            status_code=400,
            detail="Set confirm=true to let ATLAS AI place a live Whop order",
        )

    try:
        mapping = await whop_routes.ensure_whop_mapping(request, user)
    except HTTPException as exc:
        return _result(submitted=False, reason=str(exc.detail), risk_approved=False)
    client = whop_routes._client()
    try:
        account = await client.get_account(mapping["account_id"], include_trading=True)
        markets = await client.list_markets(instrument_type="perpetual", first=100)
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        raise whop_routes._whop_error(exc) from exc

    summary = whop_routes.whop_account_summary(account)
    equity = float(summary.get("equity") or 0)
    whop_perps = {
        str(m.get("id", "")).upper(): m
        for m in (markets.get("data") or [])
        if isinstance(m, dict)
    }
    if equity <= 0:
        return _result(
            submitted=False,
            reason="Whop trading account has no equity yet. Fund it from Portfolio or Settings first.",
            risk_approved=False,
            account_id=mapping["account_id"],
            decision=None,
        )

    from atlas.application.api import app_state
    from atlas.markets import recommendations as rec_mod

    risk_pct = float(app_state.risk_gate.config.max_risk_per_trade_pct)
    feed = rec_mod.recommend(equity=equity, risk_pct=risk_pct, max_notional=equity, limit=100)
    wanted_market = (body.market or "").strip().upper() or None
    candidates = []
    for item in feed.get("recommendations") or []:
        symbol = str(item.get("symbol") or "").upper()
        levels = item.get("levels") or {}
        model_side = {"long": "buy", "short": "sell"}.get(str(item.get("side") or "").lower())
        if symbol not in whop_perps or model_side is None or not levels:
            continue
        if float(item.get("confidence") or 0) < body.min_confidence:
            continue
        if wanted_market and symbol != wanted_market:
            continue
        if body.side and model_side != body.side:
            continue
        candidates.append((item, symbol, model_side, levels))
    if not candidates:
        return _result(
            submitted=False,
            reason="ATLAS AI has no actionable idea matching an available Whop perpetual right now.",
            risk_approved=False,
            account_id=mapping["account_id"],
            decision={"live": feed.get("live"), "model": feed.get("model"), "min_confidence": body.min_confidence},
        )

    chosen, symbol, side, levels = candidates[0]
    max_leverage = int(whop_perps[symbol].get("max_leverage") or 1)
    leverage = max(1, min(int(body.leverage or 1), max_leverage))
    notional = float(body.notional or min(equity * 0.25, 250.0))
    # Whop requires at least 10 USD notional on a perpetual order.
    notional = max(10.0, round(notional, 2))
    decision_payload = {
        "symbol": symbol,
        "side": side,
        "confidence": chosen.get("confidence"),
        "entry": levels.get("entry"),
        "stop": levels.get("stop"),
        "target": levels.get("target"),
        "notional": notional,
        "leverage": leverage,
        "reasons": chosen.get("reasons") or [],
        "model": feed.get("model"),
        "generated_at": feed.get("generated_at"),
        "live": feed.get("live"),
    }
    venue_body = WhopVenueOrderRequest(
        broker="whop",
        venue="whop",
        market=symbol,
        symbol=symbol,
        instrument_type="perpetual",
        side=side,  # type: ignore[arg-type]
        order_type="market",
        notional=f"{notional:.2f}",
        leverage=leverage,
        reference_price=float(levels["entry"]),
        stop_loss_price=float(levels["stop"]),
        idempotency_key=body.idempotency_key,
    )
    result = await submit_whop_broker_order(venue_body, request, user)
    return {**result, "decision": decision_payload}
