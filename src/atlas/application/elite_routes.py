"""Elite-parity API router.

Aggregates the new parity endpoints under ``/elite``:
- indicator registry + on-demand compute
- cross-market screener
- paper-account performance / risk metrics
- RSS news
- strategy agent (analyze + streaming)
- system status (LLM availability, broker status)

All heavy dependencies (``app_state``) are imported lazily inside handlers so the
module can be imported without triggering the full application bootstrap and to
avoid a circular import (``api.py`` includes this router).
"""
from __future__ import annotations

import csv
import io
import json
import os
import queue
import threading
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from atlas.application.auth import AuthenticatedUser, get_current_user
from atlas.broker import (
    broker_status,
    default_registry,
    submit_through_riskgate,
)
from atlas.broker.models import BrokerOrderRequest
from atlas.intelligence.elite_indicators import compute_indicator, list_indicators
from atlas.intelligence.llm import default_provider
from atlas.intelligence.strategy_agent import StrategyAgent
from atlas.market_data import news as news_mod
from atlas.markets import screener as screener_mod
from atlas.paper import analytics as paper_analytics

router = APIRouter(prefix="/elite", tags=["elite-parity"])
CurrentUserDep = Depends(get_current_user)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------
class CandleIn(BaseModel):
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


class ComputeRequest(BaseModel):
    candles: list[CandleIn]
    params: dict[str, Any] = Field(default_factory=dict)


class AgentRequest(BaseModel):
    symbol: str = "EUR/USD"
    candles: list[CandleIn] = Field(default_factory=list)
    fast: int = 20
    slow: int = 50


def _to_candles(items: list[CandleIn], symbol: str) -> list:
    from atlas.models import Candle

    now = datetime.now(UTC)
    return [
        Candle(
            symbol=symbol,
            timeframe="1h",
            timestamp=now,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            volume=c.volume,
        )
        for c in items
    ]


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
@router.get("/status")
def elite_status() -> dict:
    llm = default_provider()
    bs = broker_status()
    return {
        "llm_available": llm.available(),
        "llm_model": llm.model,
        "broker_status": bs["sandbox_broker"],
        "paper_trading": bs["paper_trading"],
        "sandbox_broker": bs["sandbox_broker"],
        "brokers": bs["brokers"],
    }


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
@router.get("/indicators")
def indicators_index() -> dict:
    items = list_indicators()
    return {"count": len(items), "indicators": items}


@router.post("/indicators/{name}/compute")
def indicators_compute(name: str, body: ComputeRequest) -> dict:
    candles = _to_candles(body.candles, symbol="COMPUTE")
    series = compute_indicator(name, candles, body.params)
    return {"name": name, "length": len(candles), "series": series}


# ---------------------------------------------------------------------------
# Screener
# ---------------------------------------------------------------------------
@router.get("/screener")
def screener(
    asset_class: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    min_change_pct: float | None = None,
    max_change_pct: float | None = None,
    rsi_above: float | None = None,
    rsi_below: float | None = None,
    sma_cross_period: int | None = None,
    above_n_high: int | None = None,
    below_n_low: int | None = None,
    limit: int = 50,
) -> dict:
    filters = {
        "asset_class": asset_class,
        "min_price": min_price,
        "max_price": max_price,
        "min_change_pct": min_change_pct,
        "max_change_pct": max_change_pct,
        "rsi_above": rsi_above,
        "rsi_below": rsi_below,
        "sma_cross_period": sma_cross_period,
        "above_n_high": above_n_high,
        "below_n_low": below_n_low,
        "limit": limit,
    }
    filters = {k: v for k, v in filters.items() if v is not None}
    results = screener_mod.screen(filters)
    return {"count": len(results), "matches": results}


# ---------------------------------------------------------------------------
# Paper performance
# ---------------------------------------------------------------------------
@router.get("/paper/{account_id}/performance")
def paper_performance(account_id: str) -> dict:
    from atlas.application.api import app_state
    from atlas.paper.store import PaperStoreError

    try:
        app_state.paper_engine.refresh_account(account_id)
        return paper_analytics.account_performance(app_state.paper_engine, account_id)
    except PaperStoreError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# News
# ---------------------------------------------------------------------------
@router.get("/news")
def news(
    feed: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    refresh: bool = False,
) -> dict:
    if feed:
        try:
            items = news_mod.fetch_rss(feed, source=feed)
        except Exception:  # noqa: BLE001 - best-effort
            items = []
    else:
        # Cached by default so the dashboard stays responsive; ?refresh=true
        # forces a live fetch.
        items = news_mod.fetch_all(use_cache=not refresh)
    return news_mod.paginate(items, page=page, page_size=page_size)


# ---------------------------------------------------------------------------
# Strategy agent
# ---------------------------------------------------------------------------
@router.post("/agent/analyze")
def agent_analyze(body: AgentRequest) -> dict:
    candles = _to_candles(body.candles, body.symbol)
    agent = StrategyAgent()
    return agent.analyze(body.symbol, candles, fast=body.fast, slow=body.slow)


@router.post("/agent/stream")
def agent_stream(body: AgentRequest) -> StreamingResponse:
    candles = _to_candles(body.candles, body.symbol)
    agent = StrategyAgent()

    event_queue: "queue.Queue[dict | None]" = queue.Queue()

    def emit(event) -> None:
        event_queue.put({"stage": event.stage, "message": event.message, "timestamp": event.timestamp})

    def run() -> None:
        try:
            result = agent.analyze(body.symbol, candles, fast=body.fast, slow=body.slow, emit=emit)
            event_queue.put({"stage": "result", "data": result})
        except Exception as exc:  # noqa: BLE001 - surface to client then end stream
            event_queue.put({"stage": "error", "message": str(exc)})
        finally:
            event_queue.put(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    def stream():
        while True:
            try:
                payload = event_queue.get(timeout=30)
            except queue.Empty:
                yield f"data: {json.dumps({'stage': 'heartbeat'})}\n\n"
                continue
            if payload is None:
                break
            yield f"data: {json.dumps(payload, default=str)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Broker (G4): status + sandbox order routing through RiskGate
# ---------------------------------------------------------------------------
class SandboxOrderRequest(BaseModel):
    account_id: str = ""
    broker: str | None = None
    venue: str | None = None
    symbol: str = ""
    market: str | None = None
    side: str
    order_type: str = "market"
    quantity: float = 0.0
    entry_price: float | None = None
    limit_price: float | None = None
    stop_loss_price: float | None = None
    reference_price: float | None = None
    client_order_id: str | None = None
    # Whop venue fields (used when broker/venue == "whop")
    instrument_type: str = "perpetual"
    size: str | float | None = None
    notional: str | float | None = None
    leverage: int = 1
    reduce_only: bool | None = None
    trigger_price: str | float | None = None
    slippage_bps: int | None = None
    idempotency_key: str | None = None


def _serialize_order(order) -> dict | None:
    if order is None:
        return None
    return {
        "id": order.id,
        "symbol": order.symbol,
        "side": order.side,
        "order_type": order.order_type,
        "quantity": order.quantity,
        "filled_quantity": order.filled_quantity,
        "status": order.status,
        "limit_price": order.limit_price,
        "stop_price": order.stop_price,
        "created_at": order.created_at,
    }


def _serialize_result(result) -> dict:
    return {
        "submitted": result.submitted,
        "reason": result.reason,
        "risk_approved": result.risk_approved,
        "max_allowed_loss": result.max_allowed_loss,
        "broker": result.broker,
        "risk_reason": result.risk_reason,
        "order": _serialize_order(result.order),
    }


@router.get("/broker/status")
def broker_status_endpoint() -> dict:
    return broker_status()


@router.post("/broker/orders")
async def broker_submit_order(
    body: SandboxOrderRequest,
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
) -> dict:
    from datetime import UTC, datetime

    from atlas.application.api import app_state
    from atlas.application.whop_broker_routes import (
        WhopVenueOrderRequest,
        submit_whop_broker_order,
    )
    from atlas.models import Side, TradeProposal
    from atlas.risk import RiskConfig, RiskGate

    if (body.broker or body.venue or "").strip().lower() == "whop":
        venue_body = WhopVenueOrderRequest(
            broker="whop",
            venue="whop",
            account_id=body.account_id,
            symbol=body.symbol or body.market or "",
            market=body.market,
            instrument_type=body.instrument_type if body.instrument_type in ("perpetual", "spot") else "perpetual",
            side=body.side if body.side in ("buy", "sell") else "buy",
            order_type=body.order_type if body.order_type in ("market", "limit", "stop_loss", "take_profit") else "market",
            quantity=body.quantity,
            size=body.size,
            notional=body.notional,
            leverage=body.leverage,
            reduce_only=body.reduce_only,
            limit_price=body.limit_price,
            trigger_price=body.trigger_price,
            reference_price=body.reference_price or body.entry_price,
            stop_loss_price=body.stop_loss_price,
            slippage_bps=body.slippage_bps,
            client_order_id=body.client_order_id,
            idempotency_key=body.idempotency_key,
        )
        return await submit_whop_broker_order(venue_body, request, user)

    registry = default_registry()
    # Demo/sandbox orders never default to the live Whop venue; Whop requires
    # explicit selection and goes through submit_whop_broker_order above.
    requested = (body.broker or "").strip().lower()
    adapter = registry.get(requested) if requested else registry.first_available_sandbox()
    if adapter is None or adapter.name == "whop" or not adapter.available():
        return {
            "submitted": False,
            "reason": "no sandbox broker configured (set the provider env contract)",
            "risk_approved": False,
            "max_allowed_loss": 0.0,
            "broker": body.broker,
            "risk_reason": None,
            "order": None,
        }

    account = app_state.paper_engine.store.get_account(body.account_id)
    if account is None:
        return {
            "submitted": False,
            "reason": f"unknown paper account: {body.account_id}",
            "risk_approved": False,
            "max_allowed_loss": 0.0,
            "broker": adapter.name,
            "risk_reason": None,
            "order": None,
        }
    equity = float(account.total_equity)
    entry = body.entry_price or body.limit_price or body.reference_price
    if entry is None or entry <= 0:
        return {
            "submitted": False,
            "reason": "entry price must be positive for sandbox risk evaluation",
            "risk_approved": False,
            "max_allowed_loss": 0.0,
            "broker": adapter.name,
            "risk_reason": None,
            "order": None,
        }
    stop = body.stop_loss_price
    if stop is None or abs(entry - stop) < 1e-9:
        # Honest default: a tight stop so risk_per_unit is positive; oversized
        # trades are still rejected by the per-trade loss gate.
        stop = entry * 0.999

    proposal = TradeProposal(
        symbol=body.symbol,
        side=Side(body.side.lower()),
        entry_price=float(entry),
        stop_price=float(stop),
        quantity=float(body.quantity),
        rationale=f"sandbox order:{adapter.name}",
        created_at=datetime.now(UTC),
    )
    request = BrokerOrderRequest(
        symbol=body.symbol,
        side=body.side.lower(),
        order_type=body.order_type,
        quantity=float(body.quantity),
        limit_price=body.limit_price,
        stop_price=body.stop_loss_price,
        client_order_id=body.client_order_id,
    )
    from atlas.broker.local_demo import LocalDemoBrokerAdapter

    try:
        result = submit_through_riskgate(
            adapter,
            request,
            proposal,
            RiskGate(RiskConfig()),
            current_equity=equity,
        )
    except Exception as exc:  # noqa: BLE001 - broker transport failure is a result, not a crash
        transport_error = f"{adapter.name} transport error: {type(exc).__name__}: {exc}"[:300]
        result = None
    else:
        transport_error = result.reason if not result.submitted and "transport error" in result.reason else None

    if transport_error is not None:
        # External demo venue unreachable: keep demo trading usable with an
        # explicitly labeled local simulation (still RiskGate-approved above).
        fallback = submit_through_riskgate(
            LocalDemoBrokerAdapter(),
            request,
            proposal,
            RiskGate(RiskConfig()),
            current_equity=equity,
        )
        payload = _serialize_result(fallback)
        payload["reason"] = f"local demo fill ({adapter.name} unreachable: {transport_error})"[:400]
        payload["fallback_broker"] = "atlas_demo"
        return payload
    return _serialize_result(result)


# ---------------------------------------------------------------------------
# Pre-trade recommendations (every market with a live provider)
# ---------------------------------------------------------------------------
DEMO_STARTING_CAPITAL = 10_000.0


def _account_risk(account_id: str) -> tuple[float, float, float]:
    """Equity, per-trade risk fraction and spendable cash used for sizing."""
    from atlas.application.api import app_state

    config = app_state.risk_gate.config
    risk_pct = float(config.max_risk_per_trade_pct)
    account = app_state.paper_engine.store.get_account(account_id)
    if account is None:
        # No account yet: size against the demo default so the preview matches what
        # /elite/demo/trade will open the account with.
        return DEMO_STARTING_CAPITAL, risk_pct, DEMO_STARTING_CAPITAL
    return float(account.total_equity), risk_pct, float(account.available_balance)


def _serialize_account(account) -> dict | None:
    if account is None:
        return None
    return {
        "account_id": account.account_id,
        "name": account.name,
        "status": account.status,
        "cash_balance": float(account.cash_balance),
        "available_balance": float(account.available_balance),
        "total_equity": float(account.total_equity),
        "realized_pnl": float(account.realized_pnl),
        "unrealized_pnl": float(account.unrealized_pnl),
    }


def _serialize_paper_order(order) -> dict | None:
    if order is None:
        return None
    return {
        "order_id": order.order_id,
        "symbol": order.symbol,
        "side": order.side.value,
        "order_type": order.order_type.value,
        "quantity": float(order.quantity),
        "filled_quantity": float(order.filled_quantity),
        "status": order.status.value,
        "average_fill_price": float(order.average_fill_price) if order.average_fill_price else None,
        "stop_loss_price": float(order.stop_loss_price) if order.stop_loss_price else None,
        "take_profit_price": float(order.take_profit_price) if order.take_profit_price else None,
        "fee_total": float(order.fee_total),
        "reject_reason": order.reject_reason,
        "created_at": order.created_at,
    }


@router.get("/recommendations")
def recommendations(
    asset_class: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    account_id: str = "demo",
    refresh: bool = False,
    include_no_trade: bool = False,
    record: bool = True,
    require_confluence: bool = False,
    personalized: bool = False,
) -> dict:
    """What to trade right now, ranked, across every market with real data.

    When ``personalized=1`` the feed is filtered by the caller's TraderProfile:
    only symbols whose asset_class is in the profile's ``markets`` (and, when the
    profile lists explicit instruments, only those instruments) are returned.
    """
    from atlas.application.api import app_state
    from atlas.markets import recommendations as rec_mod
    from atlas.markets import track_record as track_mod

    equity, risk_pct, cash = _account_risk(account_id)
    payload = rec_mod.recommend(
        asset_class=asset_class,
        limit=limit,
        equity=equity,
        risk_pct=risk_pct,
        max_notional=cash * rec_mod.RISK_HEADROOM,
        refresh=refresh,
        include_no_trade=include_no_trade,
        require_confluence=require_confluence,
    )
    # Only live provider data is ever written to the prediction ledger.
    recorded = (
        track_mod.persist_predictions(app_state.ledger_service, payload["recommendations"])
        if payload.get("live") and record
        else 0
    )
    payload["recorded_predictions"] = recorded
    payload["account_id"] = account_id

    if personalized:
        profile = app_state.trader_profile_store.get_or_create("default")
        markets = set(profile.markets or [])
        instruments = set(profile.instruments or [])
        before = len(payload["recommendations"])

        def _keep(item: dict) -> bool:
            if markets and item.get("asset_class") not in markets:
                return False
            if instruments and item.get("symbol") not in instruments:
                return False
            return True

        payload["recommendations"] = [i for i in payload["recommendations"] if _keep(i)]
        payload["personalized"] = True
        payload["profile"] = {
            "markets": sorted(markets),
            "instruments": sorted(instruments),
        }
        payload["filtered_from"] = before
    return payload


@router.get("/self-vet")
def self_vet(samples: int = Query(40, ge=5, le=120), refresh: bool = False) -> dict:
    """Walk-forward replay of the recommendation model over real history."""
    from atlas.markets import recommendations as rec_mod

    return rec_mod.self_vet(samples=samples, refresh=refresh)


@router.get("/track-record")
def track_record(limit: int = Query(100, ge=1, le=500), resolve_pending: bool = True) -> dict:
    """Grade every recorded recommendation: right vs wrong, with percentages."""
    from atlas.application.api import app_state
    from atlas.markets import track_record as track_mod

    return track_mod.report(
        app_state.ledger_service, limit=limit, resolve_pending=resolve_pending
    )


@router.get("/recommendations/export")
def recommendations_export(
    asset_class: str | None = None,
    limit: int = Query(100, ge=1, le=200),
    account_id: str = "demo",
    refresh: bool = False,
) -> Response:
    """CSV of the current idea sheet, sized for the given paper account."""
    from atlas.application.api import app_state
    from atlas.markets import recommendations as rec_mod

    equity, risk_pct, cash = _account_risk(account_id)
    payload = rec_mod.recommend(
        asset_class=asset_class,
        limit=limit,
        equity=equity,
        risk_pct=risk_pct,
        max_notional=cash * rec_mod.RISK_HEADROOM,
        refresh=refresh,
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "symbol",
            "asset_class",
            "side",
            "probability",
            "confidence_pct",
            "last_price",
            "entry",
            "stop",
            "target",
            "rr",
            "quantity",
            "notional",
            "risk_amount",
            "blocked_reason",
            "timeframe",
            "provider",
            "decision_candle_timestamp",
        ]
    )
    for item in payload["recommendations"]:
        levels = item.get("levels") or {}
        sizing = item.get("sizing") or {}
        writer.writerow(
            [
                item.get("symbol"),
                item.get("asset_class"),
                item.get("side"),
                item.get("probability"),
                item.get("confidence_pct"),
                item.get("last_price"),
                levels.get("entry"),
                levels.get("stop"),
                levels.get("target"),
                levels.get("rr"),
                sizing.get("quantity"),
                sizing.get("notional"),
                sizing.get("actual_risk"),
                sizing.get("blocked_reason"),
                item.get("timeframe"),
                item.get("provider"),
                item.get("decision_candle_timestamp"),
            ]
        )
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="atlas-recommendations.csv"'},
    )


@router.get("/track-record/export")
def track_record_export(
    limit: int = Query(200, ge=1, le=500),
    asset_class: str | None = None,
) -> Response:
    """CSV of every recorded prediction with its graded outcome."""
    from atlas.application.api import app_state
    from atlas.markets import track_record as track_mod

    report = track_mod.report(app_state.ledger_service, limit=limit)
    rows = [
        row
        for row in report["rows"]
        if asset_class is None or row.get("asset_class") == asset_class
    ]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "symbol",
            "asset_class",
            "timeframe",
            "side",
            "confidence_pct",
            "decided_at",
            "horizon_bars",
            "status",
            "correct",
            "return_pct",
            "data_source",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.get("symbol"),
                row.get("asset_class"),
                row.get("timeframe"),
                row.get("side"),
                row.get("confidence_pct"),
                row.get("decided_at"),
                row.get("horizon_bars"),
                row.get("status"),
                row.get("correct"),
                row.get("return_pct"),
                row.get("data_source"),
            ]
        )
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="atlas-track-record.csv"'},
    )


# ---------------------------------------------------------------------------
# Demo trading (paper engine, RiskGate authoritative)
# ---------------------------------------------------------------------------
class DemoAccountRequest(BaseModel):
    account_id: str = "demo"
    name: str = "Demo Trading"
    initial_capital: float = 10_000.0


class DemoTradeRequest(BaseModel):
    account_id: str = "demo"
    symbol: str
    side: str | None = None
    quantity: float | None = None
    risk_pct: float | None = None


def _live_marks(symbols: list[str]) -> dict[str, float]:
    """Latest close per symbol from the same feeds the recommendation engine uses.

    Best effort only: a marking failure must never break a read endpoint. Disabled
    under pytest and by ``ATLAS_LIVE_MARKS=0`` so the suite stays offline.
    """
    if not symbols:
        return {}
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("ATLAS_LIVE_MARKS", "1") != "1":
        return {}
    try:
        from atlas.markets import recommendations as rec_mod

        candles, _skipped = rec_mod.candles_by_symbol(symbols)
        return {symbol: float(series[-1].close) for symbol, series in candles.items() if series}
    except Exception:  # noqa: BLE001 - stale marks beat a failed request
        return {}


def mark_open_positions(account_ids: list[str] | None = None) -> int:
    """Mark open positions to the latest close, then refresh each account snapshot.

    ``refresh_account`` only recomputes equity from whatever marks are already
    stored, so without this a position opened days ago keeps a $0.00 P&L and the
    dashboard reports a flat book while the market has moved.
    """
    from atlas.application.api import app_state
    from atlas.paper.models import PositionStatus

    try:
        if account_ids is None:
            account_ids = [a.account_id for a in app_state.paper_engine.list_accounts()]
    except Exception:  # noqa: BLE001
        return 0

    open_symbols: dict[str, list[str]] = {}
    wanted: set[str] = set()
    for account_id in account_ids:
        try:
            rows = [
                p
                for p in app_state.paper_engine.store.list_positions(account_id)
                if p.status == PositionStatus.OPEN
            ]
        except Exception:  # noqa: BLE001
            continue
        if rows:
            open_symbols[account_id] = [p.symbol for p in rows]
            wanted.update(p.symbol for p in rows)

    marks = _live_marks(sorted(wanted))
    if not marks:
        return 0

    marked = 0
    for account_id, symbols in open_symbols.items():
        for symbol in symbols:
            price = marks.get(symbol)
            if price is None:
                continue
            try:
                if app_state.paper_engine.mark_position(account_id, symbol, price) is not None:
                    marked += 1
            except Exception:  # noqa: BLE001 - one bad symbol must not stop the sweep
                continue
    return marked


@router.get("/demo/account")
def demo_accounts() -> dict:
    from atlas.application.api import app_state

    # Price the book before snapshotting it, otherwise an opened-days-ago position
    # still reports a $0.00 P&L while the market has moved against it.
    mark_open_positions()

    accounts = []
    for account in app_state.paper_engine.list_accounts():
        try:
            # Refresh the stored snapshot so equity/available balance reflect the
            # current marks (and short liabilities) instead of a stale order-time row.
            accounts.append(app_state.paper_engine.refresh_account(account.account_id))
        except Exception:  # noqa: BLE001 - a read must never fail on one bad row
            accounts.append(account)
    return {
        "count": len(accounts),
        "accounts": [
            {**_serialize_account(a), "demo": bool((getattr(a, "metadata", None) or {}).get("demo"))}
            for a in accounts
        ],
    }


@router.post("/demo/account")
def create_demo_account(body: DemoAccountRequest) -> dict:
    from atlas.application.api import app_state

    existing = app_state.paper_engine.store.get_account(body.account_id)
    if existing is not None:
        return {"created": False, "reason": "account already exists", "account": _serialize_account(existing)}
    account = app_state.paper_engine.create_account(
        account_id=body.account_id,
        name=body.name,
        initial_capital=body.initial_capital,
        metadata={"demo": True, "created_via": "demo_endpoint", "paper_only": True},
    )
    return {"created": True, "reason": None, "account": _serialize_account(account)}


def run_demo_trade(body: DemoTradeRequest) -> dict:
    """Execute a demo trade that *requires* a live pre-trade read and RiskGate approval.

    Shared by the ``/elite/demo/trade`` route and by the alert sweep, so a fill
    triggered by an alert goes through exactly the same live read, the same sizing
    and the same RiskGate decision as a fill clicked in the UI.
    """
    from atlas.application.api import app_state
    from atlas.markets import recommendations as rec_mod
    from atlas.markets import track_record as track_mod
    from atlas.models import Side, TradeProposal
    from atlas.paper.store import PaperStoreError

    symbol = body.symbol.strip()
    market = rec_mod.market_for(symbol)
    if market is None:
        return {
            "executed": False,
            "reason": f"{symbol} is not in the live recommendation universe (no configured provider)",
            "pre_trade": None,
            "risk": None,
            "order": None,
        }

    account = app_state.paper_engine.store.get_account(body.account_id)
    if account is None:
        try:
            account = app_state.paper_engine.create_account(
                account_id=body.account_id,
                name=f"Demo {body.account_id}",
                initial_capital=10_000.0,
                metadata={"demo": True, "created_via": "demo_trade", "paper_only": True},
            )
        except PaperStoreError as exc:
            return {"executed": False, "reason": str(exc), "pre_trade": None, "risk": None, "order": None}

    equity = float(account.total_equity)
    cash = float(account.available_balance)
    config = app_state.risk_gate.config
    risk_pct = float(body.risk_pct) if body.risk_pct is not None else float(config.max_risk_per_trade_pct)
    read = rec_mod.recommend(
        asset_class=market.asset_class,
        limit=100,
        equity=equity,
        risk_pct=risk_pct,
        max_notional=cash * rec_mod.RISK_HEADROOM,
        include_no_trade=True,
    )
    item = next((i for i in read["recommendations"] if i["symbol"] == symbol), None)
    if item is None:
        return {
            "executed": False,
            "reason": "no live market data for this symbol right now",
            "pre_trade": None,
            "risk": None,
            "order": None,
        }

    side = item["side"]
    if side == "no_trade":
        return {
            "executed": False,
            "reason": "ATLAS has no actionable edge on this symbol (score inside the neutral band)",
            "pre_trade": item,
            "risk": None,
            "order": None,
        }
    order_side = "buy" if side == "long" else "sell"
    if body.side:
        # Accept both vocabularies: the ideas feed says long/short, orders say buy/sell.
        requested = {"long": "buy", "buy": "buy", "short": "sell", "sell": "sell"}.get(
            body.side.strip().lower()
        )
        if requested is None:
            return {
                "executed": False,
                "reason": f"unknown side '{body.side}' (expected long/short or buy/sell)",
                "pre_trade": item,
                "risk": None,
                "order": None,
            }
        if requested != order_side:
            return {
                "executed": False,
                "reason": f"requested side '{body.side}' contradicts the live read ({side})",
                "pre_trade": item,
                "risk": None,
                "order": None,
            }

    levels = item["levels"]
    sizing = rec_mod.size_position(
        equity=equity,
        risk_pct=risk_pct,
        entry=levels["entry"],
        stop=levels["stop"],
        max_notional=cash * rec_mod.RISK_HEADROOM,
    )
    if body.quantity is not None:
        quantity = float(body.quantity)
    elif sizing.get("blocked_reason"):
        return {
            "executed": False,
            "reason": str(sizing["blocked_reason"]),
            "pre_trade": item,
            "risk": None,
            "order": None,
        }
    else:
        quantity = float(sizing["quantity"])
    if quantity <= 0:
        return {
            "executed": False,
            "reason": "no spendable cash on this account (open positions use the available balance)",
            "pre_trade": item,
            "risk": None,
            "order": None,
        }

    proposal = TradeProposal(
        symbol=symbol,
        side=Side(order_side),
        entry_price=float(levels["entry"]),
        stop_price=float(levels["stop"]),
        quantity=quantity,
        rationale="demo trade from live recommendation",
        created_at=datetime.now(UTC),
    )
    decision = app_state.risk_gate.evaluate(proposal, current_equity=equity, mode="paper")
    risk_payload = {
        "approved": decision.approved,
        "reason": decision.reason,
        "max_allowed_loss": decision.max_allowed_loss,
        "proposed_loss": round(abs(proposal.entry_price - proposal.stop_price) * quantity, 2),
        "equity": equity,
        "risk_pct": risk_pct,
    }
    if not decision.approved:
        return {
            "executed": False,
            "reason": f"RiskGate rejected the order: {decision.reason}",
            "pre_trade": item,
            "risk": risk_payload,
            "order": None,
        }

    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M")
    idempotency_key = f"demo:{body.account_id}:{symbol}:{order_side}:{levels['entry']}:{stamp}"
    try:
        order = app_state.paper_engine.submit_order(
            account_id=body.account_id,
            symbol=symbol,
            side=order_side,
            order_type="market",
            quantity=quantity,
            idempotency_key=idempotency_key,
            reference_price=levels["entry"],
            stop_loss_price=levels["stop"],
            take_profit_price=levels["target"],
            note="demo trade from live recommendation",
            metadata={"confidence": item["confidence"], "reasons": item["reasons"]},
        )
    except Exception as exc:  # noqa: BLE001 - surface engine failures verbatim
        return {
            "executed": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "pre_trade": item,
            "risk": risk_payload,
            "order": None,
        }

    executed = order.status.value in {"FILLED", "PARTIALLY_FILLED", "ACCEPTED"}
    # Link the trade to the prediction that justified it (paper -> prediction audit).
    try:
        history = [
            p
            for p in app_state.ledger_service.list_predictions(model_id=track_mod.MODEL_ID)
            if p.instrument == symbol
        ]
        if history:
            app_state.ledger_service.link_prediction(
                history[-1].prediction_id,
                account_id=body.account_id,
                order_id=order.order_id,
                link_type="demo_trade",
                metadata={"execution_id": order.order_id, "side": order_side},
            )
    except Exception:  # noqa: BLE001 - audit linking is best effort
        pass

    refreshed = app_state.paper_engine.store.get_account(body.account_id)
    if executed:
        try:
            from atlas.application import notifications as notify_mod

            notify_mod.notify_fill(
                {
                    "account_id": body.account_id,
                    "symbol": symbol,
                    "side": order_side,
                    "quantity": float(order.filled_quantity or quantity),
                    "average_fill_price": (
                        float(order.average_fill_price)
                        if order.average_fill_price
                        else levels["entry"]
                    ),
                    "reason": order.reject_reason or f"order {order.status.value.lower()}",
                    "confidence": item["confidence"],
                }
            )
        except Exception:  # noqa: BLE001 - a notification must never fail a fill
            pass
    return {
        "executed": executed,
        "reason": order.reject_reason or f"order {order.status.value.lower()}",
        "pre_trade": item,
        "risk": risk_payload,
        "order": _serialize_paper_order(order),
        "account": _serialize_account(refreshed),
    }


@router.post("/demo/trade")
def demo_trade(body: DemoTradeRequest) -> dict:
    """Execute a demo trade from a live recommendation (RiskGate authoritative)."""
    return run_demo_trade(body)


@router.get("/paper/{account_id}/positions")
def paper_positions(account_id: str) -> dict:
    from atlas.application.api import app_state
    from atlas.paper.models import PositionStatus

    # Mark to the latest close first: refresh_account only reprices from stored marks.
    mark_open_positions([account_id])

    try:
        app_state.paper_engine.refresh_account(account_id)
    except Exception:  # noqa: BLE001 - listing positions must still work
        pass

    positions = [
        p
        for p in app_state.paper_engine.store.list_positions(account_id)
        if p.status == PositionStatus.OPEN
    ]
    return {
        "account_id": account_id,
        "count": len(positions),
        "positions": [
            {
                "position_id": p.position_id,
                "symbol": p.symbol,
                "side": p.side.value,
                "quantity": float(p.quantity),
                "average_entry_price": float(p.average_entry_price),
                "current_mark_price": float(p.current_mark_price),
                "unrealized_pnl": float(p.unrealized_pnl),
                "stop_loss_price": float(p.stop_loss_price) if p.stop_loss_price else None,
                "take_profit_price": float(p.take_profit_price) if p.take_profit_price else None,
                "opened_at": p.opened_at,
            }
            for p in positions
        ],
    }


@router.post("/paper/{account_id}/positions/{position_id}/close")
def close_paper_position(account_id: str, position_id: str) -> dict:
    """Flatten one open paper position at the current mark.

    Closing routes through the same engine (and therefore the same fills, fees and
    balance checks) as every other order — nothing is edited in the database.
    """
    from atlas.application.api import app_state
    from atlas.paper.models import PositionStatus

    position = next(
        (
            p
            for p in app_state.paper_engine.store.list_positions(account_id)
            if p.position_id == position_id and p.status == PositionStatus.OPEN
        ),
        None,
    )
    if position is None:
        raise HTTPException(status_code=404, detail=f"open position not found: {position_id}")

    exit_side = "sell" if position.side.value == "buy" else "buy"
    mark = float(position.current_mark_price or position.average_entry_price)
    try:
        order = app_state.paper_engine.submit_order(
            account_id=account_id,
            symbol=position.symbol,
            side=exit_side,
            order_type="market",
            quantity=float(position.quantity),
            idempotency_key=f"close:{account_id}:{position_id}",
            reference_price=mark,
            note="close position",
        )
    except Exception as exc:  # noqa: BLE001 - surface engine failures verbatim
        raise HTTPException(status_code=409, detail=f"{type(exc).__name__}: {exc}") from exc

    refreshed = app_state.paper_engine.store.get_account(account_id)
    return {
        "closed": order.status.value in {"FILLED", "PARTIALLY_FILLED", "ACCEPTED"},
        "reason": order.reject_reason or f"order {order.status.value.lower()}",
        "position_id": position_id,
        "symbol": position.symbol,
        "side": exit_side,
        "quantity": float(position.quantity),
        "reference_price": mark,
        "order": _serialize_paper_order(order),
        "account": _serialize_account(refreshed) if refreshed else None,
    }


@router.get("/paper/{account_id}/trades")
def paper_trades(account_id: str, limit: int = Query(100, ge=1, le=500)) -> dict:
    from atlas.application.api import app_state

    trades = list(reversed(app_state.paper_engine.store.list_trades(account_id)))[:limit]
    return {
        "account_id": account_id,
        "count": len(trades),
        "trades": [
            {
                "trade_id": t.trade_id,
                "symbol": t.symbol,
                "side": t.side.value,
                "quantity": float(t.quantity),
                "entry_price": float(t.entry_price),
                "exit_price": float(t.exit_price),
                "gross_pnl": float(t.gross_pnl),
                "fees": float(t.fees),
                "net_pnl": float(t.net_pnl),
                "opened_at": t.opened_at,
                "closed_at": t.closed_at,
                "note": t.note,
            }
            for t in trades
        ],
    }


# ---------------------------------------------------------------------------
# Backtesting studio
# ---------------------------------------------------------------------------
@router.get("/backtest")
def backtest(
    samples: int = Query(120, ge=20, le=300),
    account_id: str = "demo",
    risk_pct: float | None = None,
    refresh: bool = False,
) -> dict:
    """Replay the model over history with stop/target barriers and real sizing."""
    from atlas.markets import backtest as backtest_mod

    equity, account_risk, _cash = _account_risk(account_id)
    return backtest_mod.run_cached(
        samples=samples,
        equity=equity,
        risk_pct=float(risk_pct) if risk_pct is not None else account_risk,
        refresh=refresh,
    )


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------
class NotificationTestRequest(BaseModel):
    subject: str = "ATLAS test notification"
    message: str = "If you can read this, the notification channel is wired up."


@router.get("/notifications/status")
def notifications_status() -> dict:
    """Which outbound channels are configured (never echoes a secret)."""
    from atlas.application import notifications as notify_mod

    return {**notify_mod.status(), "last_sent": notify_mod.last_sent()}


@router.post("/notifications/test")
def notifications_test(body: NotificationTestRequest) -> dict:
    """Send one test message to every configured channel."""
    from atlas.application import notifications as notify_mod

    return notify_mod.send("test", body.subject, body.message, {"test": True})


@router.post("/notifications/ideas")
def notifications_ideas(
    min_confidence: float = Query(0.30, ge=0.0, le=1.0),
    limit: int = Query(5, ge=1, le=20),
    refresh: bool = False,
) -> dict:
    """Scan, then push the new high-confidence ideas to every configured channel."""
    from atlas.application import notifications as notify_mod
    from atlas.markets import recommendations as rec_mod

    payload = rec_mod.recommend(limit=limit * 4, refresh=refresh)
    result = notify_mod.notify_ideas(
        payload["recommendations"], min_confidence=min_confidence, max_items=limit
    )
    return {
        **result,
        "generated_at": payload["generated_at"],
        "scanned": payload["scanned"],
        "actionable_count": payload["actionable_count"],
    }
