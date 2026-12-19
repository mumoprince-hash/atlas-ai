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

import json
import queue
import threading
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from atlas.intelligence.elite_indicators import compute_indicator, list_indicators
from atlas.intelligence.llm import default_provider
from atlas.intelligence.strategy_agent import StrategyAgent
from atlas.broker import (
    broker_status,
    default_registry,
    submit_through_riskgate,
)
from atlas.broker.models import BrokerOrderRequest
from atlas.market_data import news as news_mod
from atlas.markets import screener as screener_mod
from atlas.paper import analytics as paper_analytics

router = APIRouter(prefix="/elite", tags=["elite-parity"])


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

    return paper_analytics.account_performance(app_state.paper_engine, account_id)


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
    account_id: str
    broker: str | None = None
    symbol: str
    side: str
    order_type: str = "market"
    quantity: float
    entry_price: float | None = None
    limit_price: float | None = None
    stop_loss_price: float | None = None
    reference_price: float | None = None
    client_order_id: str | None = None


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
def broker_submit_order(body: SandboxOrderRequest) -> dict:
    from datetime import UTC, datetime

    from atlas.application.api import app_state
    from atlas.models import Side, TradeProposal
    from atlas.risk import RiskConfig, RiskGate

    registry = default_registry()
    adapter = (
        registry.get(body.broker) if body.broker else registry.first_available()
    )
    if adapter is None or not adapter.available():
        return {
            "submitted": False,
            "reason": "no sandbox broker configured (set the provider env contract)",
            "risk_approved": False,
            "max_allowed_loss": 0.0,
            "broker": body.broker,
            "risk_reason": None,
            "order": None,
        }

    account = app_state.paper_engine.get_account(body.account_id)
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
    result = submit_through_riskgate(
        adapter,
        request,
        proposal,
        RiskGate(RiskConfig()),
        current_equity=equity,
    )
    return _serialize_result(result)
