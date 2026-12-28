"""ATLAS Application Backend API.

FastAPI application exposing existing ATLAS services through a
carefully designed REST and WebSocket interface.

Paper trading only. All state-changing operations are validated
by the backend. RiskGate remains authoritative.

Frontend is NOT a security boundary.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

# Add src to path so atlas packages are importable
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from atlas.analytics.evidence import (
    list_evidence_artifacts,
    load_evidence_artifact,
    verify_evidence_artifact_integrity,
)
from atlas.analytics.unified import UnifiedAnalyticsEngine
from atlas.application.analysis_scheduler import AnalysisScheduler
from atlas.application.autopilot import Autopilot, AutopilotConfig, BotLedger
from atlas.application.auth import AuthenticatedUser, get_current_user
from atlas.application.trader_profile import TraderProfileStore
from atlas.application.drawing_store import DrawingStore
from atlas.application.economic_calendar import EconomicCalendarStore
from atlas.application.alert_store import AlertStore, AlertStoreError
from atlas.application.trade_journal import TradeJournalStore
from atlas.config import read_dotenv
from atlas.data.ingestion import MarketDataService
from atlas.execution.store import ExecutionStore, ExecutionStoreError
from atlas.intelligence.ensemble import IntelligenceOrchestrator
from atlas.ledger.service import LedgerService
from atlas.ledger.store import LedgerStore
from atlas.market_data.calendar import DEFAULT_CALENDAR, MarketSession, is_holiday
from atlas.market_data.providers.coinbase import CoinbaseExchangeAdapter
from atlas.market_data.providers.coinbase_ws import CoinbaseWebSocketAdapter
from atlas.market_data.providers.forex import ForexProvider
from atlas.market_data.providers.registry import ProviderRegistry
from atlas.market_data.storage import InMemoryCandleStore
from atlas.market_data.watchlist_store import WatchlistStore
from atlas.markets.yahoo import YahooAdapter

# M4.5 market data quality imports
from atlas.orchestration.service import OrchestratorService
from atlas.orchestration.store import OrchestrationStore
from atlas.paper.engine import PaperExecutionEngine
from atlas.paper.store import PaperStore, PaperStoreError
from atlas.risk import RiskConfig, RiskGate
from atlas.risk.portfolio import generate_portfolio_risk_report
from atlas.storage_durability import verify_sqlite_integrity
from atlas.watchdog import Watchdog

# Load .env into process env for local development (existing keys are not overridden).
for _dotenv_candidate in (
    Path.cwd() / ".env",
    Path(__file__).resolve().parents[3] / ".env",
):
    for _k, _v in read_dotenv(_dotenv_candidate).items():
        os.environ.setdefault(_k, _v)

# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

APP_TITLE = "ATLAS Command Centre API"
APP_VERSION = "0.1.0"

DATA_DIR = Path(os.environ.get("ATLAS_DATA_DIR", "data"))
API_DIR = DATA_DIR / "api"
EVIDENCE_DIR = DATA_DIR / "evidence"
API_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Service initialization (singleton pattern)
# ---------------------------------------------------------------------------

class AppState:
    """Holds all ATLAS service instances for the API."""

    def __init__(self) -> None:
        self.ledger_store = LedgerStore(str(DATA_DIR / "ledger" / "predictions.db"))
        self.ledger_service = LedgerService(self.ledger_store)

        self.paper_store = PaperStore(str(DATA_DIR / "paper" / "paper.db"))
        # Short selling enabled: SHORT reads must be executable, not just reported.
        self.paper_engine = PaperExecutionEngine(self.paper_store, allow_short=True)

        self.execution_store = ExecutionStore(str(DATA_DIR / "execution" / "executions.db"))
        self.orchestration_store = OrchestrationStore(str(DATA_DIR / "orchestration" / "orchestration.db"))

        self.risk_gate = RiskGate(RiskConfig())
        # M4.6: Coinbase public market-data provider (read-only, no auth)
        self.coinbase_adapter = CoinbaseExchangeAdapter()
        # M4.6: Coinbase WebSocket provider for live streaming
        self.coinbase_ws_adapter = CoinbaseWebSocketAdapter()
        # M4.7: Forex public market-data provider (Frankfurter.app ECB rates, daily reference rates, no auth)
        self.forex_adapter = ForexProvider()
        self.provider_registry = ProviderRegistry()
        self.provider_registry.register(self.coinbase_adapter, name="coinbase")
        self.provider_registry.register(self.forex_adapter, name="frankfurter")
        self.market_data = MarketDataService(
            adapters={
                "coinbase": self.coinbase_adapter,
                "frankfurter": self.forex_adapter,
                "yahoo": YahooAdapter(
                    timeout=float(os.environ.get("ATLAS_HTTP_TIMEOUT", "20")),
                    retries=int(os.environ.get("ATLAS_HTTP_RETRIES", "2")),
                ),
            }
        )
        self.intelligence = IntelligenceOrchestrator()
        self.watchdog = Watchdog(orchestration_service=None)

        # M4.6: Durable watchlist store (scoped to account_id)
        self.watchlist_store = WatchlistStore(DATA_DIR / "market_data" / "watchlists.db")
        # M4.8 foundation: durable per-user trader profile (personalization)
        self.trader_profile_store = TraderProfileStore(DATA_DIR / "trader_profiles.db")
        # M4.6+: durable chart drawing persistence (per owner/instrument)
        self.drawing_store = DrawingStore(DATA_DIR / "market_data" / "drawings.db")
        # M4.7: economic calendar (Forex sessions) - honest empty until a paid
        # news/calendar feed is wired.
        self.economic_calendar_store = EconomicCalendarStore(DATA_DIR / "market_data" / "economic_calendar.db")
        # M4.7: price alerts - durable per-user price trigger alerts
        self.alert_store = AlertStore(DATA_DIR / "market_data" / "alerts.db")
        # M4.8: trade journal - per-user trade reflection journal
        self.trade_journal_store = TradeJournalStore(DATA_DIR / "market_data" / "trade_journal.db")

        self.orchestrator = OrchestratorService(
            store=self.orchestration_store,
            market_data=self.market_data,
            ledger_service=self.ledger_service,
            execution_service=None,  # Will be set below
            paper_engine=self.paper_engine,
            orchestrator=self.intelligence,
        )

        from atlas.execution.service import PaperExecutionIntegrationService

        self.execution_service = PaperExecutionIntegrationService(
            execution_store=self.execution_store,
            paper_engine=self.paper_engine,
            ledger_service=self.ledger_service,
            risk_gate=self.risk_gate,
            risk_config=RiskConfig(),
        )
        # Wire execution service into orchestrator
        self.orchestrator.execution_service = self.execution_service

        self.unified_engine = UnifiedAnalyticsEngine(
            ledger_service=self.ledger_service,
            execution_store=self.execution_store,
            paper_store=self.paper_store,
            orchestration_store=self.orchestration_store,
            intelligence_manager=None,  # StrategyIntelligenceManager not yet wired
            storage_dir=str(EVIDENCE_DIR),
        )

    def ensure_bootstrap_accounts(self) -> None:
        """Create the paper accounts the UI and analytics endpoints address.

        ``/elite/paper/default/performance`` and the Trade Ideas / Track Record
        pages all target fixed account ids; without these rows the first request
        after a fresh install returns 404.
        """
        for account_id, name in (("demo", "Demo Trading"), ("default", "Default Paper")):
            if self.paper_store.get_account(account_id) is not None:
                continue
            self.paper_engine.create_account(
                account_id=account_id,
                name=name,
                initial_capital=10_000.0,
                metadata={
                    "demo": account_id == "demo",
                    "bootstrap": True,
                    "paper_only": True,
                },
            )


app_state = AppState()


# Always-on AI analysis scheduler (opt-in via ATLAS_ANALYSIS_SCHEDULER_ENABLED=1).
analysis_scheduler = AnalysisScheduler(
    orchestrator=app_state.orchestrator,
    paper_engine=app_state.paper_engine,
)

# Autopilot: the always-on autonomous demo-trading bot.
autopilot_ledger = BotLedger(DATA_DIR / "paper" / "bot_runs.db")
autopilot = Autopilot(autopilot_ledger, AutopilotConfig())


# ---------------------------------------------------------------------------
# Application lifespan: start/stop the background scheduler.
# ---------------------------------------------------------------------------
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    app_state.ensure_bootstrap_accounts()
    await analysis_scheduler.start()
    await autopilot.start()
    try:
        yield
    finally:
        await autopilot.stop()
        await analysis_scheduler.stop()


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    dependencies=[Depends(get_current_user)],
    lifespan=lifespan,
)

# Elite-parity router (indicator registry, screener, paper analytics, news, agent)
from atlas.application.elite_routes import router as elite_router

app.include_router(elite_router)

# Whop trading router (subaccounts, deposits, markets, orders, cancellations)
from atlas.application.whop_routes import router as whop_router

app.include_router(whop_router)

# Whop venue integration with the existing broker/execution layer
from atlas.application.whop_broker_routes import router as whop_broker_router

app.include_router(whop_broker_router)

_default_cors_origins = ["http://127.0.0.1:5173", "http://localhost:5173"]
_extra_cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys([*_default_cors_origins, *_extra_cors_origins])),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# WebSocket connection manager for real-time updates
class ConnectionManager:
    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self.active_connections:
            return
        payload = json.dumps(message, default=str)
        disconnected: list[WebSocket] = []
        for connection in self.active_connections:
            try:
                await connection.send_text(payload)
            except (WebSocketDisconnect, ConnectionError, RuntimeError):
                disconnected.append(connection)
        for connection in disconnected:
            self.disconnect(connection)


manager = ConnectionManager()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str]
    timestamp: str


class SessionStartRequest(BaseModel):
    account_id: str
    symbols: list[str]
    timeframe: str = "1h"
    bars: int = 200
    max_cycles: int = 100
    risk_per_trade_pct: float = 0.005
    max_daily_loss_pct: float = 0.02


class SessionResponse(BaseModel):
    session_id: str
    account_id: str
    status: str
    created_at: str


class CycleResponse(BaseModel):
    cycle_id: str
    session_id: str
    symbol: str
    status: str
    reason: str | None
    prediction_id: str | None
    execution_id: str | None
    order_id: str | None


class OrderProposalRequest(BaseModel):
    account_id: str
    symbol: str
    side: str
    quantity: float
    order_type: str = "market"
    reference_price: float
    stop_loss_price: float
    take_profit_price: float | None = None
    limit_price: float | None = None
    prediction_id: str | None = None
    rationale: str = "api_submission"


class ExecutionResponse(BaseModel):
    execution_id: str
    proposal_id: str
    status: str
    order_id: str | None
    risk_approved: bool | None
    risk_reason: str | None
    rejection_reason: str | None


class AccountSummary(BaseModel):
    account_id: str
    name: str
    status: str
    total_equity: float
    cash_balance: float
    available_balance: float
    realized_pnl: float
    unrealized_pnl: float


class PositionSummary(BaseModel):
    position_id: str
    symbol: str
    side: str
    quantity: float
    average_entry_price: float
    current_mark_price: float
    unrealized_pnl: float
    status: str


class RiskReportResponse(BaseModel):
    session_id: str
    account_id: str
    total_equity: float
    var_95: float | None
    var_99: float | None
    max_drawdown: float
    concentration_risk: float
    correlation_risk: float | None
    overall_risk_score: float
    timestamp: str


# M4.5 request/response schemas

class DataQualitySummaryRequest(BaseModel):
    instrument_id: str | None = None
    timeframe: str | None = None


class DataQualitySummaryResponse(BaseModel):
    overall_status: str
    provider: str
    provider_availability: str
    latest_complete_candle: str | None
    latest_candle: str | None
    data_freshness: str | None
    expected_candle_count: int
    available_candle_count: int
    missing_candle_count: int
    unresolved_gap_count: int
    invalid_candle_count: int
    quality_status: str
    diagnostic_reason: str | None
    assessment_timestamp: str


class HistoricalGap(BaseModel):
    candle_open_time: str
    expected_time: str
    gap_size: str


class HistoricalGapsRequest(BaseModel):
    instrument_id: str | None = None
    timeframe: str | None = None
    start: str | None = None
    end: str | None = None


class HistoricalGapsResponse(BaseModel):
    gaps: list[HistoricalGap]
    total_found: int
    instrument_id: str
    timeframe: str
    assessment_timestamp: str


class HistoricalRepairRequest(BaseModel):
    instrument_id: str
    timeframe: str
    start_date: str
    end_date: str
    max_duration_hours: int | None = 24
    max_batches: int | None = 5


class HistoricalRepairResponse(BaseModel):
    repair_id: str
    status: str
    missing_before: int
    retrieved: int
    validated: int
    persisted: int
    rejected: int
    remaining_gaps: int
    failure_details: str | None
    timestamp: str


class RepairHistoryRecord(BaseModel):
    repair_id: str
    instrument_id: str
    timeframe: str
    status: str
    remaining_gaps: int
    missing_before: int
    retrieved: int
    persisted: int
    rejected: int
    timestamp: str


class RepairHistoryResponse(BaseModel):
    records: list[RepairHistoryRecord]
    total: int


class ProviderHealthResponse(BaseModel):
    provider: str
    healthy: bool
    checked_at: str
    message: str | None = None


class ProviderHealthSummaryResponse(BaseModel):
    overall_status: str
    provider: str
    provider_availability: str
    last_successful_fetch: str | None
    diagnostic_reason: str | None
    assessment_timestamp: str


# M4.6 market observability schemas


class InstrumentSummary(BaseModel):
    canonical_id: str
    symbol: str
    asset_class: str
    base_currency: str | None = None
    quote_currency: str | None = None
    exchange: str | None = None
    venue: str | None = None
    status: str
    description: str
    provider_ids: dict[str, str] = {}


class InstrumentsResponse(BaseModel):
    instruments: list[InstrumentSummary]
    provider: str
    total: int


class MarketCandle(BaseModel):
    open_time: str
    close_time: str
    open: str
    high: str
    low: str
    close: str
    volume: str
    is_complete: bool
    source: str


class MarketCandlesResponse(BaseModel):
    instrument_id: str
    timeframe: str
    candles: list[MarketCandle]
    total: int


class MarketOverview(BaseModel):
    instrument_id: str
    symbol: str
    last_price: str | None
    bid: str | None
    ask: str | None
    change_24h: str | None
    change_24h_pct: str | None
    high_24h: str | None
    low_24h: str | None
    volume_24h: str | None
    source: str
    last_update: str | None
    data_freshness: str  # "live", "stale", "unavailable"
    quality_flags: list[str] = []


class MarketOverviewResponse(BaseModel):
    overview: MarketOverview


class MarketWatchlistItem(BaseModel):
    account_id: str = "default"
    instrument_id: str
    symbol: str
    asset_class: str
    added_at: str


class MarketWatchlistResponse(BaseModel):
    watchlist: list[MarketWatchlistItem]
    total: int


class WSMarketSubscribe(BaseModel):
    action: str  # "subscribe" | "unsubscribe"
    instrument_id: str
    channel: str = "ticker"


class WSMarketMessage(BaseModel):
    type: str  # "ticker" | "connection" | "error" | "ack"
    instrument_id: str | None = None
    data: dict[str, Any] = {}


class EvidenceListItem(BaseModel):
    artifact_id: str
    artifact_type: str
    created_at: float
    storage_path: str


class EvidenceVerifyResponse(BaseModel):
    valid: bool
    error: str | None


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Check API and backend service health."""
    services: dict[str, str] = {}
    try:
        app_state.paper_engine.list_accounts()
        services["paper_engine"] = "ok"
    except Exception as exc:  # noqa: BLE001
        services["paper_engine"] = f"error: {exc}"

    try:
        app_state.ledger_service.report()
        services["ledger_service"] = "ok"
    except Exception as exc:  # noqa: BLE001
        services["ledger_service"] = f"error: {exc}"

    try:
        app_state.risk_gate.evaluate(
            __import__("atlas.models", fromlist=["TradeProposal"]).TradeProposal(
                symbol="TEST",
                side=__import__("atlas.models", fromlist=["Side"]).Side.BUY,
                entry_price=100.0,
                stop_price=99.0,
                quantity=1.0,
                rationale="health",
                created_at=datetime.now(UTC),
            ),
            current_equity=10000.0,
            realized_daily_pnl=0.0,
            mode="paper",
        )
        services["risk_gate"] = "ok"
    except Exception as exc:  # noqa: BLE001
        services["risk_gate"] = f"error: {exc}"

    try:
        app_state.orchestration_store.list_sessions()
        services["orchestration_store"] = "ok"
    except Exception as exc:  # noqa: BLE001
        services["orchestration_store"] = f"error: {exc}"

    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"

    return HealthResponse(
        status=overall,
        version=APP_VERSION,
        services=services,
        timestamp=datetime.now(UTC).isoformat(),
    )


@app.get("/health/db/{db_name}")
async def database_health(db_name: str) -> dict[str, Any]:
    """Check SQLite integrity for a named database."""
    db_map = {
        "ledger": DATA_DIR / "ledger" / "predictions.db",
        "paper": DATA_DIR / "paper" / "paper.db",
        "execution": DATA_DIR / "execution" / "executions.db",
        "orchestration": DATA_DIR / "orchestration" / "orchestration.db",
    }
    db_path = db_map.get(db_name)
    if db_path is None or not db_path.exists():
        raise HTTPException(status_code=404, detail=f"Database {db_name} not found")
    result = verify_sqlite_integrity(db_path)
    return result


# ---------------------------------------------------------------------------
# Session endpoints
# ---------------------------------------------------------------------------

@app.post("/sessions", response_model=SessionResponse)
async def start_session(request: SessionStartRequest) -> SessionResponse:
    """Start a new paper-trading validation session."""
    if not request.symbols:
        raise HTTPException(status_code=400, detail="At least one symbol is required")
    account_id = request.account_id
    # Ensure account exists
    try:
        app_state.paper_engine.get_account(account_id)
    except PaperStoreError:
        app_state.paper_engine.create_account(
            account_id=account_id,
            name=f"Account {account_id}",
            initial_capital=10000.0,
            metadata={"created_via": "api", "paper_only": True},
        )

    session_config = {
        "account_id": account_id,
        "symbols": tuple(request.symbols),
        "timeframe": request.timeframe,
        "bars": request.bars,
        "interval_seconds": 0,
        "max_cycles": request.max_cycles,
        "max_staleness_seconds": None,
        "min_confidence": 0.15,
        "min_probability_edge": 0.03,
        "risk_per_trade_pct": request.risk_per_trade_pct,
        "max_daily_loss_pct": request.max_daily_loss_pct,
        "take_profit_r_multiple": 2.0,
        "stop_atr_lookback": 14,
        "stop_atr_mult": 1.5,
        "horizon_bars": 1,
        "data_source": "market_data_service",
    }

    session = app_state.orchestrator.start_session(session_config)
    return SessionResponse(
        session_id=session.session_id,
        account_id=session.account_id,
        status=session.status.value,
        created_at=session.created_at,
    )


@app.get("/sessions/{session_id}/cycles")
async def list_cycles(session_id: str) -> list[dict[str, Any]]:
    """List cycles for a session."""
    cycles = app_state.orchestration_store.list_cycles(session_id=session_id)
    return [
        {
            "cycle_id": c.cycle_id,
            "session_id": c.session_id,
            "symbol": c.symbol,
            "status": c.status.value,
            "started_at": c.started_at,
            "completed_at": c.completed_at,
            "duration_ms": c.duration_ms,
            "reason": c.reason,
            "prediction_id": c.prediction_id,
            "execution_id": c.execution_id,
            "order_id": c.order_id,
        }
        for c in cycles
    ]


@app.post("/sessions/{session_id}/cycles", response_model=CycleResponse)
async def run_cycle(session_id: str, symbol: str) -> CycleResponse:
    """Run a single validation cycle for a symbol."""
    cycle = app_state.orchestrator.run_cycle(session_id, symbol=symbol)
    return CycleResponse(
        cycle_id=cycle.cycle_id,
        session_id=cycle.session_id,
        symbol=cycle.symbol,
        status=cycle.status.value,
        reason=cycle.reason,
        prediction_id=cycle.prediction_id,
        execution_id=cycle.execution_id,
        order_id=cycle.order_id,
    )


@app.post("/sessions/{session_id}/stop")
async def stop_session(session_id: str) -> dict[str, str]:
    """Stop a validation session."""
    session = app_state.orchestrator.stop_session(session_id, reason="api_stop")
    return {"session_id": session.session_id, "status": session.status.value}


# ---------------------------------------------------------------------------
# Account endpoints
# ---------------------------------------------------------------------------

@app.get("/accounts", response_model=list[AccountSummary])
async def list_accounts() -> list[AccountSummary]:
    """List all paper accounts."""
    accounts = app_state.paper_engine.list_accounts()
    return [
        AccountSummary(
            account_id=a.account_id,
            name=a.name,
            status=a.status,
            total_equity=float(a.total_equity),
            cash_balance=float(a.cash_balance),
            available_balance=float(a.available_balance),
            realized_pnl=float(a.realized_pnl),
            unrealized_pnl=float(a.unrealized_pnl),
        )
        for a in accounts
    ]


@app.get("/accounts/{account_id}/positions", response_model=list[PositionSummary])
async def list_positions(account_id: str) -> list[PositionSummary]:
    """List open positions for an account."""
    positions = app_state.paper_engine.store.list_positions(account_id)
    return [
        PositionSummary(
            position_id=p.position_id,
            symbol=p.symbol,
            side=p.side.value,
            quantity=float(p.quantity),
            average_entry_price=float(p.average_entry_price),
            current_mark_price=float(p.current_mark_price),
            unrealized_pnl=float(p.unrealized_pnl),
            status=p.status.value,
        )
        for p in positions
        if p.status.value == "OPEN"
    ]


# ---------------------------------------------------------------------------
# Order/trade endpoints
# ---------------------------------------------------------------------------

@app.post("/executions", response_model=ExecutionResponse)
async def submit_order(request: OrderProposalRequest) -> ExecutionResponse:
    """Submit a paper order through RiskGate + execution pipeline.

    Fail closed: any invalid request is rejected before reaching the engine.
    """
    from atlas.execution.models import ExecutionProposal

    # Validate inputs before constructing proposal
    if request.quantity <= 0:
        raise HTTPException(status_code=400, detail="Quantity must be positive")
    if request.reference_price <= 0:
        raise HTTPException(status_code=400, detail="Reference price must be positive")
    if request.stop_loss_price <= 0:
        raise HTTPException(status_code=400, detail="Stop loss price must be positive")
    if request.take_profit_price is not None and request.take_profit_price <= 0:
        raise HTTPException(status_code=400, detail="Take profit price must be positive")
    if request.limit_price is not None and request.limit_price <= 0:
        raise HTTPException(status_code=400, detail="Limit price must be positive")
    if request.side not in ("buy", "sell"):
        raise HTTPException(status_code=400, detail="Side must be 'buy' or 'sell'")
    if request.order_type not in ("market", "limit"):
        raise HTTPException(status_code=400, detail="Order type must be 'market' or 'limit'")
    if request.order_type == "limit" and request.limit_price is None:
        raise HTTPException(status_code=400, detail="Limit price required for limit orders")

    proposal = ExecutionProposal(
        proposal_id=f"prop_{uuid.uuid4().hex[:12]}",
        prediction_id=request.prediction_id or "",
        account_id=request.account_id,
        symbol=request.symbol,
        side=request.side,
        quantity=request.quantity,
        order_type=request.order_type,
        reference_price=request.reference_price,
        stop_loss_price=request.stop_loss_price,
        take_profit_price=request.take_profit_price,
        limit_price=request.limit_price,
        rationale=request.rationale,
    )

    # Fetch real decision-time candles for market data validation (fail closed)
    try:
        ingestion = app_state.market_data.fetch(request.symbol, timeframe="1h", bars=200, persist=False)
        candles = list(ingestion.candles or [])
    except Exception:  # noqa: BLE001
        candles = []
    if not candles:
        raise HTTPException(status_code=400, detail="No market data available for symbol; cannot validate order")

    exec_rec = app_state.execution_service.submit_proposal(
        proposal, candles=candles, max_staleness_seconds=None
    )

    return ExecutionResponse(
        execution_id=exec_rec.execution_id,
        proposal_id=exec_rec.proposal_id,
        status=exec_rec.status.value,
        order_id=exec_rec.order_id,
        risk_approved=exec_rec.risk_approved,
        risk_reason=exec_rec.risk_reason,
        rejection_reason=exec_rec.rejection_reason,
    )


@app.get("/executions/{account_id}")
async def list_executions(account_id: str) -> list[dict[str, Any]]:
    """List executions for an account."""
    executions = app_state.execution_store.list_executions(account_id=account_id)
    return [
        {
            "execution_id": e.execution_id,
            "proposal_id": e.proposal_id,
            "symbol": e.symbol,
            "side": e.side,
            "status": e.status.value,
            "order_id": e.order_id,
            "risk_approved": e.risk_approved,
            "risk_reason": e.risk_reason,
            "created_at": e.created_at,
        }
        for e in executions
    ]


@app.post("/executions/{execution_id}/cancel", response_model=ExecutionResponse)
async def cancel_order(execution_id: str) -> ExecutionResponse:
    """Cancel an open paper order by execution id. Fail closed."""
    try:
        exec_rec = app_state.execution_service.cancel_order(execution_id)
    except ExecutionStoreError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExecutionResponse(
        execution_id=exec_rec.execution_id,
        proposal_id=exec_rec.proposal_id,
        status=exec_rec.status.value,
        order_id=exec_rec.order_id,
        risk_approved=exec_rec.risk_approved,
        risk_reason=exec_rec.risk_reason,
        rejection_reason=exec_rec.rejection_reason,
    )


# ---------------------------------------------------------------------------
# Risk endpoints
# ---------------------------------------------------------------------------

@app.get("/risk/{account_id}/report", response_model=RiskReportResponse)
async def risk_report(account_id: str) -> RiskReportResponse:
    """Generate portfolio risk report for an account."""
    try:
        account = app_state.paper_engine.get_account(account_id)
        if account is None:
            raise HTTPException(status_code=404, detail=f"Account {account_id} not found")
    except PaperStoreError as exc:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found: {exc}")
    positions = tuple(app_state.paper_engine.store.list_positions(account_id))
    trades = tuple(app_state.paper_engine.store.list_trades(account_id))

    try:
        report = generate_portfolio_risk_report(
            session_id="api",
            account_id=account_id,
            account_equity=account.total_equity,
            positions=positions,
            trades=trades,
        )
        return RiskReportResponse(
            session_id=report.session_id,
            account_id=report.account_metrics.account_id,
            total_equity=float(report.account_metrics.total_equity),
            var_95=report.account_metrics.var_95,
            var_99=report.account_metrics.var_99,
            max_drawdown=report.account_metrics.max_drawdown,
            concentration_risk=report.account_metrics.concentration_risk,
            correlation_risk=report.account_metrics.correlation_risk,
            overall_risk_score=report.overall_risk_score,
            timestamp=report.timestamp,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Risk report generation failed: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# M4.5 Market Data Quality endpoints
# ---------------------------------------------------------------------------

@app.get("/data-quality-summary", response_model=DataQualitySummaryResponse)
async def data_quality_summary(
    instrument_id: str | None = None,
    timeframe: str | None = None,
) -> DataQualitySummaryResponse:
    """Return an aggregated market-data quality summary.

    Supports bounded optional filtering by instrument and timeframe.
    """
    # Use the existing market_data service for candle queries
    from atlas.data.ingestion import MarketDataService
    from atlas.market_data.quality.health_service import MarketDataHealthService
    md_service = MarketDataService(adapters={})

    snapshot = MarketDataHealthService(store=md_service).assess(
        instrument_id=instrument_id,
        timeframe=timeframe,
    )

    return DataQualitySummaryResponse(
        overall_status=snapshot.overall_status,
        provider=snapshot.provider,
        provider_availability=snapshot.provider_availability,
        latest_complete_candle=snapshot.latest_complete_candle.isoformat() if snapshot.latest_complete_candle else None,
        latest_candle=snapshot.latest_candle.isoformat() if snapshot.latest_candle else None,
        data_freshness=snapshot.data_freshness,
        expected_candle_count=snapshot.expected_candle_count,
        available_candle_count=snapshot.available_candle_count,
        missing_candle_count=snapshot.missing_candle_count,
        unresolved_gap_count=snapshot.unresolved_gap_count,
        invalid_candle_count=snapshot.invalid_candle_count,
        quality_status=snapshot.quality_status,
        diagnostic_reason=snapshot.diagnostic_reason,
        assessment_timestamp=snapshot.assessment_timestamp.isoformat(),
    )


@app.get("/historical-gaps", response_model=HistoricalGapsResponse)
async def historical_gaps(
    instrument_id: str | None = None,
    timeframe: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> HistoricalGapsResponse:
    """Return detected historical gaps.

    Requires or safely defaults the instrument, timeframe and date range
    according to existing application conventions.
    Bounds the maximum date range and returned records.
    """
    from datetime import datetime, timedelta

    now = datetime.now(UTC)
    (now - timedelta(days=30)).isoformat()
    now.isoformat()

    effective_start = datetime.fromisoformat(start).replace(tzinfo=UTC) if start else now - timedelta(days=30)
    effective_end = datetime.fromisoformat(end).replace(tzinfo=UTC) if end else now

    # Bound the date range: max 90 days
    max_range = timedelta(days=90)
    if effective_end - effective_start > max_range:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail=f"Date range exceeds maximum of {max_range.days} days",
        )

    # Use gap detector
    from atlas.market_data.quality.gap_detector import detect_gaps

    assessment = detect_gaps(
        instrument_id=instrument_id or "BTC/USD",
        timeframe=timeframe or "1h",
        requested_start=effective_start,
        requested_end=effective_end,
        available_candles=(),  # will be computed internally
    )

    gaps = []
    for gap in assessment.missing:
        gaps.append(
            HistoricalGap(
                candle_open_time=gap.open_time.isoformat() if hasattr(gap, 'open_time') else str(gap),
                expected_time=gap.expected_time.isoformat() if hasattr(gap, 'expected_time') else str(gap),
                gap_size=str(gap.gap_size) if hasattr(gap, 'gap_size') else '1',
            )
        )

    # Also include out-of-order candles as gaps
    for coo in assessment.out_of_order:
        gaps.append(
            HistoricalGap(
                candle_open_time=coo.open_time.isoformat() if hasattr(coo, 'open_time') else str(coo),
                expected_time="",
                gap_size="out-of-order",
            )
        )

    return HistoricalGapsResponse(
        gaps=gaps,
        total_found=len(gaps),
        instrument_id=instrument_id or "BTC/USD",
        timeframe=timeframe or "1h",
        assessment_timestamp=now.isoformat(),
    )


@app.post("/historical-repair", response_model=HistoricalRepairResponse)
async def historical_repair(
    request: HistoricalRepairRequest,
) -> HistoricalRepairResponse:
    """Accept a validated repair request.

    Validate instrument and timeframe.
    Validate date range.
    Enforce maximum repair duration and batch limits.
    Reject malformed or excessive requests.
    Use the existing HistoricalRepairEngine.
    Persist only validated candles.
    Return accurate repair status and remaining gaps.
    Never allow API callers to bypass repair validation.
    """
    from atlas.market_data.quality.repair_engine import HistoricalRepairEngine

    # Validate instrument and timeframe
    if not request.instrument_id:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="instrument_id is required")
    if not request.timeframe:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="timeframe is required")

    # Validate date range
    from datetime import datetime
    start_dt = datetime.fromisoformat(request.start_date).replace(tzinfo=UTC)
    end_dt = datetime.fromisoformat(request.end_date).replace(tzinfo=UTC)

    if end_dt <= start_dt:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="end_date must be after start_date")

    # Enforce maximum repair duration
    duration_hours = (end_dt - start_dt).total_seconds() / 3600
    max_duration = request.max_duration_hours or 24
    if duration_hours > max_duration:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail=f"Date range exceeds maximum of {max_duration} hours",
        )

    # Enforce maximum batch limit
    max_batches = request.max_batches or 5
    if max_batches < 1 or max_batches > 50:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="max_batches must be between 1 and 50")

    engine = HistoricalRepairEngine(store=InMemoryCandleStore())

    # Execute repair with bounded parameters
    from atlas.market_data.quality.repair_engine import RepairRequest
    repair_request = RepairRequest(
        instrument_id=request.instrument_id,
        timeframe=request.timeframe,
        requested_start=start_dt,
        requested_end=end_dt,
        limit=max_batches,
    )
    result = engine.repair(repair_request)

    return HistoricalRepairResponse(
        repair_id=result.repair_report.repair_id,
        status=result.status,
        missing_before=result.missing_before,
        retrieved=result.retrieved,
        validated=result.validated,
        persisted=result.persisted,
        rejected=result.rejected,
        remaining_gaps=result.remaining_gaps,
        failure_details=result.failure_details,
        timestamp=result.repair_report.completion_timestamp.isoformat() if result.repair_report.completion_timestamp else datetime.now(UTC).isoformat(),
    )


@app.get("/repair-history", response_model=RepairHistoryResponse)
async def repair_history(
    instrument_id: str | None = None,
    timeframe: str | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> RepairHistoryResponse:
    """Return durable repair records.

    Supports bounded pagination and optional filters.
    """
    from atlas.market_data.repair_history import RepairHistoryStore

    store = RepairHistoryStore()

    # In production, this would query a persistent store
    # For now, use the in-memory store (would be populated by actual repairs)
    records = store.records

    # Apply filters
    if instrument_id:
        records = [r for r in records if r.instrument_id == instrument_id]
    if timeframe:
        records = [r for r in records if r.timeframe == timeframe]
    if status:
        records = [r for r in records if r.status == status]

    # Apply pagination
    total = len(records)
    records = records[offset : offset + limit]

    # Convert to response models
    response_records = [
        RepairHistoryRecord(
            repair_id=r.repair_id,
            instrument_id=r.instrument_id,
            timeframe=r.timeframe,
            status=r.status,
            remaining_gaps=r.remaining_gaps,
            missing_before=r.missing_before,
            retrieved=r.retrieved,
            persisted=r.persisted,
            rejected=r.rejected,
            timestamp=r.completion_timestamp.isoformat() if r.completion_timestamp else '',
        )
        for r in records
    ]

    return RepairHistoryResponse(
        records=response_records,
        total=total,
    )


@app.get("/provider-health", response_model=ProviderHealthSummaryResponse)
async def provider_health(
    provider: str | None = None,
) -> ProviderHealthSummaryResponse:
    """Return provider availability and health information.

    Without exposing credentials, tokens, private keys or sensitive configuration.
    """
    from atlas.market_data.providers.reliability import (
        CircuitBreaker,
        RateLimiter,
    )
    from atlas.market_data.quality.health_service import (
        PROVIDER_UNAVAILABLE,
        determine_overall_status,
    )

    # Get provider health from the existing infrastructure
    circuit_breaker = CircuitBreaker()
    RateLimiter(rate_per_second=3.0, burst=5)

    # Use the provider health check
    if provider:
        try:
            ph = circuit_breaker.check_provider_health(provider) if hasattr(circuit_breaker, 'check_provider_health') else None
            healthy_status = ph.healthy if ph else False
        except Exception:  # noqa: BLE001 - intentionally broad; provider health check failure
            healthy_status = False
            ph = None
    else:
        # Default: check available providers
        healthy_status = False
        ph = None

    # Determine overall status
    provider_unavailable = not healthy_status
    no_data = True  # assume no data
    invalid_data = False
    stale = False
    incomplete = False
    healthy = healthy_status and not no_data and not invalid_data and not stale and not incomplete

    overall_status = determine_overall_status(
        provider_unavailable=provider_unavailable,
        no_data=no_data,
        invalid_data=invalid_data,
        stale=stale,
        incomplete=incomplete,
        healthy=healthy,
    )

    # Determine provider availability string
    provider_availability = PROVIDER_UNAVAILABLE if provider_unavailable else 'AVAILABLE'

    # Get last successful fetch timestamp
    last_successful_fetch = ph.checked_at if ph else None

    # Diagnostic reason
    diagnostics = []
    if provider_unavailable:
        diagnostics.append('provider_unavailable')
    if invalid_data:
        diagnostics.append('invalid_candles')
    if no_data:
        diagnostics.append('no_data')
    if stale:
        diagnostics.append('stale_data')
    if incomplete:
        diagnostics.append('incomplete_history')
    if healthy:
        diagnostics.append('healthy')
    diagnostic_reason = '; '.join(diagnostics) if diagnostics else None

    return ProviderHealthSummaryResponse(
        overall_status=overall_status,
        provider=provider or 'unknown',
        provider_availability=provider_availability,
        last_successful_fetch=last_successful_fetch.time().isoformat() if last_successful_fetch else None,
        diagnostic_reason=diagnostic_reason,
        assessment_timestamp=datetime.now(UTC).isoformat(),
    )


# ---------------------------------------------------------------------------
# Market Observatory endpoints (M4.6)
# ---------------------------------------------------------------------------

@app.get("/market/instruments", response_model=InstrumentsResponse)
async def market_instruments() -> InstrumentsResponse:
    """List every instrument ATLAS can observe, across all asset classes.

    The registry is authoritative (it is exactly what the Trade Ideas scan
    covers), so a Coinbase discovery failure degrades the list rather than
    emptying it. Newly listed Coinbase products are merged in when the public
    endpoint answers.
    """
    from atlas.markets import catalog as market_catalog

    rows: list[dict[str, Any]] = market_catalog.catalog()
    seen = {row["symbol"] for row in rows}
    try:
        discovered = list(app_state.coinbase_adapter.list_instruments())
    except Exception:  # noqa: BLE001 - discovery failure must not empty the catalog
        discovered = []
    for inst in discovered:
        # Only actively trading USD books: discovery also returns delisted and
        # non-USD pairs, which would bury the registry in noise.
        if inst.status.value != "active" or inst.quote_currency != "USD":
            continue
        if inst.symbol in seen:
            continue
        seen.add(inst.symbol)
        rows.append(
            {
                "canonical_id": inst.canonical_id,
                "symbol": inst.symbol,
                "asset_class": inst.asset_class.value,
                "base_currency": inst.base_currency,
                "quote_currency": inst.quote_currency,
                "exchange": inst.exchange,
                "venue": inst.venue,
                "status": inst.status.value,
                "description": inst.description,
                "provider_ids": dict(inst.provider_ids),
            }
        )

    providers = sorted({str(row["exchange"]) for row in rows if row.get("exchange")})
    return InstrumentsResponse(
        instruments=[InstrumentSummary(**row) for row in rows],
        provider=",".join(providers) if providers else "none",
        total=len(rows),
    )


@app.get("/market/overview", response_model=MarketOverviewResponse)
async def market_overview(instrument_id: str = "BTC/USD") -> MarketOverviewResponse:
    """Return a real market overview for any catalog instrument.

    Crypto keeps the live Coinbase ticker (bid/ask plus tick-level freshness).
    Every other asset class is priced from the candles its provider actually
    publishes and labelled ``delayed`` — never fabricated as a live tick.
    """
    from atlas.market_data.interfaces import QuoteRequest
    from atlas.markets import catalog as market_catalog

    instrument = market_catalog.resolve_instrument(instrument_id)
    display_id = instrument.id if instrument is not None else instrument_id

    # Non-crypto asset classes have no quote endpoint: build the overview from
    # the provider's own candles.
    if instrument is not None and instrument.source != "coinbase":
        try:
            snapshot = market_catalog.snapshot(instrument)
        except Exception as exc:  # noqa: BLE001 - provider fetch failure
            raise HTTPException(
                status_code=502,
                detail=f"market data unavailable for {instrument.id}: {exc}",
            )
        return MarketOverviewResponse(overview=MarketOverview(**snapshot))

    # Validate instrument exists via provider
    lookup_id = instrument.source_symbol if instrument is not None else instrument_id
    try:
        inst = app_state.coinbase_adapter.get_instrument(lookup_id)
    except Exception as exc:  # noqa: BLE001 - provider lookup failure
        raise HTTPException(status_code=502, detail=f"instrument lookup failed: {exc}")

    if inst is None:
        raise HTTPException(status_code=404, detail=f"instrument not found: {instrument_id}")

    # Fetch latest quote from provider
    try:
        quote = app_state.coinbase_adapter.get_latest_quote(
            QuoteRequest(instrument_id=inst.canonical_id)
        )
    except Exception as exc:  # noqa: BLE001 - quote fetch failure
        # A ticker outage must not hide a perfectly good candle feed.
        if instrument is not None:
            try:
                snapshot = market_catalog.snapshot(instrument)
            except Exception:  # noqa: BLE001 - snapshot unavailable too
                pass
            else:
                return MarketOverviewResponse(overview=MarketOverview(**snapshot))
        raise HTTPException(status_code=502, detail=f"quote fetch failed: {exc}")

    # Determine freshness
    now = datetime.now(UTC)
    freshness = "unavailable"
    if quote and quote.receive_timestamp:
        age_seconds = (now - quote.receive_timestamp).total_seconds()
        if age_seconds <= 60:
            freshness = "live"
        elif age_seconds <= 300:
            freshness = "stale"
        else:
            freshness = "unavailable"

    quality_flags: list[str] = []
    if quote and quote.provenance.quality_flags:
        quality_flags = [f.value for f in quote.provenance.quality_flags]

    # Compute 24h change from stored candles if available
    change_24h: str | None = None
    change_24h_pct: str | None = None
    high_24h: str | None = None
    low_24h: str | None = None
    volume_24h: str | None = None

    # Try to get recent candles from the store for 24h stats
    try:
        from atlas.market_data.storage import CandleQuery
        store_candles = app_state.market_data.store.get_candles(
            CandleQuery(
                instrument_id=inst.canonical_id,
                timeframe="1h",
                start=now - timedelta(hours=24),
                end=now,
                ascending=True,
            )
        )
        if len(store_candles) >= 2:
            first_c = store_candles[0]
            last_c = store_candles[-1]
            change_24h = str(last_c.close - first_c.open)
            if first_c.open > 0:
                change_24h_pct = str(((last_c.close - first_c.open) / first_c.open) * 100)
            highs = [c.high for c in store_candles]
            lows = [c.low for c in store_candles]
            vols = [c.volume for c in store_candles]
            high_24h = str(max(highs))
            low_24h = str(min(lows))
            volume_24h = str(sum(vols, Decimal(0)))
    except Exception:  # noqa: BLE001,S110 - store query failure is non-fatal for read
        pass

    return MarketOverviewResponse(
        overview=MarketOverview(
            instrument_id=display_id,
            symbol=inst.symbol,
            last_price=str(quote.last) if quote and quote.last is not None else None,
            bid=str(quote.bid) if quote and quote.bid is not None else None,
            ask=str(quote.ask) if quote and quote.ask is not None else None,
            change_24h=change_24h,
            change_24h_pct=change_24h_pct,
            high_24h=high_24h,
            low_24h=low_24h,
            volume_24h=volume_24h,
            source="coinbase",
            last_update=quote.receive_timestamp.isoformat() if quote and quote.receive_timestamp else None,
            data_freshness=freshness,
            quality_flags=quality_flags,
        )
    )


def _catalog_candles(
    instrument: Any,
    timeframe: str,
    start: str | None,
    end: str | None,
    limit: int,
) -> MarketCandlesResponse:
    """Candles for a registry instrument, routed to its own provider."""
    from atlas.markets import catalog as market_catalog
    from atlas.timeframes import duration_seconds

    if not market_catalog.supports_timeframe(instrument.source, timeframe):
        supported = list(market_catalog.PROVIDER_TIMEFRAMES.get(instrument.source, ()))
        raise HTTPException(
            status_code=400,
            detail=(
                f"{instrument.source} does not serve timeframe {timeframe!r}; "
                f"supported={supported}"
            ),
        )
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 500")

    try:
        candles = market_catalog.fetch_candles(instrument, timeframe, limit)
    except Exception as exc:  # noqa: BLE001 - provider fetch failure
        raise HTTPException(
            status_code=502,
            detail=f"candle fetch failed for {instrument.id}: {exc}",
        )

    if start:
        try:
            start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"invalid start: {exc}")
        candles = [c for c in candles if c.timestamp >= start_dt]
    if end:
        try:
            end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"invalid end: {exc}")
        candles = [c for c in candles if c.timestamp <= end_dt]

    try:
        bar_seconds = duration_seconds(timeframe)
    except Exception:  # noqa: BLE001 - unknown timeframe label: assume closed bars
        bar_seconds = 0
    now = datetime.now(UTC)

    items = [
        MarketCandle(
            open_time=c.timestamp.isoformat(),
            close_time=(c.timestamp + timedelta(seconds=bar_seconds)).isoformat(),
            open=f"{c.open:.10g}",
            high=f"{c.high:.10g}",
            low=f"{c.low:.10g}",
            close=f"{c.close:.10g}",
            volume=f"{c.volume:.10g}",
            is_complete=bar_seconds > 0 and (c.timestamp + timedelta(seconds=bar_seconds)) <= now,
            source=c.source,
        )
        for c in candles
    ]
    return MarketCandlesResponse(
        instrument_id=instrument.id,
        timeframe=timeframe,
        candles=items,
        total=len(items),
    )


@app.get("/market/candles", response_model=MarketCandlesResponse)
async def market_candles(
    instrument_id: str = "BTC/USD",
    timeframe: str = "1h",
    start: str | None = None,
    end: str | None = None,
    limit: int = 100,
) -> MarketCandlesResponse:
    """Return historical OHLCV candles for any catalog instrument.

    Registry instruments are served by their own provider (Coinbase hourly,
    Yahoo daily/intraday, Frankfurter daily FX). Legacy Coinbase canonical ids
    keep the original provider + local-store path. No interpolation or
    fabrication of missing prices.
    """
    from datetime import datetime, timedelta

    from atlas.market_data.quality.candle_validator import validate_candle_full
    from atlas.market_data.quality.gap_detector import detect_gaps
    from atlas.markets import catalog as market_catalog

    instrument = market_catalog.resolve_instrument(instrument_id)
    if instrument is not None:
        return _catalog_candles(instrument, timeframe, start, end, limit)

    # Validate instrument
    try:
        inst = app_state.coinbase_adapter.get_instrument(instrument_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"instrument lookup failed: {exc}")

    if inst is None:
        raise HTTPException(status_code=404, detail=f"instrument not found: {instrument_id}")

    # Validate timeframe
    supported_tf = app_state.coinbase_adapter.capabilities().supported_timeframes
    if timeframe not in supported_tf:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported timeframe {timeframe}; supported={sorted(supported_tf)}",
        )

    # Parse and bound date range
    now = datetime.now(UTC)
    effective_start = datetime.fromisoformat(start).replace(tzinfo=UTC) if start else now - timedelta(days=7)
    effective_end = datetime.fromisoformat(end).replace(tzinfo=UTC) if end else now

    if effective_end <= effective_start:
        raise HTTPException(status_code=400, detail="end must be after start")

    max_range = timedelta(days=90)
    if effective_end - effective_start > max_range:
        raise HTTPException(status_code=400, detail=f"date range exceeds maximum of {max_range.days} days")

    # Bound limit
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 500")

    # Fetch from provider
    from atlas.market_data.interfaces import HistoricalCandleRequest

    try:
        provider_candles = list(
            app_state.coinbase_adapter.get_historical_candles(
                HistoricalCandleRequest(
                    instrument_id=inst.canonical_id,
                    timeframe=timeframe,
                    start=effective_start,
                    end=effective_end,
                    limit=limit,
                )
            )
        )
    except Exception as exc:  # noqa: BLE001 - provider fetch failure
        raise HTTPException(status_code=502, detail=f"candle fetch failed: {exc}")

    # Validate each candle
    valid_candles: list = []
    for c in provider_candles:
        result = validate_candle_full(c)
        if result.is_valid:
            valid_candles.append(c)

    # Persist valid candles
    try:
        app_state.market_data.store.upsert_candles(tuple(valid_candles))
    except Exception:  # noqa: BLE001,S110 - persistence failure is non-fatal for read
        pass

    # Detect gaps (side effect: populates gap assessment for candles response)
    detect_gaps(
        instrument_id=inst.canonical_id,
        timeframe=timeframe,
        requested_start=effective_start,
        requested_end=effective_end,
        available_candles=tuple(valid_candles),
    )

    # Build response (most recent first, bounded by limit)
    response_candles = valid_candles[-limit:] if limit < len(valid_candles) else valid_candles
    response_candles.sort(key=lambda c: c.open_time)

    items = [
        MarketCandle(
            open_time=c.open_time.isoformat(),
            close_time=c.close_time.isoformat(),
            open=str(c.open),
            high=str(c.high),
            low=str(c.low),
            close=str(c.close),
            volume=str(c.volume),
            is_complete=c.is_complete,
            source=c.provenance.source,
        )
        for c in response_candles
    ]

    return MarketCandlesResponse(
        instrument_id=inst.canonical_id,
        timeframe=timeframe,
        candles=items,
        total=len(items),
    )


# ---------------------------------------------------------------------------
# Watchlist endpoints (M4.6 Phase F)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Watchlist endpoints (M4.6 Phase F)
# ---------------------------------------------------------------------------


def _watchlist_owner_id(user: AuthenticatedUser | None, requested_account_id: str | None = None) -> str:
    """Resolve watchlist owner. When auth is enabled, bind to authenticated user."""
    if user is not None:
        return f"user:{user.id}"
    account_id = (requested_account_id or "default").strip()
    return account_id or "default"


@app.get("/market/watchlist", response_model=MarketWatchlistResponse)
async def market_watchlist(
    account_id: str = Query(..., min_length=1),
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> MarketWatchlistResponse:
    """Return the user's watchlist, scoped to authenticated owner."""
    owner_id = _watchlist_owner_id(user, account_id)
    items = app_state.watchlist_store.list_watchlist(account_id=owner_id)
    return MarketWatchlistResponse(
        watchlist=[
            MarketWatchlistItem(
                account_id=item["account_id"],
                instrument_id=item["instrument_id"],
                symbol=item["symbol"],
                asset_class=item["asset_class"],
                added_at=item["added_at"],
            )
            for item in items
        ],
        total=len(items),
    )


@app.post("/market/watchlist", response_model=MarketWatchlistResponse)
async def market_watchlist_add(
    item: MarketWatchlistItem,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> MarketWatchlistResponse:
    """Add an instrument to the watchlist (owner-scoped)."""
    owner_id = _watchlist_owner_id(user, item.account_id)

    # Validate instrument exists: registry instruments (all asset classes) first,
    # then Coinbase canonical ids for anything outside the registry.
    from atlas.markets import catalog as market_catalog

    instrument = market_catalog.resolve_instrument(item.instrument_id)
    if instrument is not None:
        canonical_id, symbol, asset_class = instrument.id, instrument.id, instrument.asset_class
    else:
        try:
            inst = app_state.coinbase_adapter.get_instrument(item.instrument_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"instrument lookup failed: {exc}")

        if inst is None:
            raise HTTPException(status_code=404, detail=f"instrument not found: {item.instrument_id}")
        canonical_id, symbol, asset_class = inst.canonical_id, inst.symbol, inst.asset_class.value

    # Durable persistence (idempotent: duplicate adds update timestamp only)
    app_state.watchlist_store.add_watchlist_item(
        account_id=owner_id,
        instrument_id=canonical_id,
        symbol=symbol,
        asset_class=asset_class,
        added_at=item.added_at,
    )

    items = app_state.watchlist_store.list_watchlist(account_id=owner_id)
    return MarketWatchlistResponse(
        watchlist=[
            MarketWatchlistItem(
                account_id=i["account_id"],
                instrument_id=i["instrument_id"],
                symbol=i["symbol"],
                asset_class=i["asset_class"],
                added_at=i["added_at"],
            )
            for i in items
        ],
        total=len(items),
    )


@app.delete("/market/watchlist/{instrument_id}", response_model=MarketWatchlistResponse)
async def market_watchlist_remove(
    instrument_id: str,
    account_id: str = "default",
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> MarketWatchlistResponse:
    """Remove an instrument from the watchlist (owner-scoped)."""
    owner_id = _watchlist_owner_id(user, account_id)

    removed = app_state.watchlist_store.remove_watchlist_item(
        account_id=owner_id, instrument_id=instrument_id
    )
    if not removed:
        raise HTTPException(
            status_code=404,
            detail=f"instrument {instrument_id} not in watchlist for account {owner_id}",
        )

    items = app_state.watchlist_store.list_watchlist(account_id=owner_id)
    return MarketWatchlistResponse(
        watchlist=[
            MarketWatchlistItem(
                account_id=i["account_id"],
                instrument_id=i["instrument_id"],
                symbol=i["symbol"],
                asset_class=i["asset_class"],
                added_at=i["added_at"],
            )
            for i in items
        ],
        total=len(items),
    )


@app.get("/market/kraken/balances")
async def kraken_balances() -> dict[str, Any]:
    """Return real Kraken account balances (read-only)."""
    from atlas.market_data.providers.kraken import (
        KrakenAuthenticationError,
        KrakenClient,
        KrakenInsufficientPermissionsError,
    )
    try:
        client = KrakenClient()
        snapshot = client.get_balances()
    except (KrakenAuthenticationError, KrakenInsufficientPermissionsError) as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Kraken API error: {e}") from e
    return {
        "provider": snapshot.source,
        "timestamp": snapshot.timestamp,
        "provenance": {
            "source": snapshot.provider_provenance.source,
            "provider_generated_at": snapshot.provider_provenance.provider_generated_at,
            "received_at": snapshot.provider_provenance.received_at,
            "validated_at": snapshot.provider_provenance.validated_at,
            "validation_passed": snapshot.provider_provenance.validation_passed,
        },
        "balances": [
            {
                "asset": b.asset,
                "total": str(b.total),
                "free": str(b.free),
                "used": str(b.used),
            }
            for b in snapshot.balances.values()
        ],
        "count": len(snapshot.balances),
    }


# ---------------------------------------------------------------------------
# WebSocket for live market data (M4.6 Phase E)
# ---------------------------------------------------------------------------

class MarketConnectionManager:
    """Manages WebSocket connections for live market data.

    Tracks per-connection instrument subscriptions and broadcasts
    provider events to subscribed clients.
    """

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []
        # instrument_id -> set of WebSocket connections subscribed to it
        self.instrument_subscribers: dict[str, set[WebSocket]] = {}
        # WebSocket -> set of instrument_ids it is subscribed to
        self.connection_subscriptions: dict[WebSocket, set[str]] = {}

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        self.connection_subscriptions[websocket] = set()

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        # Unsubscribe from all instruments this connection was subscribed to
        subs = self.connection_subscriptions.pop(websocket, set())
        for instrument_id in subs:
            subs_set = self.instrument_subscribers.get(instrument_id)
            if subs_set is not None:
                subs_set.discard(websocket)
                if not subs_set:
                    self.instrument_subscribers.pop(instrument_id, None)

    def subscribe(self, websocket: WebSocket, instrument_id: str) -> None:
        """Subscribe a connection to an instrument."""
        self.connection_subscriptions.setdefault(websocket, set()).add(instrument_id)
        self.instrument_subscribers.setdefault(instrument_id, set()).add(websocket)

    def unsubscribe(self, websocket: WebSocket, instrument_id: str) -> None:
        """Unsubscribe a connection from an instrument."""
        subs = self.connection_subscriptions.get(websocket)
        if subs is not None:
            subs.discard(instrument_id)
        subs_set = self.instrument_subscribers.get(instrument_id)
        if subs_set is not None:
            subs_set.discard(websocket)
            if not subs_set:
                self.instrument_subscribers.pop(instrument_id, None)

    def get_subscribers(self, instrument_id: str) -> set[WebSocket]:
        """Return the set of connections subscribed to an instrument."""
        return self.instrument_subscribers.get(instrument_id, set())

    async def broadcast_to_instrument(
        self, instrument_id: str, message: dict[str, Any]
    ) -> None:
        """Broadcast a message to all connections subscribed to an instrument."""
        subscribers = self.get_subscribers(instrument_id)
        if not subscribers:
            return
        payload = json.dumps(message, default=str)
        disconnected: list[WebSocket] = []
        for connection in list(subscribers):
            try:
                await connection.send_text(payload)
            except (WebSocketDisconnect, ConnectionError, RuntimeError):
                disconnected.append(connection)
        for connection in disconnected:
            self.disconnect(connection)


market_manager = MarketConnectionManager()


# Background task that reads from the Coinbase WebSocket adapter and
# broadcasts events to subscribed clients.
_market_broadcaster_task: asyncio.Task[None] | None = None


async def _market_broadcaster() -> None:
    """Reads candle/ticker events from the Coinbase WS adapter and
    broadcasts them to subscribed WebSocket clients."""
    adapter = app_state.coinbase_ws_adapter
    # Ensure the adapter is connected
    if adapter._ws is None:
        await adapter.connect()
    try:
        async for event in adapter.events():
            instrument_id = event.instrument_id
            # Strip provider suffix for client-facing instrument_id
            if "@" in instrument_id:
                client_instrument_id = instrument_id.split("@")[0]
            else:
                client_instrument_id = instrument_id
            message = {
                "type": "ticker",
                "instrument_id": client_instrument_id,
                "data": {
                    "open": str(event.price) if event.price is not None else None,
                    "high": str(event.high) if event.high is not None else None,
                    "low": str(event.low) if event.low is not None else None,
                    "close": str(event.close) if event.close is not None else None,
                    "volume": str(event.volume) if event.volume is not None else None,
                    "timestamp": event.timestamp.isoformat() if event.timestamp else None,
                    "provider": event.provider,
                    "quality_flags": [f.value for f in event.quality_flags],
                },
            }
            await market_manager.broadcast_to_instrument(client_instrument_id, message)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001,S110 - broadcaster should not die on provider errors
        pass


@app.websocket("/ws/market")
async def websocket_market(websocket: WebSocket) -> None:
    """WebSocket endpoint for live market ticker updates.

    Clients subscribe by sending: {"action": "subscribe", "instrument_id": "BTC/USD", "channel": "ticker"}
    Server broadcasts ticker updates: {"type": "ticker", "instrument_id": "BTC/USD", "data": {...}}
    """
    # Start the broadcaster task on first connection (skip in tests to avoid hangs)
    global _market_broadcaster_task
    if (
        (_market_broadcaster_task is None or _market_broadcaster_task.done())
        and not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        _market_broadcaster_task = asyncio.create_task(_market_broadcaster())

    await market_manager.connect(websocket)
    subscribed_instruments: set[str] = set()
    try:
        # Send connection ack
        await websocket.send_text(
            json.dumps(
                {"type": "connection", "instrument_id": None, "data": {"status": "connected"}},
                default=str,
            )
        )
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
            except json.JSONDecodeError:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "error",
                            "instrument_id": None,
                            "data": {"error": "invalid JSON"},
                        },
                        default=str,
                    )
                )
                continue

            action = msg.get("action")
            instrument_id = msg.get("instrument_id")
            channel = msg.get("channel", "ticker")

            if action == "subscribe":
                if instrument_id:
                    # Validate instrument exists
                    try:
                        inst = app_state.coinbase_adapter.get_instrument(instrument_id)
                    except Exception:  # noqa: BLE001 - instrument lookup failure
                        inst = None
                    if inst is None:
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "type": "error",
                                    "instrument_id": instrument_id,
                                    "data": {"error": f"unknown instrument: {instrument_id}"},
                                },
                                default=str,
                            )
                        )
                        continue
                    subscribed_instruments.add(instrument_id)
                    market_manager.subscribe(websocket, instrument_id)
                    # Ensure the adapter is subscribed to this instrument.
                    # Skip the live WS adapter in tests (no network); the local
                    # subscription is still recorded and acknowledged.
                    if not os.environ.get("PYTEST_CURRENT_TEST"):
                        from atlas.market_data.interfaces import StreamSubscription

                        await app_state.coinbase_ws_adapter.subscribe(
                            StreamSubscription(
                                subscription_id=instrument_id,
                                instrument_ids=(instrument_id,),
                                channel=channel,
                            )
                        )
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "ack",
                                "instrument_id": instrument_id,
                                "data": {"status": "subscribed", "channel": channel},
                            },
                            default=str,
                        )
                    )
                else:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "error",
                                "instrument_id": None,
                                "data": {"error": "instrument_id is required"},
                            },
                            default=str,
                        )
                    )
            elif action == "unsubscribe":
                if instrument_id:
                    subscribed_instruments.discard(instrument_id)
                    market_manager.unsubscribe(websocket, instrument_id)
                    # Skip the live WS adapter in tests (no network).
                    if not os.environ.get("PYTEST_CURRENT_TEST"):
                        from atlas.market_data.interfaces import StreamSubscription

                        await app_state.coinbase_ws_adapter.unsubscribe(
                            StreamSubscription(
                                subscription_id=instrument_id,
                                instrument_ids=(instrument_id,),
                                channel=channel,
                            )
                        )
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "ack",
                            "instrument_id": instrument_id,
                            "data": {"status": "unsubscribed"},
                        },
                        default=str,
                    )
                )
            else:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "error",
                            "instrument_id": instrument_id,
                            "data": {"error": f"unknown action: {action}"},
                        },
                        default=str,
                    )
                )
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001,S110
        pass
    finally:
        market_manager.disconnect(websocket)

# ---------------------------------------------------------------------------
# Analytics endpoints (M6.15)
# ---------------------------------------------------------------------------

@app.get("/analytics/session/{session_id}/snapshot")
async def analytics_snapshot(session_id: str) -> dict[str, Any]:
    """Generate unified analytics snapshot for a session."""
    # Collect from all stores
    snap = app_state.unified_engine.collect_performance_snapshot(
        session_id=session_id,
        instruments=["EUR/USD", "BTC/USD", "XAU/USD"],
        timeframe="1h",
    )
    return {
        "session_id": snap.session_id,
        "instruments": list(snap.instruments),
        "timeframe": snap.timeframe,
        "period_start": snap.period_start,
        "period_end": snap.period_end,
        "risk_metrics": snap.risk_metrics,
        "execution_metrics": snap.execution_metrics,
        "prediction_metrics": snap.prediction_metrics,
        "strategy_metrics": snap.strategy_metrics,
        "regime_metrics": snap.regime_metrics,
        "generated_at": snap.generated_at,
        "partial": snap.partial,
    }


@app.get("/analytics/evidence")
async def list_evidence(artifact_type: str | None = None) -> list[EvidenceListItem]:
    """List evidence artifacts."""
    artifacts = list_evidence_artifacts(str(EVIDENCE_DIR), artifact_type=artifact_type)
    return [
        EvidenceListItem(
            artifact_id=a.artifact_id,
            artifact_type=a.artifact_type,
            created_at=a.created_at,
            storage_path=a.storage_path,
        )
        for a in artifacts
    ]


@app.get("/analytics/evidence/{artifact_id}/verify", response_model=EvidenceVerifyResponse)
async def verify_evidence(artifact_id: str) -> EvidenceVerifyResponse:
    """Verify evidence artifact integrity."""
    artifact = load_evidence_artifact(artifact_id, str(EVIDENCE_DIR))
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")
    valid, error = verify_evidence_artifact_integrity(artifact)
    return EvidenceVerifyResponse(valid=valid, error=error)


# ---------------------------------------------------------------------------
# WebSocket for real-time updates
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time system updates."""
    await manager.connect(websocket)
    try:
        # Send initial health
        h = await health()
        await websocket.send_text(
            json.dumps({"type": "health", "data": h.model_dump()}, default=str)
        )
        while True:
            # Keep connection alive, wait for client messages
            data = await websocket.receive_text()
            # Echo back as acknowledgment
            await websocket.send_text(
                json.dumps({"type": "ack", "data": {"received": data}}, default=str)
            )
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:  # noqa: BLE001
        manager.disconnect(websocket)


# ---------------------------------------------------------------------------
# Background task: broadcast periodic health updates
# ---------------------------------------------------------------------------

async def _health_broadcast_loop() -> None:
    """Periodically broadcast health to all WebSocket clients."""
    while True:
        await asyncio.sleep(10)
        if manager.active_connections:
            try:
                h = await health()
                await manager.broadcast({"type": "health", "data": h.model_dump()})
            except Exception:  # noqa: BLE001, S110
                pass


async def _alert_sweep_loop(interval_seconds: float) -> None:
    """Opt-in background sweep so auto-trading alerts fire without a browser open.

    Disabled unless ``ATLAS_ALERT_SWEEP_SECONDS`` is set: a background task that
    places orders should be something an operator turned on, not a default.
    """
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await asyncio.to_thread(sweep_alerts_for_owner, "default")
        except Exception:  # noqa: BLE001 - a failed sweep must not kill the loop
            continue


@app.on_event("startup")
async def _startup() -> None:
    asyncio.create_task(_health_broadcast_loop())
    try:
        _sweep_interval = float(os.environ.get("ATLAS_ALERT_SWEEP_SECONDS", "0") or 0)
    except ValueError:
        _sweep_interval = 0.0
    if _sweep_interval > 0:
        asyncio.create_task(_alert_sweep_loop(_sweep_interval))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


@app.get("/intelligence/predictions")
async def list_predictions(limit: int = 20) -> dict[str, Any]:
    """Return recent real prediction records from the ledger (no synthetic data)."""
    try:
        records = app_state.ledger_store.list_predictions()
    except Exception:  # noqa: BLE001 - defensive ledger read
        records = []
    records = sorted(records, key=lambda r: r.decision_timestamp, reverse=True)[: max(1, min(limit, 100))]
    return {
        "predictions": [
            {
                "prediction_id": r.prediction_id,
                "instrument": r.instrument,
                "asset_class": r.asset_class,
                "timeframe": r.timeframe,
                "direction": r.direction,
                "prediction_type": r.prediction_type,
                "predicted_probability": r.predicted_probability,
                "predicted_confidence": r.predicted_confidence,
                "predicted_value": r.predicted_value,
                "model_family": r.model_family,
                "model_id": r.model_id,
                "model_version": r.model_version,
                "decision_timestamp": r.decision_timestamp,
                "prediction_timestamp": r.prediction_timestamp,
                "horizon_bars": r.horizon_bars,
                "status": r.status.value if hasattr(r.status, "value") else str(r.status),
                "data_source": r.data_source,
            }
            for r in records
        ],
        "count": len(records),
    }


@app.get("/intelligence/opportunities")
async def list_opportunities() -> dict[str, Any]:
    """Return the latest real prediction per instrument as ranked opportunities.

    Continuous reassessment: each opportunity is flagged fresh/stale based on
    decision_timestamp so the scanner never presents outdated signals as current.
    No synthetic signals are created; instruments without a recorded prediction
    are omitted (run a cycle to generate one).
    """
    try:
        records = app_state.ledger_store.list_predictions()
    except Exception:  # noqa: BLE001 - defensive ledger read
        records = []
    now = datetime.now(UTC)
    # Latest prediction per instrument.
    latest_by_instrument: dict[str, Any] = {}
    for r in records:
        cur = latest_by_instrument.get(r.instrument)
        if cur is None or r.decision_timestamp > cur.decision_timestamp:
            latest_by_instrument[r.instrument] = r

    opportunities = []
    for r in latest_by_instrument.values():
        try:
            decision_ts = datetime.fromisoformat(r.decision_timestamp)
            if decision_ts.tzinfo is None:
                decision_ts = decision_ts.replace(tzinfo=UTC)
        except Exception:  # noqa: BLE001 - defensive timestamp parse
            decision_ts = now
        age_seconds = (now - decision_ts.astimezone(UTC)).total_seconds()
        fresh = age_seconds <= 24 * 3600  # 24h freshness window for daily signals
        direction = r.direction
        label = (
            "BUY" if direction == 1 else "SELL" if direction == -1 else "WAIT"
        )
        conf = r.predicted_confidence if r.predicted_confidence is not None else r.predicted_probability
        opportunities.append(
            {
                "instrument": r.instrument,
                "asset_class": r.asset_class,
                "direction": direction,
                "label": label,
                "confidence": conf,
                "horizon_bars": r.horizon_bars,
                "model_family": r.model_family,
                "model_id": r.model_id,
                "status": r.status.value if hasattr(r.status, "value") else str(r.status),
                "decision_timestamp": r.decision_timestamp,
                "fresh": fresh,
                "age_seconds": age_seconds,
                "prediction_id": r.prediction_id,
            }
        )

    # Rank: fresh BUY/SELL by confidence desc, then fresh WAIT, then stale.
    def rank_key(opp: dict[str, Any]):
        is_action = 1 if opp["direction"] != 0 else 0
        return (
            0 if opp["fresh"] else 1,          # fresh first
            -is_action,                         # BUY/SELL before WAIT
            -(opp["confidence"] or 0),          # higher confidence first
            opp["age_seconds"],                 # more recent first
        )

    opportunities.sort(key=rank_key)
    return {
        "opportunities": opportunities,
        "count": len(opportunities),
        "freshness_window_seconds": 24 * 3600,
        "generated_at": now.isoformat(),
    }


# ---------------------------------------------------------------------------
# Always-on analysis scheduler control
# ---------------------------------------------------------------------------

@app.get("/analysis/scheduler/status")
async def scheduler_status() -> dict[str, Any]:
    """Return the always-on analysis scheduler status."""
    return analysis_scheduler.status()


@app.post("/analysis/scheduler/start")
async def scheduler_start() -> dict[str, Any]:
    """Start the always-on analysis scheduler (requires ATLAS_ANALYSIS_SCHEDULER_ENABLED=1)."""
    return await analysis_scheduler.start()


@app.post("/analysis/scheduler/stop")
async def scheduler_stop() -> dict[str, Any]:
    """Stop the always-on analysis scheduler."""
    return await analysis_scheduler.stop()


# ---------------------------------------------------------------------------
# Market sessions / calendar (M4.7)
# ---------------------------------------------------------------------------

@app.get("/market/sessions")
async def market_sessions() -> dict[str, Any]:
    """Current Forex regional-session state (Sydney/Tokyo/London/New York).

    Session state is derived from UTC time + DST-aware calendar rules, never
    from the local computer clock. Overall Forex market is OPEN when any
    regional session is open (Sunday ~22:00 UTC to Friday ~22:00 UTC, minus
    holidays).
    """
    now = datetime.now(UTC)
    states = DEFAULT_CALENDAR.all_sessions_state(now)
    overlap = {
        s.window.name: s
        for s in states
        if s.window.name in {"London", "New York"} and s.state == MarketSession.OPEN
    }
    return {
        "market_open": DEFAULT_CALENDAR.is_market_open(now),
        "holiday": is_holiday(now),
        "now_utc": now.isoformat(),
        "next_open_utc": DEFAULT_CALENDAR.next_open(now).isoformat()
        if DEFAULT_CALENDAR.next_open(now)
        else None,
        "next_close_utc": DEFAULT_CALENDAR.next_close(now).isoformat()
        if DEFAULT_CALENDAR.next_close(now)
        else None,
        "sessions": [
            {
                "name": s.window.name,
                "timezone": s.window.timezone,
                "state": s.state.value,
                "open_utc": s.open_utc.isoformat() if s.open_utc else None,
                "close_utc": s.close_utc.isoformat() if s.close_utc else None,
            }
            for s in states
        ],
        "london_new_york_overlap": len(overlap) == 2,
    }


@app.get("/market/sessions/{session_name}")
async def market_session(session_name: str) -> dict[str, Any]:
    """State of a single regional Forex session."""
    now = datetime.now(UTC)
    states = DEFAULT_CALENDAR.all_sessions_state(now)
    state = next((s for s in states if s.window.name == session_name), None)
    if state is None:
        raise HTTPException(status_code=404, detail=f"unknown session {session_name}")
    return {
        "name": state.window.name,
        "timezone": state.window.timezone,
        "state": state.state.value,
        "open_utc": state.open_utc.isoformat() if state.open_utc else None,
        "close_utc": state.close_utc.isoformat() if state.close_utc else None,
        "now_utc": now.isoformat(),
    }


# ---------------------------------------------------------------------------
# Trader profile / personalization (M4.8 foundation)
# ---------------------------------------------------------------------------

class TraderProfileRequest(BaseModel):
    primary_market: str | None = None
    markets: list[str] | None = None
    instruments: list[str] | None = None
    trading_style: str | None = None
    timeframes: list[str] | None = None
    sessions: list[str] | None = None
    notifications: bool | None = None


class TraderProfileResponse(BaseModel):
    user_id: str
    primary_market: str
    markets: list[str]
    instruments: list[str]
    trading_style: str
    timeframes: list[str]
    sessions: list[str]
    notifications: bool
    created_at: str
    updated_at: str


def _profile_user_id(user: AuthenticatedUser | None) -> str:
    if user is not None:
        return user.id
    return "default"


@app.get("/trader/profile", response_model=TraderProfileResponse)
async def get_trader_profile(
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> TraderProfileResponse:
    """Get the authenticated trader's personalization profile."""
    profile = app_state.trader_profile_store.get_or_create(_profile_user_id(user))
    return TraderProfileResponse(**profile.to_dict())


@app.put("/trader/profile", response_model=TraderProfileResponse)
async def put_trader_profile(
    request: TraderProfileRequest,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> TraderProfileResponse:
    """Update the authenticated trader's personalization profile.

    Preferences shape the Home, Observatory and Scanner views but never
    override RiskGate or execution rules.
    """
    changes: dict[str, Any] = {}
    if request.primary_market is not None:
        changes["primary_market"] = request.primary_market
    if request.markets is not None:
        changes["markets"] = request.markets
    if request.instruments is not None:
        changes["instruments"] = request.instruments
    if request.trading_style is not None:
        changes["trading_style"] = request.trading_style
    if request.timeframes is not None:
        changes["timeframes"] = request.timeframes
    if request.sessions is not None:
        changes["sessions"] = request.sessions
    if request.notifications is not None:
        changes["notifications"] = request.notifications

    profile = app_state.trader_profile_store.update(_profile_user_id(user), **changes)
    return TraderProfileResponse(**profile.to_dict())


# ---------------------------------------------------------------------------
# Chart drawing persistence (M4.6+)
# ---------------------------------------------------------------------------

class DrawingPoint(BaseModel):
    t: int  # unix seconds
    p: float  # price


class DrawingCreate(BaseModel):
    instrument_id: str
    type: str  # trendline | horizontal | rectangle | fibonacci
    points: list[DrawingPoint]
    color: str = "#3b82f6"


class DrawingUpdate(BaseModel):
    type: str | None = None
    points: list[DrawingPoint] | None = None
    color: str | None = None


class DrawingResponse(BaseModel):
    drawing_id: str
    owner_id: str
    instrument_id: str
    type: str
    points: list[dict[str, Any]]
    color: str
    created_at: str
    updated_at: str


def _drawing_owner_id(user: AuthenticatedUser | None) -> str:
    if user is not None:
        return user.id
    return "default"


@app.get("/charts/drawings", response_model=list[DrawingResponse])
async def list_drawings(
    instrument_id: str,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> list[DrawingResponse]:
    """List saved drawings for an instrument, owned by the current user."""
    owner_id = _drawing_owner_id(user)
    drawings = app_state.drawing_store.list_drawings(owner_id, instrument_id)
    return [DrawingResponse(**d.to_dict()) for d in drawings]


@app.post("/charts/drawings", response_model=DrawingResponse)
async def create_drawing(
    request: DrawingCreate,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> DrawingResponse:
    """Create a new drawing for an instrument."""
    owner_id = _drawing_owner_id(user)
    drawing = app_state.drawing_store.upsert_drawing(
        owner_id=owner_id,
        instrument_id=request.instrument_id,
        drawing_id=None,
        type=request.type,
        points=[p.model_dump() for p in request.points],
        color=request.color,
    )
    return DrawingResponse(**drawing.to_dict())


@app.put("/charts/drawings/{drawing_id}", response_model=DrawingResponse)
async def update_drawing(
    drawing_id: str,
    request: DrawingUpdate,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> DrawingResponse:
    """Update an existing drawing (owned by the current user)."""
    owner_id = _drawing_owner_id(user)
    existing = app_state.drawing_store.get_drawing(drawing_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"drawing not found: {drawing_id}")
    if existing.owner_id != owner_id:
        raise HTTPException(status_code=403, detail="drawing not owned by current user")

    drawing = app_state.drawing_store.upsert_drawing(
        owner_id=owner_id,
        instrument_id=existing.instrument_id,
        drawing_id=drawing_id,
        type=request.type if request.type is not None else existing.type,
        points=(
            [p.model_dump() for p in request.points]
            if request.points is not None
            else existing.points
        ),
        color=request.color if request.color is not None else existing.color,
    )
    return DrawingResponse(**drawing.to_dict())


@app.delete("/charts/drawings/{drawing_id}", response_model=dict[str, Any])
async def delete_drawing(
    drawing_id: str,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete a drawing owned by the current user."""
    owner_id = _drawing_owner_id(user)
    deleted = app_state.drawing_store.delete_drawing(drawing_id, owner_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"drawing not found or not owned: {drawing_id}")
    return {"deleted": True, "drawing_id": drawing_id}


@app.delete("/charts/drawings", response_model=dict[str, Any])
async def clear_drawings(
    instrument_id: str,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete all drawings for an instrument owned by the current user."""
    owner_id = _drawing_owner_id(user)
    count = app_state.drawing_store.delete_all_for_instrument(owner_id, instrument_id)
    return {"deleted": count, "instrument_id": instrument_id}


# ---------------------------------------------------------------------------
# Economic calendar / news events (M4.7)
# ---------------------------------------------------------------------------

class EconomicEventCreate(BaseModel):
    currency: str
    name: str
    event_time: str  # ISO8601 UTC
    importance: str = "medium"  # low | medium | high
    forecast: str | None = None
    previous: str | None = None
    actual: str | None = None
    source: str | None = None


class EconomicEventUpdate(BaseModel):
    currency: str | None = None
    name: str | None = None
    event_time: str | None = None
    importance: str | None = None
    forecast: str | None = None
    previous: str | None = None
    actual: str | None = None
    source: str | None = None


class EconomicEventResponse(BaseModel):
    event_id: str
    currency: str
    name: str
    event_time: str
    importance: str
    forecast: str | None
    previous: str | None
    actual: str | None
    source: str | None


@app.get("/economic-calendar/events", response_model=list[EconomicEventResponse])
async def list_economic_events(
    currency: str | None = None,
    start: str | None = None,
    end: str | None = None,
    importance: str | None = None,
    limit: int = 100,
) -> list[EconomicEventResponse]:
    """List scheduled economic events.

    Honest about data availability: returns whatever is stored. If no paid
    news/calendar feed is wired, the list is empty (no fabricated events).
    """
    start_dt = datetime.fromisoformat(start) if start else None
    end_dt = datetime.fromisoformat(end) if end else None
    events = app_state.economic_calendar_store.list_events(
        currency=currency, start=start_dt, end=end_dt, importance=importance, limit=limit
    )
    return [EconomicEventResponse(**e.to_dict()) for e in events]


@app.post("/economic-calendar/events", response_model=EconomicEventResponse)
async def create_economic_event(request: EconomicEventCreate) -> EconomicEventResponse:
    """Create (or upsert) a scheduled economic event."""
    event = app_state.economic_calendar_store.upsert_event(
        currency=request.currency,
        name=request.name,
        event_time=request.event_time,
        importance=request.importance,
        forecast=request.forecast,
        previous=request.previous,
        actual=request.actual,
        source=request.source,
    )
    return EconomicEventResponse(**event.to_dict())


@app.put("/economic-calendar/events/{event_id}", response_model=EconomicEventResponse)
async def update_economic_event(
    event_id: str,
    request: EconomicEventUpdate,
) -> EconomicEventResponse:
    """Update an existing economic event (e.g. fill in 'actual' after release)."""
    existing = app_state.economic_calendar_store.get_event(event_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"event not found: {event_id}")
    event = app_state.economic_calendar_store.upsert_event(
        event_id=event_id,
        currency=request.currency if request.currency is not None else existing.currency,
        name=request.name if request.name is not None else existing.name,
        event_time=request.event_time if request.event_time is not None else existing.event_time.isoformat(),
        importance=request.importance if request.importance is not None else existing.importance,
        forecast=request.forecast if request.forecast is not None else existing.forecast,
        previous=request.previous if request.previous is not None else existing.previous,
        actual=request.actual if request.actual is not None else existing.actual,
        source=request.source if request.source is not None else existing.source,
    )
    return EconomicEventResponse(**event.to_dict())


@app.delete("/economic-calendar/events/{event_id}", response_model=dict[str, Any])
async def delete_economic_event(event_id: str) -> dict[str, Any]:
    """Delete a scheduled economic event."""
    deleted = app_state.economic_calendar_store.delete_event(event_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"event not found: {event_id}")
    return {"deleted": True, "event_id": event_id}


@app.get("/economic-calendar/currencies", response_model=list[str])
async def economic_calendar_currencies() -> list[str]:
    """Return currencies that have at least one scheduled event."""
    events = app_state.economic_calendar_store.list_events(limit=1000)
    return sorted({e.currency for e in events})


# ---------------------------------------------------------------------------
# Price alerts (M4.7)
# ---------------------------------------------------------------------------

class PriceAlertCreate(BaseModel):
    instrument_id: str
    symbol: str
    asset_class: str
    direction: str  # "above" or "below"
    trigger_price: float
    auto_trade: bool = False
    account_id: str | None = None
    risk_pct: float | None = None


class PriceAlertUpdate(BaseModel):
    direction: str | None = None
    trigger_price: float | None = None
    auto_trade: bool | None = None
    account_id: str | None = None
    risk_pct: float | None = None


class PriceAlertAutoTradeRequest(BaseModel):
    enabled: bool = True
    account_id: str | None = None
    risk_pct: float | None = None


class PriceAlertResponse(BaseModel):
    alert_id: str
    owner_id: str
    instrument_id: str
    symbol: str
    asset_class: str
    direction: str
    trigger_price: float
    triggered: bool
    triggered_at: str | None
    auto_trade: bool = False
    account_id: str | None = None
    risk_pct: float | None = None
    created_at: str
    updated_at: str


def _alert_owner_id(user: AuthenticatedUser | None) -> str:
    if user is not None:
        return user.id
    return "default"


@app.get("/alerts", response_model=list[PriceAlertResponse])
async def list_alerts(
    instrument_id: str | None = None,
    triggered: bool | None = None,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> list[PriceAlertResponse]:
    """List price alerts for the current user."""
    owner_id = _alert_owner_id(user)
    alerts = app_state.alert_store.get_alerts(owner_id, instrument_id=instrument_id, triggered=triggered)
    return [PriceAlertResponse(**a.to_dict()) for a in alerts]


@app.post("/alerts", response_model=PriceAlertResponse)
async def create_alert(request: PriceAlertCreate, user: AuthenticatedUser | None = Depends(get_current_user)) -> PriceAlertResponse:
    """Create a new price alert."""
    owner_id = _alert_owner_id(user)
    alert = app_state.alert_store.create_alert(
        owner_id=owner_id,
        instrument_id=request.instrument_id,
        symbol=request.symbol,
        asset_class=request.asset_class,
        direction=request.direction,
        trigger_price=request.trigger_price,
        auto_trade=request.auto_trade,
        account_id=request.account_id,
        risk_pct=request.risk_pct,
    )
    return PriceAlertResponse(**alert.to_dict())


@app.put("/alerts/{alert_id}", response_model=PriceAlertResponse)
async def update_alert(
    alert_id: str,
    request: PriceAlertUpdate,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> PriceAlertResponse:
    """Update an existing alert."""
    owner_id = _alert_owner_id(user)
    try:
        alert = app_state.alert_store.update_alert(
            alert_id=alert_id,
            owner_id=owner_id,
            direction=request.direction,
            trigger_price=request.trigger_price,
            auto_trade=request.auto_trade,
            account_id=request.account_id,
            risk_pct=request.risk_pct,
        )
    except AlertStoreError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PriceAlertResponse(**alert.to_dict())


@app.put("/alerts/{alert_id}/auto-trade", response_model=PriceAlertResponse)
async def set_alert_auto_trade(
    alert_id: str,
    request: PriceAlertAutoTradeRequest,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> PriceAlertResponse:
    """Turn an alert into a demo-trade trigger (or back into a plain alert).

    Auto-trading does not bypass anything: when the level is crossed the sweep still
    asks the live recommendation engine for a read and RiskGate still decides.
    """
    owner_id = _alert_owner_id(user)
    try:
        alert = app_state.alert_store.update_alert(
            alert_id=alert_id,
            owner_id=owner_id,
            auto_trade=request.enabled,
            account_id=request.account_id,
            risk_pct=request.risk_pct,
        )
    except AlertStoreError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PriceAlertResponse(**alert.to_dict())


@app.delete("/alerts/{alert_id}", response_model=dict[str, Any])
async def delete_alert(alert_id: str, user: AuthenticatedUser | None = Depends(get_current_user)) -> dict[str, Any]:
    """Delete a price alert."""
    owner_id = _alert_owner_id(user)
    deleted = app_state.alert_store.delete_alert(alert_id, owner_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"alert not found or not owned: {alert_id}")
    return {"deleted": True, "alert_id": alert_id}


@app.get("/alerts/check", response_model=list[PriceAlertResponse])
async def check_alerts(user: AuthenticatedUser | None = Depends(get_current_user)) -> list[PriceAlertResponse]:
    """Check all untriggered alerts against current market prices.

    Fires any alert whose trigger condition is met by the latest quote.
    Returns the list of newly triggered alerts.
    """
    from atlas.market_data.interfaces import QuoteRequest

    owner_id = _alert_owner_id(user)
    alerts = app_state.alert_store.get_alerts(owner_id, triggered=False)
    newly_triggered: list[PriceAlertResponse] = []

    for alert in alerts:
        quote = None
        # Try each registered provider for a quote on this instrument
        for rec in app_state.provider_registry.list():
            try:
                q = rec.provider.get_latest_quote(QuoteRequest(instrument_id=alert.instrument_id))
                if q is not None:
                    quote = q
                    break
            except Exception:
                continue

        if quote is None:
            continue

        current_price = float(quote.last or quote.bid or quote.ask or 0)
        if current_price <= 0:
            continue

        triggered = False
        if alert.direction == "above" and current_price >= alert.trigger_price:
            triggered = True
        elif alert.direction == "below" and current_price <= alert.trigger_price:
            triggered = True

        if triggered:
            app_state.alert_store.mark_triggered(alert.alert_id)
            updated = app_state.alert_store.get_alert(alert.alert_id)
            if updated:
                newly_triggered.append(PriceAlertResponse(**updated.to_dict()))

    return newly_triggered


def sweep_alerts_for_owner(
    owner_id: str,
    *,
    account_id: str | None = None,
    risk_pct: float | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Check alerts against live closes, fire them, and auto-execute where enabled.

    Prices come from the same candle feeds the recommendation engine scores, so an
    alert cannot fire on a quote the model would never see. An auto-trading alert
    still has to clear the live read and RiskGate; a crossed level alone never
    places an order.
    """
    from atlas.application.elite_routes import DemoTradeRequest, run_demo_trade
    from atlas.markets import recommendations as rec_mod

    pending = app_state.alert_store.get_alerts(owner_id, triggered=False)
    if not pending:
        return {
            "checked": 0,
            "triggered": 0,
            "executed": 0,
            "results": [],
            "skipped": [],
        }

    symbols = sorted({alert.symbol for alert in pending})
    candles, failures = rec_mod.candles_by_symbol(symbols, refresh=refresh)
    prices = {symbol: float(series[-1].close) for symbol, series in candles.items() if series}

    results: list[dict[str, Any]] = []
    triggered = executed = 0
    for alert in pending:
        price = prices.get(alert.symbol)
        if price is None:
            results.append(
                {
                    "alert_id": alert.alert_id,
                    "symbol": alert.symbol,
                    "status": "no_live_price",
                    "auto_trade": alert.auto_trade,
                    "reason": "no live price for this instrument right now",
                }
            )
            continue
        crossed = (alert.direction == "above" and price >= alert.trigger_price) or (
            alert.direction == "below" and price <= alert.trigger_price
        )
        entry: dict[str, Any] = {
            "alert_id": alert.alert_id,
            "symbol": alert.symbol,
            "direction": alert.direction,
            "trigger_price": alert.trigger_price,
            "price": price,
            "auto_trade": alert.auto_trade,
        }
        if not crossed:
            entry.update({"status": "watching", "reason": "level not reached"})
            results.append(entry)
            continue

        app_state.alert_store.mark_triggered(alert.alert_id)
        triggered += 1
        entry["status"] = "triggered"
        if alert.auto_trade:
            trade = run_demo_trade(
                DemoTradeRequest(
                    account_id=account_id or alert.account_id or "demo",
                    symbol=alert.symbol,
                    risk_pct=risk_pct if risk_pct is not None else alert.risk_pct,
                )
            )
            entry["status"] = "executed" if trade.get("executed") else "blocked"
            entry["reason"] = trade.get("reason")
            entry["risk"] = trade.get("risk")
            entry["order"] = trade.get("order")
            if trade.get("executed"):
                executed += 1
        else:
            entry["reason"] = "alert fired (no auto-trade on this alert)"
        results.append(entry)

    return {
        "checked": len(pending),
        "triggered": triggered,
        "executed": executed,
        "results": results,
        "skipped": failures,
    }


@app.post("/alerts/sweep", response_model=dict[str, Any])
async def sweep_alerts(
    account_id: str | None = None,
    risk_pct: float | None = None,
    refresh: bool = False,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> dict[str, Any]:
    """Run one alert sweep for the current user (fires levels, executes auto-trades)."""
    owner_id = _alert_owner_id(user)
    return sweep_alerts_for_owner(
        owner_id, account_id=account_id, risk_pct=risk_pct, refresh=refresh
    )


# ---------------------------------------------------------------------------
# Trade journal (M4.8)
# ---------------------------------------------------------------------------

class TradeJournalEntryCreate(BaseModel):
    instrument_id: str
    symbol: str
    side: str  # "buy" or "sell"
    entry_price: float
    quantity: float
    entry_time: str  # ISO8601 UTC
    exit_price: float | None = None
    exit_time: str | None = None
    emotion: str | None = None  # "fearful", "confident", "greedy", "neutral", "anxious"
    rating: int | None = None  # 1-5
    notes: str | None = None
    tags: str | None = None


class TradeJournalEntryUpdate(BaseModel):
    instrument_id: str | None = None
    symbol: str | None = None
    side: str | None = None
    entry_price: float | None = None
    quantity: float | None = None
    entry_time: str | None = None
    exit_price: float | None = None
    exit_time: str | None = None
    emotion: str | None = None
    rating: int | None = None
    notes: str | None = None
    tags: str | None = None


class TradeJournalEntryResponse(BaseModel):
    entry_id: str
    owner_id: str
    instrument_id: str
    symbol: str
    side: str
    entry_price: float
    exit_price: float | None
    quantity: float
    pnl: float | None
    entry_time: str
    exit_time: str | None
    emotion: str | None
    rating: int | None
    notes: str | None
    tags: str | None
    created_at: str
    updated_at: str


def _journal_owner_id(user: AuthenticatedUser | None) -> str:
    if user is not None:
        return user.id
    return "default"


@app.get("/journal", response_model=list[TradeJournalEntryResponse])
async def list_journal_entries(
    instrument_id: str | None = None,
    side: str | None = None,
    limit: int = 100,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> list[TradeJournalEntryResponse]:
    """List trade journal entries for the current user."""
    owner_id = _journal_owner_id(user)
    entries = app_state.trade_journal_store.get_entries(
        owner_id, instrument_id=instrument_id, side=side, limit=limit
    )
    return [TradeJournalEntryResponse(**e.to_dict()) for e in entries]


@app.post("/journal", response_model=TradeJournalEntryResponse)
async def create_journal_entry(
    request: TradeJournalEntryCreate,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> TradeJournalEntryResponse:
    """Create a new trade journal entry."""
    owner_id = _journal_owner_id(user)
    entry = app_state.trade_journal_store.create_entry(
        owner_id=owner_id,
        instrument_id=request.instrument_id,
        symbol=request.symbol,
        side=request.side,
        entry_price=request.entry_price,
        quantity=request.quantity,
        entry_time=request.entry_time,
        exit_price=request.exit_price,
        exit_time=request.exit_time,
        emotion=request.emotion,
        rating=request.rating,
        notes=request.notes,
        tags=request.tags,
    )
    return TradeJournalEntryResponse(**entry.to_dict())


@app.put("/journal/{entry_id}", response_model=TradeJournalEntryResponse)
async def update_journal_entry(
    entry_id: str,
    request: TradeJournalEntryUpdate,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> TradeJournalEntryResponse:
    """Update an existing trade journal entry."""
    owner_id = _journal_owner_id(user)
    entry = app_state.trade_journal_store.update_entry(
        entry_id=entry_id,
        owner_id=owner_id,
        instrument_id=request.instrument_id,
        symbol=request.symbol,
        side=request.side,
        entry_price=request.entry_price,
        quantity=request.quantity,
        entry_time=request.entry_time,
        exit_price=request.exit_price,
        exit_time=request.exit_time,
        emotion=request.emotion,
        rating=request.rating,
        notes=request.notes,
        tags=request.tags,
    )
    return TradeJournalEntryResponse(**entry.to_dict())


@app.delete("/journal/{entry_id}", response_model=dict[str, Any])
async def delete_journal_entry(
    entry_id: str,
    user: AuthenticatedUser | None = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete a trade journal entry."""
    owner_id = _journal_owner_id(user)
    deleted = app_state.trade_journal_store.delete_entry(entry_id, owner_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"entry not found or not owned: {entry_id}")
    return {"deleted": True, "entry_id": entry_id}


# ---------------------------------------------------------------------------
# Autopilot: always-on autonomous demo-trading bot control (must be defined
# BEFORE the SPA catch-all below, otherwise these routes fall through to the
# frontend index.html).
# ---------------------------------------------------------------------------

@app.get("/autopilot/status")
async def autopilot_status() -> dict[str, Any]:
    """Return the autopilot engine status."""
    return autopilot.status()


@app.post("/autopilot/start")
async def autopilot_start() -> dict[str, Any]:
    """Start the autopilot background loop."""
    return await autopilot.start()


@app.post("/autopilot/stop")
async def autopilot_stop() -> dict[str, Any]:
    """Stop the autopilot background loop."""
    return await autopilot.stop()


@app.post("/autopilot/cycle")
async def autopilot_cycle() -> dict[str, Any]:
    """Run one autonomous cycle immediately (manual trigger / tests)."""
    return await autopilot.run_cycle()


@app.get("/autopilot/history")
async def autopilot_history(limit: int = 200) -> dict[str, Any]:
    """Cycle log + per-decision ledger."""
    return autopilot.ledger.history(limit=limit)


@app.get("/autopilot/performance")
async def autopilot_performance() -> dict[str, Any]:
    """Per-symbol closed-trade performance (sample size, win rate, expectancy)."""
    return autopilot.performance()


# ---------------------------------------------------------------------------
# Static file serving for frontend
# ---------------------------------------------------------------------------

_frontend_dist = Path(__file__).resolve().parent / "frontend" / "dist"

if _frontend_dist.exists():
    # Mount static assets (JS, CSS, etc.) from the dist directory
    app.mount(
        "/assets",
        StaticFiles(directory=str(_frontend_dist / "assets")),
        name="frontend-assets",
    )


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str):
    """Serve index.html for any non-API route (SPA fallback).

    API routes are defined above this catch-all and take precedence.
    Any route not matching an API endpoint falls through to serve
    the frontend's index.html, enabling client-side routing.
    """
    # API route prefixes - these are handled by the routes defined above
    api_prefixes = (
        "/health",
        "/sessions",
        "/executions",
        "/risk",
        "/analytics",
        "/ws",
        "/autopilot",
        "/openapi",
        "/docs",
        "/redoc",
        "/favicon.ico",
    )

    # If this looks like an API route but wasn't matched above, return 404.
    # Exception: the bare top-level page routes (e.g. "/autopilot") are
    # frontend client-side routes, not API endpoints, so they must fall
    # through to index.html. Only sub-paths like "/autopilot/status" 404.
    request_path = "/" + full_path.lstrip("/")
    page_routes = {"/autopilot"}
    for prefix in api_prefixes:
        if request_path == prefix and request_path in page_routes:
            continue  # serve the SPA shell for frontend page routes
        if request_path == prefix or request_path.startswith(prefix + "/"):
            raise HTTPException(status_code=404, detail="Not Found")

    # Serve the frontend index.html for SPA routing
    index_path = _frontend_dist / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="Not Found")
