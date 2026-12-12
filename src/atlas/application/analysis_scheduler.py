"""Always-on AI analysis scheduler (M4.6+).

Runs ATLAS analysis cycles on a background interval for a configured universe
of instruments and records real predictions to the ledger. Users see fresh
signals without pressing "Analyze" -- the scanner/observatory picks them up
automatically via the predictions/opportunities endpoints.

Design rules (non-negotiable):
- Only real market data and real model outputs. No synthetic predictions.
- RiskGate remains authoritative for any eventual execution; this scheduler
  only records analytical predictions, it never places orders.
- Fail closed: a cycle that errors is logged and skipped, never reported as a
  successful prediction.
- Configurable interval; default tuned for daily data (no point re-running
  more often than the data refreshes).
- Opt-in via env var ATLAS_ANALYSIS_SCHEDULER_ENABLED=1 so it never runs
  unless explicitly turned on.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime
from typing import Any

from atlas.orchestration.service import OrchestratorError


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


# Default universe: instruments with a real data path (forex + crypto).
# Users/operators can extend via ATLAS_ANALYSIS_UNIVERSE (comma-separated symbols).
DEFAULT_UNIVERSE = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "USD/CHF",
    "AUD/USD",
    "USD/CAD",
    "NZD/USD",
    "BTC/USD",
    "ETH/USD",
]


def _parse_universe() -> list[str]:
    raw = os.environ.get("ATLAS_ANALYSIS_UNIVERSE", "").strip()
    if not raw:
        return list(DEFAULT_UNIVERSE)
    return [s.strip() for s in raw.split(",") if s.strip()]


class AnalysisScheduler:
    """Background loop that runs analysis cycles for the instrument universe.

    A single persistent \"auto-analysis\" session is created on first tick and
    reused for every cycle, so we don't churn sessions. Each instrument in the
    universe gets one cycle per tick; its prediction (if any) is recorded to
    the ledger by the orchestrator.
    """

    def __init__(
        self,
        orchestrator=None,
        paper_engine=None,
        interval_seconds: int | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.paper_engine = paper_engine
        self.interval_seconds = interval_seconds or _env_int("ATLAS_ANALYSIS_INTERVAL_SECONDS", 3600)
        self.enabled = _env_bool("ATLAS_ANALYSIS_SCHEDULER_ENABLED", False)
        self.universe = _parse_universe()

        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._session_id: str | None = None
        self._last_tick: str | None = None
        self._last_error: str | None = None
        self._cycles_run = 0
        self._cycles_ok = 0
        self._cycles_failed = 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def is_running(self) -> bool:
        return self._running

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "running": self._running,
            "interval_seconds": self.interval_seconds,
            "universe": self.universe,
            "session_id": self._session_id,
            "last_tick": self._last_tick,
            "last_error": self._last_error,
            "cycles_run": self._cycles_run,
            "cycles_ok": self._cycles_ok,
            "cycles_failed": self._cycles_failed,
        }

    async def start(self) -> dict[str, Any]:
        if not self.enabled:
            return {"status": "disabled", "reason": "ATLAS_ANALYSIS_SCHEDULER_ENABLED=1 required"}
        if self._running:
            return {"status": "already_running"}
        self._running = True
        self._task = asyncio.create_task(self._loop())
        return {"status": "started", "interval_seconds": self.interval_seconds, "universe": self.universe}

    async def stop(self) -> dict[str, Any]:
        if not self._running:
            return {"status": "not_running"}
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        return {"status": "stopped"}

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    async def _loop(self) -> None:
        while self._running:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - scheduler must not die
                self._last_error = f"tick error: {exc}"
                self._cycles_failed += 1
            await asyncio.sleep(self.interval_seconds)

    async def _tick(self) -> None:
        if self.orchestrator is None:
            self._last_error = "orchestrator unavailable"
            return
        now = datetime.now(UTC)
        self._last_tick = now.isoformat()
        self._cycles_run += 1

        # Ensure a persistent auto-analysis session exists.
        if self._session_id is None:
            try:
                # The orchestrator requires an existing paper account; create it
                # once for the scheduler's dedicated account.
                if self.paper_engine is not None:
                    try:
                        self.paper_engine.get_account("auto-analysis")
                    except Exception:  # noqa: BLE001 - account missing, create it
                        self.paper_engine.create_account(
                            account_id="auto-analysis",
                            name="Auto Analysis",
                            initial_capital=10000.0,
                            metadata={"created_via": "analysis_scheduler", "paper_only": True},
                        )
                session = self.orchestrator.start_session(
                    {
                        "account_id": "auto-analysis",
                        "symbols": self.universe,
                        "timeframe": "1d",
                        "bars": 200,
                        "interval_seconds": 0,
                        "max_cycles": 1,
                        "max_staleness_seconds": None,
                        "min_confidence": 0.15,
                        "min_probability_edge": 0.03,
                        "risk_per_trade_pct": 0.005,
                        "max_daily_loss_pct": 0.02,
                        "take_profit_r_multiple": 2.0,
                        "stop_atr_lookback": 14,
                        "stop_atr_mult": 1.5,
                        "horizon_bars": 1,
                        "data_source": "market_data_service",
                    }
                )
                self._session_id = session.session_id
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"session start failed: {exc}"
                return

        # Run one cycle per instrument in the universe.
        ok = 0
        failed = 0
        for symbol in self.universe:
            try:
                self.orchestrator.run_cycle(self._session_id, symbol=symbol)
                ok += 1
            except OrchestratorError as exc:
                # "active cycle already exists" etc. -- not a fatal scheduler error,
                # but record it so operators can see what's happening.
                self._last_error = f"{symbol}: {exc}"
                failed += 1
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"{symbol}: {exc}"
                failed += 1
        self._cycles_ok += ok
        self._cycles_failed += failed
