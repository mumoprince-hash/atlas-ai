"""Autopilot: the always-on autonomous demo-trading engine.

ATLAS graduates from a manually-clicked demo terminal into a self-running bot.
On a background loop the autopilot:

1. Marks open positions to live closes (via ``mark_open_positions``).
2. Scans the connected universe for actionable live reads.
3. Records every cycle decision to a durable bot ledger (so improvement over
   time is *measured*, never claimed).
4. Opens new demo trades on the ``demo`` account only when a live read is
   actionable, sized via ``size_position``, and approved by RiskGate.
5. Enforces conservative safety caps (per-instrument cap, max concurrent
   positions, conviction threshold, daily drawdown kill-switch).
6. Adapts: symbols with a measured losing record over enough closed trades are
   deprioritized until they prove out.

Design rules (non-negotiable):
- **RiskGate is authoritative.** No trade is filled without its approval; a
  rejection is recorded as a blocked decision, never silently filled.
- **Fail closed.** A cycle that errors is logged and skipped; the loop
  self-heals on the next tick.
- **Real numbers only.** Every recorded decision references a live market read;
  no synthetic signals.
- **Demo only.** The autopilot never touches a live broker; that path is gated
  separately (see ``broker/routing.py``).
- **Secrets are never logged or exposed.**
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


# Conservative default caps (tunable via env and, later, the settings store).
DEFAULT_INTERVAL_SECONDS = _env_int("ATLAS_AUTOPILOT_INTERVAL_SECONDS", 1800)
DEFAULT_CONVICTION_THRESHOLD = _env_float("ATLAS_AUTOPILOT_MIN_CONFIDENCE", 0.60)
DEFAULT_PER_INSTRUMENT_CAP = _env_int("ATLAS_AUTOPILOT_PER_INSTRUMENT_CAP", 1)
DEFAULT_MAX_CONCURRENT = _env_int("ATLAS_AUTOPILOT_MAX_CONCURRENT_POSITIONS", 3)
DEFAULT_RISK_PCT = _env_float("ATLAS_AUTOPILOT_RISK_PCT", 0.005)
DEFAULT_DAILY_DRAWDOWN_PCT = _env_float("ATLAS_AUTOPILOT_DAILY_DRAWDOWN_PCT", 0.03)
# After this many closed bot trades on one symbol with negative expectancy,
# the symbol is deprioritized until it proves out.
ADAPT_MIN_TRADES = _env_int("ATLAS_AUTOPILOT_ADAPT_MIN_TRADES", 5)
ADAPT_EXPECTANCY_FLOOR = _env_float("ATLAS_AUTOPILOT_ADAPT_EXPECTANCY_FLOOR", 0.0)

DEMO_ACCOUNT_ID = "demo"


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# Durable bot ledger
# ---------------------------------------------------------------------------

class BotLedger:
    """Append-only store for autopilot cycle decisions and fills."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_cycles (
                    cycle_id   TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    status     TEXT NOT NULL,
                    note       TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_decisions (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    cycle_id        TEXT NOT NULL,
                    ts              TEXT NOT NULL,
                    symbol          TEXT NOT NULL,
                    asset_class     TEXT,
                    action          TEXT NOT NULL,
                    side            TEXT,
                    confidence      REAL,
                    entry           REAL,
                    stop            REAL,
                    target          REAL,
                    quantity        REAL,
                    risk_approved   INTEGER,
                    risk_reason     TEXT,
                    order_id        TEXT,
                    filled          INTEGER DEFAULT 0,
                    adaptive_bias   REAL DEFAULT 0,
                    note            TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_decisions_symbol ON bot_decisions(symbol)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_decisions_cycle ON bot_decisions(cycle_id)"
            )

    def start_cycle(self, cycle_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO bot_cycles(cycle_id, started_at, status) VALUES (?, ?, 'running')",
                (cycle_id, _now()),
            )

    def finish_cycle(self, cycle_id: str, status: str, note: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE bot_cycles SET finished_at=?, status=?, note=? WHERE cycle_id=?",
                (_now(), status, note, cycle_id),
            )

    def record(self, cycle_id: str, **fields: Any) -> None:
        cols = [
            "cycle_id", "ts", "symbol", "asset_class", "action", "side", "confidence",
            "entry", "stop", "target", "quantity", "risk_approved", "risk_reason",
            "order_id", "filled", "adaptive_bias", "note",
        ]
        values = [
            cycle_id,
            fields.get("ts", _now()),
            fields.get("symbol"),
            fields.get("asset_class"),
            fields.get("action"),
            fields.get("side"),
            fields.get("confidence"),
            fields.get("entry"),
            fields.get("stop"),
            fields.get("target"),
            fields.get("quantity"),
            int(bool(fields.get("risk_approved"))),
            fields.get("risk_reason"),
            fields.get("order_id"),
            int(bool(fields.get("filled"))),
            float(fields.get("adaptive_bias", 0.0)),
            fields.get("note"),
        ]
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO bot_decisions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                values,
            )

    def history(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bot_decisions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            cycles = {
                r["cycle_id"]: dict(r)
                for r in conn.execute("SELECT * FROM bot_cycles ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
            }
        decisions = [dict(r) for r in rows]
        return {"cycles": list(cycles.values()), "decisions": decisions}

    def closed_trades(self) -> list[dict[str, Any]]:
        """Filled decisions that have since been resolved (we resolve via the
        paper trade ledger at read time; here we just surface fills)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bot_decisions WHERE filled=1 ORDER BY ts ASC"
            ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Autopilot engine
# ---------------------------------------------------------------------------

@dataclass
class AutopilotConfig:
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS
    min_confidence: float = DEFAULT_CONVICTION_THRESHOLD
    per_instrument_cap: int = DEFAULT_PER_INSTRUMENT_CAP
    max_concurrent_positions: int = DEFAULT_MAX_CONCURRENT
    risk_pct: float = DEFAULT_RISK_PCT
    daily_drawdown_pct: float = DEFAULT_DAILY_DRAWDOWN_PCT


class Autopilot:
    """Background loop that autonomously trades the ``demo`` account."""

    def __init__(
        self,
        ledger: BotLedger,
        config: AutopilotConfig | None = None,
        *,
        enabled: bool | None = None,
        account_id: str = DEMO_ACCOUNT_ID,
    ) -> None:
        self.ledger = ledger
        self.config = config or AutopilotConfig()
        # Enabled by default in deployment; safe-off under pytest.
        if enabled is None:
            enabled = _env_bool("ATLAS_AUTOPILOT_ENABLED", True)
            if os.environ.get("PYTEST_CURRENT_TEST") or "PYTEST_VERSION" in os.environ:
                enabled = False
        self.enabled = enabled
        self.account_id = account_id

        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._cycles_run = 0
        self._cycles_ok = 0
        self._cycles_failed = 0
        self._last_cycle: str | None = None
        self._last_error: str | None = None
        self._session_peak_equity: float | None = None
        self._kill_active = False
        self._last_digest_day: str | None = None

    # -- lifecycle ---------------------------------------------------------
    def is_running(self) -> bool:
        return self._running

    async def start(self) -> dict[str, Any]:
        if self._running:
            return self.status()
        if not self.enabled:
            return {**self.status(), "started": False, "reason": "autopilot disabled"}
        self._running = True
        self._task = asyncio.create_task(self._loop())
        return {**self.status(), "started": True}

    async def stop(self) -> dict[str, Any]:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            self._task = None
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "enabled": self.enabled,
            "account_id": self.account_id,
            "interval_seconds": self.config.interval_seconds,
            "min_confidence": self.config.min_confidence,
            "per_instrument_cap": self.config.per_instrument_cap,
            "max_concurrent_positions": self.config.max_concurrent_positions,
            "risk_pct": self.config.risk_pct,
            "daily_drawdown_pct": self.config.daily_drawdown_pct,
            "kill_active": self._kill_active,
            "session_peak_equity": self._session_peak_equity,
            "cycles_run": self._cycles_run,
            "cycles_ok": self._cycles_ok,
            "cycles_failed": self._cycles_failed,
            "last_cycle": self._last_cycle,
            "last_error": self._last_error,
        }

    # -- main loop ----------------------------------------------------------
    async def _loop(self) -> None:
        while self._running:
            try:
                await self.run_cycle()
            except Exception as exc:  # noqa: BLE001 - fail closed
                self._cycles_failed += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
            try:
                await asyncio.sleep(self.config.interval_seconds)
            except asyncio.CancelledError:
                break

    async def run_cycle(self) -> dict[str, Any]:
        """Run one autonomous cycle. Safe to call directly in tests."""
        from atlas.application.api import app_state
        from atlas.application import elite_routes
        from atlas.markets import recommendations as rec_mod
        from atlas.paper.models import PositionStatus

        cycle_id = f"cyc_{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        self.ledger.start_cycle(cycle_id)
        self._cycles_run += 1
        self._last_cycle = cycle_id
        try:
            # 1. Mark open positions to live closes before snapshotting.
            try:
                elite_routes.mark_open_positions([self.account_id])
            except Exception:  # noqa: BLE001
                pass

            account = app_state.paper_engine.store.get_account(self.account_id)
            if account is None:
                raise RuntimeError(f"demo account not found: {self.account_id}")

            equity = float(account.total_equity)
            if self._session_peak_equity is None or equity > self._session_peak_equity:
                self._session_peak_equity = equity

            # 2. Daily drawdown kill-switch.
            if self._session_peak_equity and self._session_peak_equity > 0:
                drawdown = (self._session_peak_equity - equity) / self._session_peak_equity
                self._kill_active = drawdown >= self.config.daily_drawdown_pct
            else:
                self._kill_active = False

            # 3. Current open demo positions.
            open_positions = [
                p
                for p in app_state.paper_engine.store.list_positions(self.account_id)
                if p.status == PositionStatus.OPEN
            ]
            open_symbols = {p.symbol for p in open_positions}

            # 4. Adaptive bias per symbol from our own closed trade history.
            bias = self._adaptive_bias()

            # 5. Scan for actionable live reads.
            read = rec_mod.recommend(
                equity=equity,
                risk_pct=self.config.risk_pct,
                max_notional=float(account.available_balance) * rec_mod.RISK_HEADROOM,
                include_no_trade=False,
            )

            opened = 0
            blocked = 0
            for item in read["recommendations"]:
                symbol = item["symbol"]
                confidence = float(item.get("confidence") or 0.0)
                adaptive = bias.get(symbol, 0.0)

                # Conviction threshold.
                if confidence < self.config.min_confidence:
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="skip", side=item.get("side"), confidence=confidence,
                        adaptive_bias=adaptive, note="below conviction threshold",
                    )
                    continue

                # Per-instrument cap.
                if sum(1 for p in open_positions if p.symbol == symbol) >= self.config.per_instrument_cap:
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="skip", side=item.get("side"), confidence=confidence,
                        adaptive_bias=adaptive, note="per-instrument cap reached",
                    )
                    continue

                # Max concurrent positions.
                if len(open_positions) >= self.config.max_concurrent_positions:
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="skip", side=item.get("side"), confidence=confidence,
                        adaptive_bias=adaptive, note="max concurrent positions reached",
                    )
                    break

                # Kill-switch halts new entries.
                if self._kill_active:
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="skip", side=item.get("side"), confidence=confidence,
                        adaptive_bias=adaptive, note="daily drawdown kill-switch active",
                    )
                    break

                # Adaptive deprioritization: skip symbols with a measured losing record.
                if adaptive < 0:
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="skip", side=item.get("side"), confidence=confidence,
                        adaptive_bias=adaptive, note="deprioritized: negative expectancy history",
                    )
                    continue

                # Open the trade through the shared safe path.
                result = elite_routes.run_demo_trade(self._trade_request(self.account_id, symbol))
                if result.get("executed"):
                    order = result.get("order") or {}
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="open", side=(order.get("side") or item.get("side")),
                        confidence=confidence, entry=(order.get("average_fill_price")),
                        quantity=order.get("filled_quantity"),
                        risk_approved=True, order_id=order.get("order_id"),
                        filled=True, adaptive_bias=adaptive,
                        note="autonomous demo fill",
                    )
                    open_symbols.add(symbol)
                    opened += 1
                else:
                    risk = result.get("risk") or {}
                    self.ledger.record(
                        cycle_id, symbol=symbol, asset_class=item.get("asset_class"),
                        action="block", side=item.get("side"), confidence=confidence,
                        risk_approved=bool(risk.get("approved", False)),
                        risk_reason=result.get("reason"),
                        adaptive_bias=adaptive, note="not filled",
                    )
                    blocked += 1

            self._cycles_ok += 1
            note = f"opened={opened} blocked={blocked} open_positions={len(open_positions)} kill={self._kill_active}"
            self.ledger.finish_cycle(cycle_id, "ok", note)
            self._maybe_send_digest(equity, opened, blocked)
            return {
                "cycle_id": cycle_id, "status": "ok", "opened": opened,
                "blocked": blocked, "open_positions": len(open_positions),
                "kill_active": self._kill_active, "equity": equity,
            }
        except Exception as exc:  # noqa: BLE001
            self._cycles_failed += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            self.ledger.finish_cycle(cycle_id, "error", self._last_error)
            raise

    # -- learning -----------------------------------------------------------
    def _maybe_send_digest(self, equity: float, opened: int, blocked: int) -> None:
        """Send a once-daily email digest. Best-effort; never raises."""
        today = datetime.now(UTC).date().isoformat()
        if self._last_digest_day == today:
            return
        try:
            from atlas.application import notifications as notify_mod

            perf = self.performance()
            symbols = perf.get("symbols") or []
            n_trades = sum(s["sample_size"] for s in symbols)
            wins = sum(s["sample_size"] * s["win_rate"] for s in symbols)
            win_rate = (wins / n_trades) if n_trades else 0.0
            notify_mod.send(
                event="autopilot_daily_digest",
                subject="ATLAS Autopilot daily digest",
                message=(
                    f"Equity ${equity:,.2f} | opened {opened} | blocked {blocked} | "
                    f"closed trades {n_trades} | win rate {win_rate:.1%}"
                ),
                payload={"equity": equity, "opened": opened, "blocked": blocked, "closed_trades": n_trades},
            )
            self._last_digest_day = today
        except Exception:  # noqa: BLE001 - a digest must never break a cycle
            self._last_digest_day = today

    @staticmethod
    def _trade_request(account_id: str, symbol: str) -> Any:
        """Build the pydantic DemoTradeRequest object run_demo_trade expects."""
        from atlas.application.elite_routes import DemoTradeRequest

        return DemoTradeRequest(account_id=account_id, symbol=symbol)

    def _adaptive_bias(self) -> dict[str, float]:
        """Return {symbol: bias} where bias < 0 means deprioritize.

        Derived from the paper account's own closed trades: a symbol with at
        least ADAPT_MIN_TRADES closed trades and negative expectancy gets a
        negative bias (skipped). Otherwise 0.0 (no opinion yet).
        """
        try:
            from atlas.application.api import app_state

            trades = app_state.paper_engine.store.list_trades(self.account_id)
        except Exception:  # noqa: BLE001
            return {}

        by_symbol: dict[str, list[float]] = {}
        for t in trades:
            pnl = float(getattr(t, "realized_pnl", 0.0) or 0.0)
            by_symbol.setdefault(t.symbol, []).append(pnl)

        bias: dict[str, float] = {}
        for symbol, pnls in by_symbol.items():
            if len(pnls) < ADAPT_MIN_TRADES:
                continue
            expectancy = sum(pnls) / len(pnls)
            if expectancy < ADAPT_EXPECTANCY_FLOOR:
                bias[symbol] = -1.0
        return bias

    def performance(self) -> dict[str, Any]:
        """Per-symbol performance derived from the demo account's closed trades."""
        try:
            from atlas.application.api import app_state

            trades = app_state.paper_engine.store.list_trades(self.account_id)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "symbols": []}

        by_symbol: dict[str, list[float]] = {}
        for t in trades:
            by_symbol.setdefault(t.symbol, []).append(float(getattr(t, "realized_pnl", 0.0) or 0.0))

        symbols = []
        for symbol, pnls in sorted(by_symbol.items()):
            n = len(pnls)
            wins = sum(1 for p in pnls if p > 0)
            total = sum(pnls)
            expectancy = total / n if n else 0.0
            symbols.append({
                "symbol": symbol,
                "sample_size": n,
                "win_rate": round(wins / n, 4) if n else 0.0,
                "expectancy": round(expectancy, 4),
                "equity_delta": round(total, 2),
                "deprioritized": (n >= ADAPT_MIN_TRADES and expectancy < ADAPT_EXPECTANCY_FLOOR),
            })
        return {"account_id": self.account_id, "symbols": symbols}
