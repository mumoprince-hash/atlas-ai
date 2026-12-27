# ATLAS Autonomous Trading Bot — Product Requirements Document

## Overview
- **Summary**: Graduate ATLAS from a manually-clicked demo terminal into an always-on, self-running trading bot: a background engine that continuously scans all connected markets, autonomously places and manages demo trades on the `demo` account, learns from every closed trade (measured, displayed, and self-tuning where the data justifies it), and serves the user a personal trade list filtered by the markets/instruments/timeframes they chose at registration. It stays deployed 24/7 on Render so it keeps trading while the user is offline.
- **Purpose**: The user wants a genuinely advanced trading bot that operates without anyone pressing buttons — it improves through its own trade history — plus a clean, human-gated path to real-money trading via Kraken (Coinbase later).
- **Target Users**: The single ATLAS operator (the user), who registers a profile (markets/instruments/style/timeframes/sessions), watches the bot trade demo autonomously, receives trade suggestions by email, and will later unlock live Kraken trading deliberately.

## Goals
- **G-1**: A background autonomous engine runs automatically whenever the API runs (no manual start), scans the full connected universe, and places/manages demo trades on the `demo` account under RiskGate authority — continuously, even while the user is offline.
- **G-2**: Every trade the bot takes is logged to a durable "bot run" ledger: cycle id, timestamp, signal, entry/stop/target, sizing, RiskGate decision, fill, and eventual resolution (win/loss/pips/equity impact) — so improvement over time is measured, not claimed.
- **G-3**: A per-symbol / per-market / per-timeframe performance table derived from the bot's own closed trades is visible in the UI (Track Record / Bot pages), and the engine adapts where the evidence supports it (e.g. down-rank instruments with a measured losing record; never enforce MTF confluence — measured −15.42 pp).
- **G-4**: Trade suggestions are personalized: the "what should I take" feed (and bot trade selection) is filtered by the user's `TraderProfile` markets, instruments, timeframes, and style — defaulting sensibly when no profile is set.
- **G-5**: Email (SMTP) alerts for autonomous fills, flips, and daily digests; configured via env vars; never blocking trading; secrets never logged.
- **G-6**: The app deploys as an always-on service on Render (user's account, already linked to GitHub), surviving without the user's laptop.
- **G-7**: A strictly-scaffolded live-trading path for Kraken: adapter exists (`brok/kraken_demo.py`); wire RiskGate → broker routing behind explicit, separate manual unlock flags; zero real orders until the user flips them on.

## Non-Goals
- No real-money trading in this phase (Kraken wiring is scaffolding + sandbox/demo-endpoint routing only).
- No multi-tenant SaaS / signup flows beyond the existing local profile store.
- No new data vendors. No fabricated accuracy numbers. No forcing MTF confluence (measured negative).
- No mobile app, no Telegram/Discord (email only this phase).

## Background & Context
- `run_demo_trade()` in `application/elite_routes.py` (L747) already performs the full safe path: live `recommend()` read → `size_position` → RiskGate → paper fill, refusing trades that contradict the live read. This becomes the bot's execution primitive.
- `AnalysisScheduler` (`application/analysis_scheduler.py`) is an opt-in background loop (env-gated, default off) recording predictions only; it never trades.
- `TraderProfileStore` (`application/trader_profile.py`) already persists per-user `markets`, `instruments`, `trading_style`, `timeframes`, `sessions`.
- `notifications.py` already has SMTP channel support (env-gated, unconfigured).
- `broker/kraken_demo.py` maps Kraken demo REST onto the unified `BrokerAdapter`; `broker/routing.py` exists.
- Render: `render.yaml` exists (free plan, Docker, builds frontend at entrypoint). Free instances sleep; user must run always-on paid instance for 24/7.
- Measured facts: walk-forward accuracy 56.6% (712 calls); backtest 840 trades, 46% win, −9.17% return, DD −29.89%. MTF confluence delta −15.42 pp. Demo equity ~$9,853.83.

## Functional Requirements
- **FR-1**: Autonomous engine module (`application/autopilot.py`) with a persistent background task that, on each cycle: marks open positions to live closes (`mark_open_positions`), scans the universe (`scan_markets`/`recommend`), closes/manages open positions when stop/target/exit-signal hits, and opens new demo trades on `demo` only when a live read is actionable, sized via `size_position`, approved by RiskGate, respecting per-instrument open-position cap and daily-loss drawdown kill-switch.
- **FR-2**: Autopilot is ON by default in the deployed app (env `ATLAS_AUTOPILOT_ENABLED` default true), startable/stopable via API (`GET/POST /autopilot/status|start|stop`), and safe-off in tests (`ATLAS_AUTOPILOT=0` / pytest).
- **FR-3**: Conservative default caps (tunable in a settings store + UI): scan interval 1800s; conviction threshold ≥ 0.60 max(0.5, model score band); max 1 open position per instrument; max 3 concurrent demo positions; daily drawdown kill −3% of demo equity; risk per trade 0.5%.
- **FR-4**: Bot trade ledger (`data/paper/bot_runs.db` or paper table): every cycle decision + every fill persisted with resolution; `GET /autopilot/history` and `GET /autopilot/performance` endpoints.
- **FR-5**: Learned adaptation: the engine reads its own closed-trade performance; instruments with ≥ N closed trades and a negative expectancy are deprioritized/skipped until they prove out; exposed as an "adaptive bias" field per symbol in recommendations.
- **FR-6**: Personalized suggestions: `GET /elite/recommendations?personalized=1` filters the scan results by the caller's TraderProfile (markets, instruments, timeframes); bot cycle selection likewise prefers profile-supported symbols; a frontend "My Trade Plan" view shows only profile-filtered actionable ideas.
- **FR-7**: Email alerts: on autonomous fill, on position stop/target exit, and a once-daily digest (equity, closed P&L, win rate, n trades). Uses existing SMTP env vars; best-effort, 1 attempt, no secret echo.
- **FR-8**: Render always-on deployment: update `render.yaml` (healthcheck, env vars incl. `ATLAS_AUTH_DISABLED`, `ATLAS_AUTOPILOT_ENABLED`, `ATLAS_SMTP_*` sync:false, `ATLAS_KRAKEN_*` sync:false), ensure `/health` exists, ensure the container serves the built frontend + API.
- **FR-9**: Kraken live scaffold: a `broker/routing.py` decision that, only when `ATLAS_LIVE_ENABLED=1` AND `ATLAS_LIVE_BROKER=kraken` AND RiskGate approves, routes an order to `KrakenAdapter` (demo base URL by default). Otherwise everything routes to the paper engine. A `POST /elite/live/unlock` style endpoint exists but refuses to act unless all three flags are set; logs every gate.
- **FR-10**: Frontend: an "Autopilot" status strip (engine running? last cycle, next cycle, open demo positions, today's P&L), a Bot/Autopilot page (cycle log, trade ledger, performance table), and settings UI to tune caps.

## Non-Functional Requirements
- **NFR-1**: Fail-closed — a cycle that errors is logged and skipped, never reported as a fill; the loop self-heals on the next tick.
- **NFR-2**: No secret is ever logged or returned by any endpoint (SMTP password, Kraken key/secret masked like existing `_mask`).
- **NFR-3**: All measured numbers are real (track_record resolution against real candles); the UI shows sample sizes and confidence bands, never bare accuracy.
- **NFR-4**: Tests stay hermetic: pytest must point at a temp `ATLAS_DATA_DIR` so runs never recreate test accounts in `data/paper/paper.db`.
- **NFR-5**: Backward compatible — existing endpoints, pages, and the 1078-test suite keep passing.

## Constraints
- **Technical**: Windows dev box; Edit/Write cannot target `Downloads` directly — stage to workspace staging dir then `Copy-Item` back. Stray supervisor uvicorn may hold port 8000 (kill owner PID first). Proxy env `http://127.0.0.1:12334` with `NO_PROXY=127.0.0.1,localhost`.
- **Business**: Demo-only execution until user explicitly unlocks live; RiskGate authoritative.
- **Dependencies**: Render account linked (user done); SMTP credentials (user will provide when FR-7 lands); Kraken API key/secret (user will provide for FR-9).

## Assumptions
- The `demo` paper account is the bot's account.
- The existing `recommend()`/`size_position`/RiskGate chain is the safe execution path and is reused, not reimplemented.
- "Learning" means measured feedback + adaptive ranking, not online model retraining this phase.

## Acceptance Criteria

### AC-1: Autopilot runs continuously and trades demo autonomously
- **Type**: `rule`
- **Given**: the API is running with autopilot enabled
- **When**: two consecutive autopilot cycles elapse
- **Then**: the bot trade ledger shows cycle records, and at least one demo decision (open/close/hold) per cycle is recorded with live market data
- **Pass Condition**: `GET /autopilot/status` shows `running=true`, `cycles_run >= 2`, and `/autopilot/history` returns cycle rows with real timestamps and symbols
- **Evidence**: live API response + bot_runs DB rows

### AC-2: No trade bypasses RiskGate
- **Type**: `rule`
- **Given**: any autopilot-driven order
- **When**: the engine attempts execution
- **Then**: it goes through `run_demo_trade`-equivalent live read + sizing + RiskGate approval; a rejected RiskGate decision is recorded as a blocked trade, never silently filled
- **Pass Condition**: every row in the bot ledger with a fill has a corresponding RiskGate decision id; blocked attempts are present and non-fill
- **Evidence**: ledger schema includes risk_decision + a test asserting RiskGate rejection blocks the fill

### AC-3: Personalized trade feed respects the user profile
- **Type**: `rule`
- **Given**: a TraderProfile with markets=[crypto], instruments=[BTC/USD,ETH/USD]
- **When**: `GET /elite/recommendations?personalized=1`
- **Then**: the returned list contains only symbols whose asset_class ∈ profile markets and (if profile instruments non-empty) ∈ profile instruments
- **Pass Condition**: response filtered; a unit test injects a profile and asserts forex symbols are excluded
- **Evidence**: pytest + live curl

### AC-4: Learning is measured and visible
- **Type**: `rule`
- **Given**: ≥ N closed bot trades across symbols
- **When**: `GET /autopilot/performance`
- **Then**: it returns per-symbol sample size, win rate, expectancy, and equity delta, and the engine's next cycle skips/deprioritizes symbols with negative expectancy over N trades
- **Pass Condition**: performance table has sample sizes; an instrument with a synthetic losing history is deprioritized in the next scan
- **Evidence**: endpoint payload + adaptation test

### AC-5: Email alerts deliver without breaking trading
- **Type**: `rule`
- **Given**: SMTP env vars configured
- **When**: the bot fills a demo order
- **Then**: an email is attempted once; a dead SMTP still lets the fill succeed; password is never logged/returned
- **Pass Condition**: notifications status shows smtp configured; a test with a failing SMTP stub still records the fill
- **Evidence**: notifications test + masked status

### AC-6: Always-on Render deployment
- **Type**: `rule`
- **Given**: pushed to the linked GitHub repo
- **When**: Render builds and starts the service
- **Then**: `/health` returns 200, the frontend is served, and `/autopilot/status` reports running on the deployed URL (without the user's laptop on)
- **Pass Condition**: deployed URL responds; autopilot running remotely
- **Evidence**: deployed URL health + status response

### AC-7: Kraken live path is scaffolded but inert
- **Type**: `rule`
- **Given**: default deployment (no live flags)
- **When**: a trade is requested
- **Then**: it routes to the paper engine; no network call to Kraken occurs; flipping all three flags routes to Kraken demo base URL
- **Pass Condition**: a test asserts no Kraken HTTP call unless all flags set; routing decision logged
- **Evidence**: broker routing test

### AC-8: Hermetic test suite
- **Type**: `rule`
- **Given**: pytest run
- **When**: suite completes
- **Then**: zero new accounts appear in `data/paper/paper.db`; full suite passes (≥ 1078 prior tests + new ones)
- **Pass Condition**: conftest points ATLAS_DATA_DIR at tmp; `SELECT count(*) FROM accounts` unchanged before/after run
- **Evidence**: conftest diff + pytest summary

### AC-9: Bot safety caps are visible and tunable
- **Type**: `rubric`
- **Dimension**: Autopilot safety configurability
- **Scale**: 1-5
- **Anchors**: 1 = hardcoded untunable caps; 3 = env-var only caps; 5 = env defaults + persisted per-deployment settings editable from the UI with the daily drawdown kill-switch enforced and shown
- **Pass Threshold**: >= 4
- **Evidence**: settings store + UI controls + kill-switch enforced in engine

## Open Questions
- [ ] SMTP credentials (host/port/user/password/from/to) — needed before FR-7 can be verified end-to-end.
- [ ] Kraken demo API key/secret — needed to verify FR-9 routing.
- [ ] Render instance size — user must select always-on (non-free) instance for AC-6 to hold.
