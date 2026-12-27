# ATLAS Autonomous Trading Bot — Implementation Plan

## Task 1: Hermetic test data dir (stop test-polluting paper.db)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: None
- **Description**:
  - Point `tests/conftest.py` at a temp `ATLAS_DATA_DIR` for every test run so pytest-generated accounts stop inflating `data/paper/paper.db`. Verify account count unchanged before/after a full run.
- **Acceptance Criteria Addressed**: AC-8
- **Test Requirements**:
  - `rule` TR-1.1: After a full pytest run, the number of rows in the accounts table under `data/paper/paper.db` equals the count before the run (evidence: sqlite SELECT before/after).

## Task 2: Autopilot engine core (`application/autopilot.py`)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 1
- **Description**:
  - Build the background loop: mark positions → scan → manage exits → open new demo trades via the shared safe path (reuse `run_demo_trade` logic). Enforce per-instrument cap, max concurrent positions, daily drawdown kill-switch, conviction threshold. ON by default in deployment; OFF under pytest. Lifecycle hooks in `api.py` lifespan.
- **Acceptance Criteria Addressed**: AC-1, AC-2
- **Test Requirements**:
  - `rule` TR-2.1: Two consecutive cycles produce cycle rows in the bot ledger with real symbols (evidence: history endpoint rows).
  - `rule` TR-2.2: A RiskGate-rejected decision is recorded as blocked and never filled (evidence: ledger row has risk_decision + no fill id).
  - `rule` TR-2.3: Daily drawdown kill-switch halts new entries once demo equity drops 3% from session peak (evidence: engine status reports kill_active).

## Task 3: Bot trade ledger + history/performance endpoints
- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 2
- **Description**:
  - Durable store for cycle decisions and fills with resolution. `GET /autopilot/history`, `GET /autopilot/performance` (per-symbol sample size, win rate, expectancy, equity delta). Reuse `mark_open_positions` to resolve.
- **Acceptance Criteria Addressed**: AC-1, AC-4
- **Test Requirements**:
  - `rule` TR-3.1: `/autopilot/performance` returns per-symbol rows with sample_size ≥ 0, win_rate, expectancy (evidence: payload assertion).

## Task 4: Adaptive learning (deprioritize losing instruments)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 3
- **Description**:
  - Engine reads its own closed-trade performance; symbols with ≥ N trades and negative expectancy are deprioritized/skipped in subsequent scans. Expose `adaptive_bias` per symbol. Do NOT enforce MTF confluence.
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-4.1: An instrument with a synthetic losing history (≥ N trades, negative expectancy) is excluded from the next autopilot scan (evidence: scan result omits it / bias flag).

## Task 5: Personalized recommendations filtered by TraderProfile
- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 2
- **Description**:
  - `GET /elite/recommendations?personalized=1` filters by caller's TraderProfile markets/instruments/timeframes. Bot cycle prefers profile-supported symbols. Sensible default when no profile.
- **Acceptance Criteria Addressed**: AC-3
- **Test Requirements**:
  - `rule` TR-5.1: A profile with markets=[crypto] excludes forex symbols from the personalized feed (evidence: unit test asserting response contains no EUR/USD).

## Task 6: Email (SMTP) alerts + daily digest
- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 2
- **Description**:
  - Wire autonomous fills and exits to the existing SMTP channel; add a once-daily digest (equity, closed P&L, win rate, n trades). Best-effort, 1 attempt, masked secrets.
- **Acceptance Criteria Addressed**: AC-5
- **Test Requirements**:
  - `rule` TR-6.1: A failing SMTP stub still lets the demo fill succeed (evidence: fill recorded despite send error).
  - `rule` TR-6.2: `notifications.status()` masks the SMTP password (evidence: detail string shows length only).

## Task 7: Autopilot safety settings store + UI tuning
- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 2
- **Description**:
  - Persisted settings (scan interval, conviction threshold, per-instrument cap, max concurrent, risk %, daily drawdown %) with env defaults. Expose via settings endpoint + frontend controls.
- **Acceptance Criteria Addressed**: AC-9
- **Test Requirements**:
  - `rubric` TR-7.1: Safety configurability — scale 1-5; anchors 1 hardcoded / 3 env-only / 5 env defaults + editable UI + kill-switch shown; threshold ≥ 4 (evidence: settings page controls + kill-switch status visible).

## Task 8: Frontend Autopilot pages
- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 3, Task 5, Task 7
- **Description**:
  - Autopilot status strip (running, last/next cycle, open demo positions, today's P&L), Bot page (cycle log, trade ledger, performance table), "My Trade Plan" personalized feed.
- **Acceptance Criteria Addressed**: AC-3, AC-4, AC-9
- **Test Requirements**:
  - `rule` TR-8.1: Frontend builds (`npm run build`) and the Autopilot page renders status + performance rows (evidence: browser check / build output).

## Task 9: Kraken live-trading scaffold (inert until flags)
- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 2
- **Description**:
  - Route decision in `broker/routing.py`: paper by default; Kraken demo only when `ATLAS_LIVE_ENABLED=1` AND `ATLAS_LIVE_BROKER=kraken` AND RiskGate approves. No real orders otherwise. Log every gate decision.
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-9.1: With no live flags, no Kraken HTTP call is made; setting all three routes to the Kraken demo base URL (evidence: routing test asserting adapter call count).

## Task 10: Render always-on deployment config
- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 2, Task 6
- **Description**:
  - Update `render.yaml` (healthcheck, env vars `ATLAS_AUTH_DISABLED`, `ATLAS_AUTOPILOT_ENABLED`, `ATLAS_SMTP_*`, `ATLAS_KRAKEN_*` sync:false). Ensure `/health` exists and container serves built frontend + API. Confirm deployed URL returns health + autopilot running.
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-10.1: Deployed URL `/health` returns 200 and `/autopilot/status` reports running (evidence: live curl against the Render URL).

## Task 11: Full verification + independent review
- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 1-10
- **Description**:
  - Run full pytest, `npm run build`/vitest, live browser check, then independent review pass.
- **Acceptance Criteria Addressed**: all
- **Test Requirements**:
  - `rule` TR-11.1: Full pytest suite passes (≥ 1078 prior + new) with no new accounts in paper.db (evidence: pytest summary + account count unchanged).
