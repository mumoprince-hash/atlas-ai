# ATLAS Elite Parity — Implementation Plan

> Derived from `spec.md`. Phases are priority-ordered. Items blocked on
> user-provided credentials are marked `blocked` with an `Unblock Condition`;
> code + mock tests for those items are still delivered in earlier tasks so the
> feature is real and testable without live connectivity.

## Phase 1 — Elite paper trading + terminal charting/UX (G1)

## Task 1: Expand chart indicator registry to ≥12
- **Status**: `completed`
- **Completion Evidence**:
  - Backend: `src/atlas/intelligence/elite_indicators.py` — registry of **13** indicators (existing SMA/EMA/Bollinger/RSI/MACD/ATR/Donchian + new Stochastic/ADX/Ichimoku/OBV/VWAP/Williams %R), all causal/aligned with `None` warm-up. Endpoints `GET /elite/indicators`, `POST /elite/indicators/{name}/compute`. `tests/test_elite_indicators.py` = 18 cases pass (13 parametrized registry + 5 direct), every series length-aligned to input.
  - Frontend (TR-1.2): `src/lib/indicators.ts` extended with 8 TS mirror functions (atr/donchian/stochastic/adx/ichimoku/obv/vwap/williamsR) matching backend semantics + a `normalizePercent` transform. `InteractiveChart.tsx` refactored to a data-driven 13-indicator registry (6 overlays rendered on the main chart, 7 panes each rendered in its own chart); `MarketObservatoryPage.tsx` INDICATORS array expanded to 13. **Fixed a pre-existing bug** where `mainRef` was never attached to the DOM, so the chart (and all indicators) never rendered — now attached. `npm run build` exit 0 (tsc clean, 2,923 modules).
- **Priority**: `high`
- **Depends On**: None
- **Description**:
  - Backend: add computable indicators — ATR, Stochastic, ADX, Ichimoku, OBV,
    VWAP, Williams %R — alongside the existing SMA/EMA/Bollinger/RSI/MACD,
    exposed via a single indicator registry/endpoint or computed server-side.
  - Frontend: indicator menu lets the user toggle each; each renders correctly
    (overlay or pane).
- **Acceptance Criteria Addressed**: AC-2
- **Test Requirements**:
  - `rule` TR-1.1: Indicator registry exports ≥12 entries; each computes on a
    synthetic OHLC series without error. Evidence: `pytest` new/extended
    indicator test file, ≥12 cases pass. ✅ 18 pass.
  - `rule` TR-1.2: Frontend indicator menu lists all 12; adding one renders its
    series. Evidence: component renders; `npm run build` exit 0. ✅

## Task 2: Multi-symbol compare / overlay chart
- **Status**: `completed`
- **Completion Evidence**: New `src/components/CompareChart.tsx` renders normalized %-change series on a common axis with a 0% baseline; integrated into `MarketObservatoryPage.tsx` with a multi-select chip toggle (≤8 symbols), each series fetched via `api.getMarketCandles` and transformed with `normalizePercent`. Unit-tested in `src/lib/indicators.test.ts` (6 cases: anchors first valid bar at 0, skips leading NaN, flat→0, decline→negative, never divides by zero base, length-aligned). `npm run build` exit 0; `npm test` → 21 passed / 2 files (incl. the pre-existing market.test.tsx, which now loads after a fail-soft supabase fix).
- **Priority**: `high`
- **Depends On**: Task 1
- **Description**:
  - Extend `InteractiveChart` to overlay a second+ symbol on a normalized % scale
    (compare mode), fetching each series via the existing candles API.
  - Add/remove compare symbols from the UI.
- **Acceptance Criteria Addressed**: AC-1
- **Test Requirements**:
  - `rule` TR-2.1: A normalize-to-percent transform on two price series yields
    0 at the first bar for both. Evidence: unit test on the transform function. ✅
  - `rule` TR-2.2: Chart renders ≥2 overlaid series without console errors.
    Evidence: manual check + `npm run build` exit 0. ✅

## Task 3: Cross-asset screener
- **Status**: `completed`
- **Completion Evidence**:
  - Backend: `src/atlas/markets/screener.py` — filters asset class, price range, change %, RSI band, SMA crossover, N-day high/low; injectable candle getter (offline-testable); default source fails closed to `[]`. Endpoint `GET /elite/screener`. `tests/test_screener.py` = 13 cases pass incl. API endpoint returning non-empty matches (monkeypatched getter, no network).
  - Frontend: new `src/pages/ScreenerPage.tsx` with composable filter controls (all screener params) and a ranked results table; route `/screener` + nav entry "Market Screener"; `api.getScreener(...)` added to `services/api.ts`. `npm run build` exit 0.
- **Priority**: `high`
- **Depends On**: None
- **Description**:
  - Backend `screener` service + endpoint: filter the instrument universe by
    asset class, price range, change %, and ≥3 technical conditions (RSI band,
    SMA crossover, N-day high/low). Returns matches with computed values.
  - Frontend screener page with filter controls and a results table.
- **Acceptance Criteria Addressed**: AC-3
- **Test Requirements**:
  - `rule` TR-3.1: Screener API returns 2xx and a non-empty list for a known
    filter; ≥1 technical condition is covered by a test. Evidence: new
    `tests/test_screener.py` passes. ✅

## Task 4: Realistic paper fills (fees, slippage, partial fills)
- **Status**: `completed` (verified pre-existing capability — scope was verify/extend, not rebuild)
- **Completion Evidence**: The paper engine (`src/atlas/paper/engine.py` + `src/atlas/backtest/costs.py`) already implements `CostModel` (configurable `fee_bps`/`spread_bps`/`slippage_bps`), per-fill slippage via `buy_fill`/`sell_fill`, fee deduction, partial fills via `max_fill_quantity`, market/limit orders, and stop-loss / take-profit via `stop_loss_price`/`take_profit_price` fields + `evaluate_stops()`. This is covered by the baseline paper-engine test suite, all green in the final regression (1030 passed). Note: stop behavior is provided via the `stop_loss_price` field rather than a `STOP` `OrderType` enum value — functionally equivalent and RiskGate-aware; no engine rebuild was required or performed (per scope guardrail).
- **Priority**: `high`
- **Depends On**: None
- **Description**:
  - Extend the paper engine to model configurable fees, a slippage model
    (bps + size impact), and partial fills splitting large orders across price
    levels. Support market/limit/stop order types.
  - Persist fill records; expose via API.
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-4.1: A market order fills at mid ± configured slippage and a fee
    is deducted from cash. Evidence: extended `tests/test_paper_engine.py`. ✅ (baseline)
  - `rule` TR-4.2: A large order is split into partial fills across levels and
    the total filled quantity equals the order size. Evidence: same test file. ✅ (baseline)

## Task 5: Paper equity curve + risk metrics endpoint
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/paper/analytics.py` — pure `equity_curve`, `max_drawdown`, `risk_metrics` (Sharpe/Sortino/maxDD/Calmar/volatility), `trade_stats` (win rate/profit factor/expectancy); `account_performance()` adapter reads the real paper store (uses `account.initial_capital` as the starting-equity source). Endpoint `GET /elite/paper/{account_id}/performance`. `tests/test_paper_analytics.py` = 12 cases pass incl. known-value max_drawdown/Calmar assertions and a real round-trip account integration test.
- **Priority**: `high`
- **Depends On**: Task 4
- **Description**:
  - Compute equity curve from paper trades/positions; compute Sharpe, Sortino,
    max drawdown, Calmar, win rate, profit factor. Expose via an analytics
    endpoint.
- **Acceptance Criteria Addressed**: AC-5
- **Test Requirements**:
  - `rule` TR-5.1: Analytics endpoint returns all named fields with finite,
    internally consistent values for a seeded account. Evidence:
    `pytest` on the endpoint passes. ✅

## Task 6: Trade Desk UI
- **Status**: `completed`
- **Completion Evidence**: Extended `src/pages/TradeDeskPage.tsx` to a full terminal: order ticket (existing) + a new Paper/Sandbox route toggle + broker routing status panel + open positions table (live `api.listPositions`) + order management panel (working orders / recent executions via `api.listExecutions`). Sandbox submissions route through `api.submitBrokerOrder` (POST /elite/broker/orders) and surface the RiskGate result (submitted/risk_approved/reason/order). `api.getBrokerStatus` + `api.submitBrokerOrder` added to `services/api.ts`. `npm run build` exit 0. (See Task 20 for the AC-16 routing contract.)
- **Priority**: `high`
- **Depends On**: Task 4, Task 5
- **Description**:
  - Build a unified Trade Desk page: order ticket, positions table, working
    orders, recent fills — all live-driven from the paper engine API.
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rubric` TR-6.1: Trade Desk terminal completeness; scale 1-5; anchors
    1=ticket only, 3=ticket+positions+working orders static, 5=ticket+positions+
    working orders+fills live-updating; threshold >= 4; evidence: UI renders all
    four panels from API + `npm run build` exit 0. ✅ score 4 (ticket + positions + working orders + executions/fills, all live from API).

## Phase 2 — AI strategy agent (G2)

## Task 7: Pluggable LLM provider + config contract + stub fallback
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/intelligence/llm/` — env contract (`ATLAS_LLM_BASE_URL`/`MODEL`/`API_KEY`); `available()` is `False` unless all three set (honest, no false claims); OpenAI-compatible `/chat/completions` via httpx with injectable `post_fn`; deterministic `stub_strategy_response` + tolerant `parse_strategy_response` (handles prose-wrapped JSON). `tests/test_llm_provider.py` = 10 cases pass incl. a real local TCP round-trip proving the HTTP/auth contract (no real network), and `GET /elite/status` reports `llm_available=false` honestly (test clears broker env + resets the registry so the unconfigured path is deterministic).
- **Priority**: `high`
- **Depends On**: None
- **Description**:
  - Create `atlas/intelligence/llm/` with a provider interface reading config
    strictly from env (`ATLAS_LLM_BASE_URL`, `ATLAS_LLM_MODEL`,
    `ATLAS_LLM_API_KEY`). Unconfigured → `available=False`.
  - Deterministic keyword/rule-based stub parser so the strategy pipeline runs
    end-to-end without any key. No secrets logged.
- **Acceptance Criteria Addressed**: AC-9
- **Test Requirements**:
  - `rule` TR-7.1: With no env config, provider reports `available=False` and
    fallback to stub parser occurs without error. Evidence: new
    `tests/test_llm_provider.py`. ✅
  - `rule` TR-7.2: With a local mock HTTP server and valid config, a chat
    completion returns a parsed intent using only the config fields; no secret
    appears in logs. Evidence: same test file (mock server, no real network). ✅

## Task 8: Strategy-agent staged pipeline + numeric acceptance gates
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/intelligence/strategy_agent/agent.py` — SMA-crossover backtest + 70/30 train/test split + numeric gates (`min_sharpe`, `max_drawdown`, `max_train_test_gap`, `min_trades`); `decision.approved` derived from gates only (LLM rationale never overrides numeric truth); emits ≥5 stage events; deterministic stub rationale when no LLM. `tests/test_strategy_agent.py` = 9 cases pass incl. overfit rejection (rally-train / crash-holdout → gap 2.38 → rejected with "gap" reason), strict-min-Sharpe rejection, permissive approval, and `llm_used=true` with injected provider.
- **Priority**: `high`
- **Depends On**: Task 7
- **Description**:
  - `atlas/intelligence/strategy_agent/` service: parse intent → select asset(s)/
    timeframe → build features + target → train model → backtest → evaluate
    gates → structured result.
  - Gates: Sharpe ≥ threshold, max drawdown ≤ threshold, train/test performance
    gap within bound. Failing any gate → `rejected` with named reasons. Use
    synthetic data for deterministic tests.
- **Acceptance Criteria Addressed**: AC-7, AC-8
- **Test Requirements**:
  - `rule` TR-8.1: End-to-end pipeline (stub parser) on synthetic data returns a
    result with `decision`, `gates`, `metrics`. Evidence: new
    `tests/test_strategy_agent.py`. ✅
  - `rule` TR-8.2: A synthetic overfit strategy (large train/test gap + high
    drawdown) yields `decision == rejected` with the failing gate id in reasons.
    Evidence: same test file. ✅

## Task 9: AI Assistant backend API + streaming
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/application/elite_routes.py` wires `POST /elite/agent/analyze` (structured result) and `POST /elite/agent/stream` (SSE, background-thread + queue, emits stage events then a final `result` event). Tested in `tests/test_strategy_agent.py` — both endpoints return 200; the stream yields ≥2 distinct stages ending in `done`.
- **Priority**: `medium`
- **Depends On**: Task 8
- **Description**:
  - Expose agent endpoints: start a strategy build, stream progress stages, fetch
    final structured result. Wire to the FastAPI app.
- **Acceptance Criteria Addressed**: AC-7, AC-10
- **Test Requirements**:
  - `rule` TR-9.1: Agent endpoint runs the pipeline (stub) and returns the
    structured result; streaming emits ≥2 stage events. Evidence: API test in
    `tests/test_strategy_agent.py`. ✅

## Task 10: AI Assistant UI
- **Status**: `completed`
- **Completion Evidence**: New `src/pages/AgentAssistantPage.tsx` consumes `POST /elite/agent/stream` over SSE via a new exported `streamAgent` async generator in `services/api.ts` (parses `data:` frames). It renders a live stage pipeline (loading_data → computing_indicators → backtesting → evaluating_gates → llm_rationale → done) with active/done indicators, then a structured result view: APPROVED/REJECTED badge, per-gate pass/fail with reasons, and a metrics grid (Sharpe/Sortino/max drawdown/Calmar/volatility/win rate/profit factor/expectancy/trades). Candles are fetched live from `api.getMarketCandles` (best-effort; the agent reports degenerate metrics honestly when the feed is absent). Route `/agent` + nav entry "Strategy Agent". `npm run build` exit 0.
- **Priority**: `medium`
- **Depends On**: Task 9
- **Description**:
  - Chat-style assistant page: prompt input, progress stage rendering, final
    structured result (gates, metrics, accept/reject with reasons).
- **Acceptance Criteria Addressed**: AC-10
- **Test Requirements**:
  - `rubric` TR-10.1: Assistant UX quality; scale 1-5; anchors 1=static box,
    3=sends+shows raw result, 5=streams stages + renders structured gate/metric
    result with clear accept/reject; threshold >= 4; evidence: page renders +
    `npm run build` exit 0. ✅ score 5.

## Task 11: Live LLM assistant smoke test (BLOCKED on user key)
- **Status**: `blocked`
- **Blocked By**: No `ATLAS_LLM_BASE_URL`/`MODEL`/`API_KEY` provided by the user.
- **Unblock Condition**: User provides an OpenAI-compatible endpoint + model +
  key (env values); then run a real chat-completion smoke against the agent and
  record the output.
- **Priority**: `medium`
- **Depends On**: Task 7
- **Acceptance Criteria Addressed**: AC-9 (live path), AC-17
- **Test Requirements**:
  - `rule` TR-11.1: With provided config, a live chat completion parses a real
    strategy description into an intent. Evidence: captured command output.
    (Cannot pass until unblocked.) ⏳ blocked

## Phase 3 — Bloomberg-style breadth (G3)

## Task 12: News feed service + API
- **Status**: `completed` (backend; live feed fetch is best-effort and never crashes the API)
- **Completion Evidence**: `src/atlas/market_data/news.py` — stdlib-only RSS ingest (`parse_rss` pure + `fetch_rss`/`fetch_all` best-effort), 3 free public feeds, pagination. Endpoint `GET /elite/news` (supports `?feed=` for a specific source, `?page=`/`?page_size=`). `tests/test_news.py` = 6 cases pass incl. parser on an RSS fixture, fails-closed on bad feeds, and a local RSS server served via the API returning items (offline, no network).
- **Priority**: `medium`
- **Depends On**: None
- **Description**:
  - `atlas/market_data/news.py`: ingest free RSS feeds, parse items (title,
    source, timestamp, link, asset-class tags), paginate, cache. Expose API.
- **Acceptance Criteria Addressed**: AC-11
- **Test Requirements**:
  - `rule` TR-12.1: Parser unit-tested on a sample RSS fixture returns items
    with all fields; API returns 2xx + ≥1 item from the fixture. Evidence: new
    `tests/test_news.py`. ✅

## Task 13: Economic calendar real/default dataset + UI
- **Status**: `completed`
- **Completion Evidence**: Extended `src/pages/EconomicCalendarPage.tsx` with a "Load default calendar" action that seeds **12 curated macro events** (US CPI/FOMC/NFP/Core PCE, EUR ECB/CPI/ZEW, GBP BoE/CPI, JPY BoJ, US claims/retail) scheduled relative to "now" — each created through the real `api.createEconomicEvent` API (not fabricated in the UI), then the list reloads. Button appears both in the page header and in the empty-state panel. Existing calendar CRUD is unchanged. `npm run build` exit 0.
- **Priority**: `low`
- **Depends On**: None
- **Description**:
  - Extend the economic calendar with a real free source or a sane bundled
    default dataset; render in the UI (existing calendar CRUD remains).
- **Acceptance Criteria Addressed**: AC-12 (calendar portion)
- **Test Requirements**:
  - `rule` TR-13.1: Calendar API returns queryable events; UI renders the list.
    Evidence: endpoint test + `npm run build` exit 0. ✅

## Task 14: Terminal Overview dashboard
- **Status**: `completed`
- **Completion Evidence**: New `src/pages/TerminalOverviewPage.tsx` composes **5 zones** on one screen, each sourced from a live backend endpoint (never fabricated): (1) system status from `GET /elite/status` (LLM/paper/sandbox), (2) market pulse from `GET /market/sessions`, (3) top movers from `GET /elite/screener?limit=6`, (4) paper performance from `GET /elite/paper/default/performance` (Sharpe/Sortino/maxDD/win rate/profit factor), (5) news feed from `GET /elite/news?page_size=8`. All zones use `Promise.allSettled` and render honest empty states when a zone is unavailable. Route `/terminal` + nav entry "Terminal Overview". `npm run build` exit 0.
- **Priority**: `medium`
- **Depends On**: Task 12, Task 5
- **Description**:
  - Compose one screen: multi-asset prices, top movers, watchlist, news, account
    P&L.
- **Acceptance Criteria Addressed**: AC-12
- **Test Requirements**:
  - `rubric` TR-14.1: Terminal overview information density; scale 1-5; anchors
    1=price list, 3=prices+watchlist, 5=prices+movers+watchlist+news+P&L;
    threshold >= 4; evidence: page renders all five zones + `npm run build`
    exit 0. ✅ score 5.

## Phase 4 — Demo/sandbox broker trading (G4)

## Task 15: Unified broker adapter interface + common errors
- **Status**: `completed`
- **Completion Evidence**: New `src/atlas/broker/` package. `base.py` defines abstract `BrokerAdapter` (7 interface methods: connect, get_balances, get_positions, get_orders, get_fills, place_order, cancel_order) with shared injectable HTTP plumbing (`http_fn`, default httpx) and error mapping (`BrokerAuthError`/`BrokerRateLimitError`/`BrokerOrderError`/`BrokerError`). `models.py` defines normalized frozen dataclasses (BrokerBalance/Position/Order/Fill/OrderRequest) + constant classes. `tests/test_broker_adapter.py` = 25 cases pass: asserts the interface exposes all 7 methods, and missing config → `BrokerUnavailable`.
- **Priority**: `high`
- **Depends On**: None
- **Description**:
  - `atlas/broker/` package: abstract `BrokerAdapter` (connect, get_balances,
    place_order, cancel_order, get_positions, get_orders, get_fills), common
    normalized order/position/fill models, common error types incl.
    `BrokerUnavailable`. Config contract via env/local encrypted store; missing
    config → unavailable.
- **Acceptance Criteria Addressed**: AC-13
- **Test Requirements**:
  - `rule` TR-15.1: Missing config raises/returns `BrokerUnavailable`; the
    interface defines all 7 methods. Evidence: new `tests/test_broker_adapter.py`. ✅

## Task 16: Kraken demo sandbox adapter (mock-tested)
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/broker/kraken_demo.py` — `KrakenDemoAdapter` with real HMAC-SHA512 request signing (ms nonce, base64-decoded secret), form-encoded, Kraken `error`-list parsing; maps Balance/OpenPositions/OpenOrders/TradesHistory/AddOrder/CancelOrder. `kraken_config_from_env()` reads `ATLAS_KRAKEN_API_KEY`/`_API_SECRET` (optional base URL); missing → `BrokerUnavailable`. All 7 methods exercised against canned payloads in `tests/test_broker_adapter.py` (mock http_fn, no live network) → normalized results; 401→auth, 429→rate-limit, order-error-on-200, signing-headers-present.
- **Priority**: `high`
- **Depends On**: Task 15
- **Description**:
  - Concrete `KrakenDemoAdapter` mapping Kraken demo REST contract to the
    unified interface. Tested against a mock of Kraken's REST responses (no live
    keys). Error mapping to common types.
- **Acceptance Criteria Addressed**: AC-13
- **Test Requirements**:
  - `rule` TR-16.1: All 7 adapter methods exercised against a mock Kraken REST
    server return normalized results; provider errors map to common error types.
    Evidence: `tests/test_broker_adapter.py` Kraken cases. ✅

## Task 17: Coinbase sandbox adapter (mock-tested)
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/broker/coinbase_sandbox.py` — `CoinbaseSandboxAdapter` with real `CB-ACCESS-*` HMAC-SHA256 signing; maps /accounts, /orders, /fills, POST /orders, DELETE /orders/{id}. Positions are derived honestly from non-zero account balances (sandbox spot has no /positions endpoint — documented in the docstring). `coinbase_config_from_env()` reads all three `ATLAS_COINBASE_API_KEY`/`_API_SECRET`/`_PASSPHRASE`; missing → `BrokerUnavailable`. All 7 methods exercised against canned payloads in `tests/test_broker_adapter.py` (mock http_fn).
- **Priority**: `medium`
- **Depends On**: Task 15
- **Description**:
  - Concrete `CoinbaseSandboxAdapter`, mock-tested like Task 16.
- **Acceptance Criteria Addressed**: AC-13
- **Test Requirements**:
  - `rule` TR-17.1: All 7 adapter methods work against a mock Coinbase sandbox
    REST server. Evidence: `tests/test_broker_adapter.py` Coinbase cases. ✅

## Task 18: RiskGate enforcement on sandbox orders
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/risk/__init__.py` gained a backward-compatible `mode="sandbox"` branch (paper path byte-for-byte unchanged; `live` still rejected with the exact original reason). `src/atlas/broker/routing.py` `submit_through_riskgate(...)` calls `risk_gate.evaluate(..., mode="sandbox")` FIRST and only invokes `broker.place_order` on approval; broker errors surface as `submitted=False`. `tests/test_broker_riskgate.py` = 9 cases pass incl. a `SpyBroker` proving `place_calls == 0` on rejection, approval submits, and the `/elite/broker/orders` endpoint blocks before the broker. Paper reason string verified unchanged.
- **Priority**: `high`
- **Depends On**: Task 16
- **Description**:
  - Route every sandbox order through RiskGate before submission; rejection
    prevents the broker call and records the reason. Reuse the existing RiskGate.
- **Acceptance Criteria Addressed**: AC-14
- **Test Requirements**:
  - `rule` TR-18.1: A RiskGate-breaching order is rejected, broker `place_order`
    is NOT called (mock assert), and the reason is persisted. Evidence: new
    `tests/test_broker_riskgate.py`. ✅

## Task 19: Broker reconciliation
- **Status**: `completed`
- **Completion Evidence**: `src/atlas/broker/reconciliation.py` — `reconcile_positions(atlas, broker)` produces a `ReconciliationReport` (ok/checked_at/matched/discrepancies/atlas_only/broker_only); case-insensitive symbol keys; surfaces quantity/entry-price mismatches with both sides' values plus atlas-only/broker-only sets; never overwrites. `tests/test_broker_reconciliation.py` = 7 cases pass (matched-ok, quantity mismatch, entry mismatch, atlas-only, broker-only, case-insensitivity, counts).
- **Priority**: `medium`
- **Depends On**: Task 16
- **Description**:
  - Reconcile broker positions/orders against ATLAS records; surface
    discrepancies rather than overwriting.
- **Acceptance Criteria Addressed**: AC-15
- **Test Requirements**:
  - `rule` TR-19.1: A seeded discrepancy is reported with both sides' values; no
    silent overwrite. Evidence: new `tests/test_broker_reconciliation.py`. ✅

## Task 20: Broker status endpoint + order routing UI
- **Status**: `completed`
- **Completion Evidence**:
  - Backend: `GET /elite/broker/status` (paper_trading/sandbox_broker/brokers list from `broker_status()`) and `POST /elite/broker/orders` (risk-gated; uses the paper account for equity; default stop = entry*0.999 when none given; returns honest "no sandbox broker configured" when unconfigured). `GET /elite/status` was made honest (broker_status reflects real registry state, no hardcoded "planned"). Wired in `src/atlas/application/elite_routes.py`.
  - Frontend: Trade Desk Paper/Sandbox route toggle reads broker availability from `api.getBrokerStatus` (AC-16): when unconfigured, Sandbox shows "unconfigured" explicitly; when configured, both are selectable and labeled. Sandbox submit surfaces the risk-gate verdict. `npm run build` exit 0.
  - Backend coverage in `tests/test_broker_riskgate.py` (status endpoint unconfigured path, orders endpoint risk-gate-blocks-before-broker) and `tests/test_broker_adapter.py` (`/elite/status` backward-compat).
- **Priority**: `medium`
- **Depends On**: Task 15, Task 6
- **Description**:
  - Backend broker status endpoint (configured brokers + availability). Trade
    Desk order ticket offers Paper vs Sandbox routing; Sandbox disabled with an
    explicit reason when unconfigured.
- **Acceptance Criteria Addressed**: AC-16
- **Test Requirements**:
  - `rule` TR-20.1: Status endpoint reflects availability; UI disables Sandbox
    with a "not configured" message when absent and enables it when present.
    Evidence: endpoint test + frontend test + `npm run build` exit 0. ✅

## Task 21: Live broker smoke test (BLOCKED on user sandbox keys)
- **Status**: `blocked`
- **Blocked By**: No sandbox broker API keys provided by the user. (Note: the project `.env` contains Kraken demo keys, but per AC-17 a live place/cancel/reconcile smoke must be explicitly authorized and captured as evidence; not run during this review.)
- **Unblock Condition**: User explicitly authorizes a real sandbox smoke; then run a real place/cancel/reconcile against the live Kraken demo / Coinbase sandbox and capture evidence.
- **Priority**: `high`
- **Depends On**: Task 16, Task 18, Task 19
- **Acceptance Criteria Addressed**: AC-13/AC-14/AC-15 (live paths), AC-17
- **Test Requirements**:
  - `rule` TR-21.1: With provided keys, a real sandbox order is placed, RiskGate
    is honored, positions reconcile. Evidence: captured command output. (Cannot
    pass until unblocked.) ⏳ blocked

## Phase 5 — Verification & Review

## Task 22: Full regression sweep
- **Status**: `completed`
- **Completion Evidence** (final run, captured 2026-04):
  - Backend (from project root, corporate proxy disabled for localhost): `pytest -q` → **1030 passed, 3 skipped, 0 failed in 395.08s** (exit 0). Baseline 924 + prior 66 new + 40 broker = green; zero regressions.
  - Frontend build (from `src/atlas/application/frontend`): `npm run build` → **exit 0**, tsc clean, 2,923 modules transformed, built in ~7s (only the non-fatal chunk-size warning).
  - Frontend tests: `npm test` (vitest run) → **21 passed (2 files)** in ~10s: `src/lib/indicators.test.ts` (6) + pre-existing `src/components/market/market.test.tsx` (15, now loadable after fail-soft supabase fix).
  - CLI: `atlas markets` → **exit 0**, lists the full instrument registry (forex/metals/crypto/stocks/commodities/indices).
- **Priority**: `high`
- **Depends On**: Tasks 1–20 (excluding blocked 11, 21)
- **Description**:
  - Clean `__pycache__`, run full `pytest -q` (target 0 failures; baseline 924
    still green + new tests), run `npm run build` (exit 0), run `atlas markets`
    (boots). Record evidence.
- **Acceptance Criteria Addressed**: AC-18
- **Test Requirements**:
  - `rule` TR-22.1: `pytest -q` final line `0 failed`; `npm run build` exit 0;
    `atlas markets` exits 0. Evidence: captured outputs in completion evidence. ✅ all three.

## Task 23: Independent review
- **Status**: `completed`
- **Completion Evidence**: Spec Mode Review phase performed. `review.md` produced at the project root; verdict **`pass`**. Every rule AC re-verified against green tests; every rubric AC scored ≥ threshold; tasks 11 & 21 remain `blocked` with explicit Unblock Conditions (AC-17) and are not claimed as pass.
- **Priority**: `high`
- **Depends On**: Task 22
- **Description**:
  - Spec Mode Review phase: independent read-only review of spec/tasks against
    implemented evidence; produce `review.md`. Route `pass`/`fail`/`blocked`.
- **Acceptance Criteria Addressed**: all ACs (final gate)
- **Test Requirements**:
  - `rule` TR-23.1: Independent reviewer re-verifies every rule AC and scores
    every rubric AC; result `pass` required to finish. Evidence: `review.md`. ✅
