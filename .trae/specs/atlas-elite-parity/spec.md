# ATLAS Elite Parity — Product Requirements Document

## Overview
- **Summary**: Elevate ATLAS from a capable paper-trading research engine into a
  top-calibre, professional multi-asset trading intelligence platform — matching
  **TradingView** charting/terminal UX, **QuantiX** AI strategy-agent building,
  **Bloomberg** market breadth, and a **broker terminal's** execution surface —
  while keeping RiskGate authoritative and never claiming a live integration
  exists without a verified config contract and evidence.
- **Purpose**: Make ATLAS genuinely competitive with the best tools in its class
  on free data feeds, without compromising the safety architecture (paper +
  sandbox/testnet only this round; no real money).
- **Target Users**: Retail-to-professional traders, quants, and researchers who
  want institutional-grade analysis, AI-assisted strategy construction, and a
  unified execution terminal.

## Goals
- **G1 — Elite paper trading + terminal charting/UX (TradingView parity):**
  deepen interactive charting, add a cross-asset screener, and make the paper
  simulation realistic (slippage, fees, partial fills, equity curve, risk
  analytics) so it feels like a real terminal.
- **G2 — AI strategy agent (QuantiX parity):** let a user describe a strategy in
  natural language; an agent graph designs features/targets, trains a model,
  backtests it, and applies numeric acceptance gates (Sharpe, drawdown,
  train/test generalization gap) — refusing to ship strategies that don't
  generalize. Assistant is **pluggable**: works with any OpenAI-compatible LLM
  key; degrades to a deterministic stub when no key is present.
- **G3 — Bloomberg-style breadth:** add a news feed, strengthen the economic
  calendar, and ship a unified multi-asset "terminal" overview dashboard.
- **G4 — Demo/sandbox broker trading terminal:** build a unified broker adapter
  framework and wire at least one sandbox/testnet broker (Kraken demo, Coinbase
  sandbox, or both) for real order submission, position sync, and reconciliation
  — with RiskGate enforced on every live order path. **Live verification is
  gated on user-provided sandbox API keys**; until then the adapter is built and
  tested against mocks and the provider's public contract.

## Non-Goals
- Real-money live trading this round (paper + sandbox/testnet only).
- Premium / paid data feeds (free providers only: Yahoo, Coinbase, Kraken,
  Frankfurter).
- Native mobile apps (web only).
- Public multi-tenant SaaS hardening (auth remains opt-in; no Postgres/RLS
  migrations this round — tracked separately).
- Claiming a broker or LLM is "connected" without a verified config contract and
  observable evidence (per project safety rules).
- Re-training or validating that any model is profitable (implementation ≠
  profitable strategy).

## Background & Context
- Repository: `C:\Users\afrit\Downloads\atlas_ai_starter` (package
  `atlas-ai-trader` 0.1.0, Python 3.11+, FastAPI backend, React 19/TS/Vite
  frontend).
- Baseline audit (2026-12-17, `ATLAS_REPOSITORY_AUDIT.md`): 924 tests pass, 0
  failures; full backend intelligence + paper-trading foundation is real and
  tested. Frontend builds clean.
- Already present: `lightweight-charts` with SMA/EMA/Bollinger/RSI/MACD, persisted
  drawing tools, watchlist, 58 FastAPI endpoints, XGBoost/LightGBM/PyTorch ML
  stack, calibration, drift detection, walk-forward validation, paper engine,
  prediction ledger, RiskGate, Supabase-auth plumbing (opt-in).
- Absent today: no external LLM calls; no unified broker adapter; no cross-asset
  screener; no news feed; paper simulation lacks realistic fill/fee/slippage
  modeling; no order-ticket/DOM UI; auth collapses to a single `default` tenant
  locally by design.
- Safety invariant (from `paper/engine.py` and project rules): no live
  broker/exchange connectivity, no real-money transfers, no model-to-broker
  direct execution; **RiskGate remains authoritative over every order path**,
  paper or sandbox.

## Functional Requirements

### Pillar G1 — Elite paper trading + terminal charting/UX
- **FR-1**: Chart supports multiple symbol overlays and a compare mode
  (normalized % scale) on one chart.
- **FR-2**: Chart exposes at least 12 built-in indicators, switchable via UI,
  including the existing 5 plus ATR, Stochastic, ADX, Ichimoku, OBV, VWAP,
  Williams %R.
- **FR-3**: A cross-asset **screener** filters the instrument universe by asset
  class, price range, change %, and at least 3 technical conditions (e.g. RSI
  band, SMA crossover, above/below N-day high) and returns results via API + UI.
- **FR-4**: Paper engine models **realistic fills**: configurable fee schedule,
  slippage model (bps + impact), partial fills, and supports market/limit/stop
  order types.
- **FR-5**: Paper account reports an **equity curve** and standard risk metrics
  (Sharpe, Sortino, max drawdown, Calmar, win rate, profit factor) computed from
  closed trades.
- **FR-6**: A unified **Trade Desk** UI with an order ticket, positions table,
  working orders, and recent fills, all driven by the paper engine API.

### Pillar G2 — AI strategy agent
- **FR-7**: A backend **strategy-agent service** accepts a natural-language
  strategy description and runs a staged pipeline: parse intent → select
  asset(s)/timeframe → build features + target → train model → backtest → apply
  numeric acceptance gates → return a structured result (accepted or rejected
  with reasons).
- **FR-8**: Acceptance gates enforce at minimum: Sharpe ≥ threshold, max
  drawdown ≤ threshold, and train/test performance gap within a bound
  (generalization check). A strategy failing any gate is **not** promoted.
- **FR-9**: An **LLM provider interface** (OpenAI-compatible chat completions) is
  the default intent parser; it reads config strictly from env
  (`ATLAS_LLM_BASE_URL`, `ATLAS_LLM_MODEL`, `ATLAS_LLM_API_KEY`). When unconfigured,
  a deterministic keyword/rule-based stub parser takes over so the pipeline still
  runs end-to-end.
- **FR-10**: A chat-style **AI Assistant UI** sends the user's prompt to the
  agent, streams progress, and renders the final structured result (gates,
  metrics, accept/reject).

### Pillar G3 — Bloomberg-style breadth
- **FR-11**: A **news feed** service ingests market news (free RSS / public
  source) and exposes a paginated API + UI panel, filterable by asset class.
- **FR-12**: Economic calendar is queryable and rendered in the UI (existing
  calendar CRUD is extended with a real data source or a sane default dataset).
- **FR-13**: A **Terminal Overview** dashboard aggregates multi-asset prices,
  top movers, watchlist, news, and account P&L on one screen.

### Pillar G4 — Demo/sandbox broker trading
- **FR-14**: A **unified broker adapter** interface (abstract base) with methods
  for connect, get_balances, place_order, cancel_order, get_positions,
  get_orders, get_fills — plus at least one concrete sandbox implementation
  (Kraken demo and/or Coinbase sandbox).
- **FR-15**: Credentials are loaded only from a config contract (env / encrypted
  local store), never logged, never committed. A missing config degrades the
  broker to "unavailable" rather than crashing.
- **FR-16**: Every **sandbox order** passes through RiskGate before submission;
  RiskGate rejection prevents submission and records the reason.
- **FR-17**: Broker positions/orders are **reconciled** against ATLAS records and
  discrepancies are reported (not silently overwritten).
- **FR-18**: The Trade Desk UI supports routing an order to **Paper** or **Sandbox
  broker** (when configured), with clear labeling.

## Non-Functional Requirements
- **NFR-1 (Green suite)**: After implementation, `pytest -q` reports 0 failures
  (skips limited to `live`-marked provider tests).
- **NFR-2 (Clean frontend build)**: `npm run build` in the frontend exits 0.
- **NFR-3 (Backend boots)**: `atlas markets` runs and the FastAPI app imports
  without error.
- **NFR-4 (Graceful degradation)**: Any unconfigured external integration (LLM,
  broker) degrades to a stub/unavailable state with a clear message — no
  crashes, no fabricated "connected" claims.
- **NFR-5 (Secret hygiene)**: No API keys, secrets, or credentials are logged,
  printed, or committed to the repo.
- **NFR-6 (Backward compatible)**: Existing 58 endpoints and CLI commands keep
  working; new functionality is additive.

## Constraints
- **Technical**: Python 3.11+, FastAPI, React 19 + TypeScript + Vite,
  lightweight-charts; free data providers only; RiskGate authoritative over all
  order paths.
- **Business**: Paper + sandbox/testnet only this round; no real-money paths.
- **Dependencies (block live verification only — code + mocks buildable now)**:
  - Broker sandbox API keys (user-provided) for G4 live smoke tests.
  - LLM API key (user-provided, OpenAI-compatible) for G2 live assistant smoke;
    otherwise the deterministic stub is authoritative.

## Assumptions
- Kraken demo/testnet and Coinbase sandbox expose REST (+ WS) APIs usable with
  sandbox credentials and compatible with `httpx`.
- An OpenAI-compatible `/chat/completions` endpoint is an acceptable LLM
  contract; the base URL + model are env-configurable so any provider works.
- Free news RSS feeds are available without keys for FR-11.

## Acceptance Criteria

### AC-1: Multi-symbol compare chart
- **Type**: `rule`
- **Given**: the chart page is open with a symbol loaded
- **When**: a user adds a second symbol in compare mode
- **Then**: both series render on one chart on a normalized % scale and update
  via the existing data path
- **Pass Condition**: UI shows ≥2 overlaid series; a test asserts the overlay
  data transform produces normalized values
- **Evidence**: frontend component test + manual screenshot; `npm run build` exit 0

### AC-2: ≥12 chart indicators available
- **Type**: `rule`
- **Given**: the chart indicator menu
- **When**: inspected
- **Then**: at least 12 indicators are selectable and computable (SMA, EMA,
  Bollinger, RSI, MACD, ATR, Stochastic, ADX, Ichimoku, OBV, VWAP, Williams %R)
- **Pass Condition**: indicator registry exports ≥12 entries; each has a unit
  test on a synthetic OHLC series
- **Evidence**: `pytest tests/test_indicators.py` (or new) passes ≥12 cases

### AC-3: Cross-asset screener
- **Type**: `rule`
- **Given**: the instrument universe is loaded
- **When**: the screener API is called with filters (asset class, RSI band, SMA
  crossover)
- **Then**: it returns matching instruments with computed values
- **Pass Condition**: API returns 2xx and a non-empty list for a known filter; a
  test covers ≥1 technical condition
- **Evidence**: new `tests/test_screener.py` passes

### AC-4: Realistic paper fills
- **Type**: `rule`
- **Given**: a paper account with a fee + slippage config
- **When**: a market order is submitted into a moving market
- **Then**: the fill price differs from the mid by the configured slippage, a fee
  is deducted, and the engine supports partial fills for large sizes
- **Pass Condition**: tests assert slippage applied, fee deducted, and partial
  fill splits a large order across price levels
- **Evidence**: `pytest tests/test_paper_engine.py` (new/extended) passes

### AC-5: Paper equity curve + risk metrics
- **Type**: `rule`
- **Given**: a paper account with closed trades
- **When**: the analytics endpoint is queried
- **Then**: it returns an equity curve array and Sharpe, Sortino, max drawdown,
  Calmar, win rate, profit factor
- **Pass Condition**: endpoint returns all named fields; values are finite and
  internally consistent
- **Evidence**: `pytest` on the analytics endpoint passes

### AC-6: Trade Desk UI
- **Type**: `rubric`
- **Dimension**: Trade Desk terminal completeness
- **Scale**: 1-5
- **Anchors**: 1 = order ticket only, no live data; 3 = ticket + positions +
  working orders, static; 5 = ticket + positions + working orders + fills, all
  live-updating from the paper API with clear status states
- **Pass Threshold**: >= 4
- **Evidence**: UI renders all four panels driven by API calls; `npm run build`
  exit 0

### AC-7: Strategy agent pipeline end-to-end (stub parser)
- **Type**: `rule`
- **Given**: no LLM key configured (stub parser active)
- **When**: the agent service is invoked with a strategy description
- **Then**: it runs parse → feature/target → train → backtest → gates and returns
  a structured result with an accept/reject decision and gate scores
- **Pass Condition**: service returns a result object with `decision`, `gates`,
  `metrics`; a test runs the full pipeline deterministically on synthetic data
- **Evidence**: new `tests/test_strategy_agent.py` passes

### AC-8: Numeric acceptance gates reject overfit strategies
- **Type**: `rule`
- **Given**: a synthetic strategy with a large train/test performance gap and
  high drawdown
- **When**: gates are evaluated
- **Then**: the decision is `rejected` with the failing gate(s) named
- **Pass Condition**: test asserts `decision == rejected` and the failing gate id
  is present in the reasons
- **Evidence**: `tests/test_strategy_agent.py` gate-rejection case passes

### AC-9: Pluggable LLM provider with config contract
- **Type**: `rule`
- **Given**: env config absent
- **When**: the LLM provider is constructed
- **Then**: it reports `available = False` and the system falls back to the stub
  parser without error
- **And** given valid `ATLAS_LLM_BASE_URL`/`MODEL`/`API_KEY`
- **When**: a chat completion is requested (against a mock server)
- **Then**: it returns a parsed intent using only the config contract fields
- **Pass Condition**: unconfigured → fallback path; configured-mock → intent
  returned; no secrets logged
- **Evidence**: new `tests/test_llm_provider.py` passes (uses a local mock HTTP
  server, no real network)

### AC-10: AI Assistant UI
- **Type**: `rubric`
- **Dimension**: Assistant UX quality
- **Scale**: 1-5
- **Anchors**: 1 = static prompt box; 3 = sends prompt, shows raw result; 5 =
  streams progress stages, renders structured gate/metric result, clearly shows
  accept/reject with reasons
- **Pass Threshold**: >= 4
- **Evidence**: assistant page renders pipeline stages + structured result;
  `npm run build` exit 0

### AC-11: News feed service
- **Type**: `rule`
- **Given**: a free RSS source is configured (or a built-in default)
- **When**: the news API is called
- **Then**: it returns paginated news items with title, source, timestamp, link,
  and asset-class tags
- **Pass Condition**: API returns 2xx with ≥1 item from a fixture/mock source;
  parser unit-tested on a sample RSS payload
- **Evidence**: new `tests/test_news.py` passes

### AC-12: Terminal overview dashboard
- **Type**: `rubric`
- **Dimension**: Terminal overview information density
- **Scale**: 1-5
- **Anchors**: 1 = single price list; 3 = prices + watchlist; 5 = multi-asset
  prices, top movers, watchlist, news, and account P&L composed on one screen
- **Pass Threshold**: >= 4
- **Evidence**: dashboard page renders all five zones; `npm run build` exit 0

### AC-13: Unified broker adapter + sandbox implementation
- **Type**: `rule`
- **Given**: the broker adapter interface
- **When**: a concrete sandbox adapter (Kraken demo and/or Coinbase sandbox) is
  loaded against a mock of the provider's REST contract
- **Then**: it implements connect, get_balances, place_order, cancel_order,
  get_positions, get_orders, get_fills and maps provider errors to a common
  error type
- **Pass Condition**: all adapter methods exercised against a mock provider
  return normalized results; missing config → `BrokerUnavailable`
- **Evidence**: new `tests/test_broker_adapter.py` passes (mock-based)

### AC-14: RiskGate enforced on sandbox orders
- **Type**: `rule`
- **Given**: an order that would breach a RiskGate limit
- **When**: submitted to the sandbox broker path
- **Then**: it is rejected before submission, the reason is recorded, and no
  broker call is made
- **Pass Condition**: test asserts broker's place_order was NOT called and the
  rejection reason is persisted
- **Evidence**: `tests/test_broker_riskgate.py` passes

### AC-15: Broker reconciliation
- **Type**: `rule`
- **Given**: a discrepancy between ATLAS paper records and broker positions
- **When**: reconciliation runs
- **Then**: it reports the discrepancy rather than silently overwriting
- **Pass Condition**: test asserts a discrepancy is surfaced with both sides'
  values
- **Evidence**: new `tests/test_broker_reconciliation.py` passes

### AC-16: Order routing Paper vs Sandbox in UI
- **Type**: `rule`
- **Given**: the Trade Desk order ticket
- **When**: broker is unconfigured
- **Then**: only Paper routing is offered; Sandbox is shown disabled with an
  explicit "not configured" reason
- **And** when configured, both are selectable and labeled
- **Pass Condition**: UI state reflects broker availability from a backend
  status endpoint
- **Evidence**: frontend test + `npm run build` exit 0

### AC-17: Live broker/LLM verification is evidence-gated
- **Type**: `rule`
- **Given**: user has not yet provided sandbox broker keys / LLM key
- **When**: the spec is reviewed
- **Then**: G4 live smoke tests and G2 live-assistant smoke tests are marked
  `blocked` with a clear `Unblock Condition`, not claimed as `pass`
- **Pass Condition**: tasks.md shows blocked items with Unblock Condition; no
  task is marked completed on the basis of an unverified live connection
- **Evidence**: tasks.md status fields

### AC-18: Regression safety
- **Type**: `rule`
- **Given**: the full test suite
- **When**: run after all implementation
- **Then**: 0 failures; existing 924 baseline tests still pass; new tests added
- **Pass Condition**: `pytest -q` final line shows `0 failed`; `npm run build`
  exit 0; `atlas markets` runs
- **Evidence**: captured command outputs recorded in tasks.md completion evidence

## Open Questions
- [ ] **Broker priority**: Kraken demo first, Coinbase sandbox first, or both?
  Default plan: Kraken demo adapter first (its public WS/REST is already partially
  used for market data), then Coinbase sandbox. Confirm with user before live
  key provisioning.
- [ ] **LLM provider**: confirm the OpenAI-compatible base URL / model the user
  wants for live assistant verification (default: configurable, stub until key
  provided).
- [ ] **News source**: confirm acceptable free RSS feeds (default: a built-in
  set of public finance RSS feeds, no key).
