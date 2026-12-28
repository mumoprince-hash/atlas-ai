# ATLAS AI — Starter Project

Local-first multi-market research and paper-trading foundation.

**Safety:** paper trading only. No live broker order submission or real-money credentials.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
python -m atlas.cli demo
pytest
```

## Setup (macOS/Linux)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
python -m atlas.cli demo
pytest
```

## Commands
```powershell
atlas demo                                      # synthetic paper-trading pipeline
atlas markets                                   # supported instrument universe
atlas fetch EUR/USD --timeframe 1d --bars 120   # fetch, validate, store one instrument
atlas monitor --timeframe 1d --bars 60          # data-health table for the whole universe
atlas analyze EUR/USD --timeframe 1d --bars 300 # regime + technical + quant + ensemble
atlas backtest EUR/USD --timeframe 1d --bars 500
```

`atlas fetch`, `atlas monitor`, `atlas analyze` and `atlas backtest` use public
data endpoints (Yahoo Finance and Coinbase/Kraken) and write normalized candles
under `data/processed/`. Nothing connects to a broker or places an order.
`atlas analyze` prints a risk-gate decision but never submits one.

Backtest costs default to 1 bps fee + 1 bps spread + 1 bps slippage and can be
changed with `--fee-bps`, `--spread-bps` and `--slippage-bps`. Sizing, stops and
the `--risk` fraction are configurable; run `atlas backtest --help`.

## Whop-powered live trading

Whop is integrated into the existing ATLAS platform as a first-class broker
venue — not a separate page. It supplies the capabilities the platform did not
have yet: real subaccounts (created on signup), hosted deposits, live market
discovery, order execution/cancellation, and real equity/positions. Whop orders
run through the same RiskGate and broker layer as paper/sandbox orders.

Add to the server `.env` (see `.env.example`):

```dotenv
WHOP_ENVIRONMENT=sandbox   # sandbox for testing; production for live trading
WHOP_API_KEY=...           # Account API key from the matching Whop dashboard
WHOP_PLATFORM_ACCOUNT_ID=biz_yhCrVqSIAbqneG
WHOP_API_VERSION_DATE=2026-12-23
```

- Get a sandbox key at https://sandbox.whop.com/dashboard/developer and a
  production key at https://whop.com/dashboard/developer. Keys and accounts are
  not shared between environments; sandbox uses test funds only.
- Where to use it in the app:
  - **Portfolio** — Whop subaccount equity, withdrawable balance, margin,
    hosted deposit link, and live positions.
  - **Trade Desk** — switch the venue selector to **Whop** to pick a market,
    set notional/leverage, submit RiskGate-approved orders, and cancel them.
  - **Execution Monitor** — toggle to **Whop** for live trade status/history
    and cancellations.
  - **Settings** — Whop environment/status and fee configuration guidance.
  - **Sign up** — a Whop subaccount is created automatically for the user.
- The API key never leaves the server. Each user is mapped to their own Whop
  subaccount (`data/whop/accounts.db`), and every trade and cancel request
  carries an `Idempotency-Key`.
- Set my fees in my Whop dashboard on the Subaccounts page, under Fees.

## Included
- Shared candle, signal and trade-proposal models
- EMA crossover educational baseline
- Independent paper-mode risk gate
- Simulated broker (never sends real orders)
- Market adapters: Yahoo (forex, metals, commodities, indices, ETFs, stocks), Coinbase and Kraken (crypto)
- Canonical timeframe and instrument registry
- Data normalization, validation, gap detection and local CSV time-series store
- CLI demo, fetch, monitor, analyze, backtest and tests
- Causal technical indicators (EMA, RSI, ATR, MACD, Bollinger, Donchian, z-score, efficiency)
- Regime detection (trend up/down, range, volatile)
- Transparent L2 logistic quant engine with sample-size shrinkage
- Ensemble orchestrator with agreement/confidence scoring
- Cost-aware backtester: next-bar execution, spread/slippage/fees, ATR stops and
  targets, risk-based sizing, equity curve, Sharpe/Sortino, drawdown, profit
  factor, win/loss stats and probability calibration

## Backtest assumptions
- Decisions are made on a completed close; fills happen at the **next bar open**.
- When a bar touches both stop and target, the stop is assumed to trigger first.
- A gap through a stop fills at the open, not at the stop price.
- An open position is closed at the final bar's close.
- Results include all configured costs. Negative results are reported honestly;
  an in-sample simulation is not evidence of future profitability.

## Architecture guardrails
- Predictive engines produce structured signals; they never place orders directly.
- The risk gate can reject any proposal regardless of confidence.
- Live mode is rejected outright in this starter.

## Roadmap
1. ~~Data ingestion and quality checks.~~ *(Milestone 2 — implemented)*
2. ~~Technical + quantitative intelligence, regime detection and a cost-aware backtester.~~ *(Milestone 3 — implemented)*
3. Walk-forward validation, multiple strategy families and ensemble selection.
4. ML training and out-of-sample evaluation.
5. News and economic-event intelligence.
6. Portfolio-level risk controls.
7. Dashboard and monitoring.
8. Demo broker integrations.
9. Consider live execution only after extensive validation and independent review.

Prediction is not permission: the risk engine can reject any proposal.
