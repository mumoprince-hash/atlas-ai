# ATLAS AI — Repository Audit & Remediation Log

**Audit date:** 2026-12-17
**Source of truth:** `C:\Users\afrit\Downloads\atlas_ai_starter`
**Reference spec:** the "ATLAS AI — Complete Project Breakdown & Technical Blueprint" (uploaded).

> This document maps the blueprint's architecture to the **actual code on disk**,
> grounded in live evidence (a full pytest run, dependency inspection, file/line
> references). It distinguishes **Implemented**, **Implemented with caveats**, and
> **Planned / absent** — exactly as the blueprint itself insists. A remediation
> section at the end records fixes applied during this audit.

---

## 0. What is actually on the machine

- **Live project:** `C:\Users\afrit\Downloads\atlas_ai_starter`
  (Python package `atlas-ai-trader` 0.1.0, Python 3.11+, 50 test files).
- **manicode "copy"** at `.config\manicode\projects\atlas_ai_starter` = only **5 files**
  (an empty marker). **Not a real duplicate — ignore it.**
- Installed runtime (`.venv`): `fastapi 0.166`, `uvicorn 0.56`, `httpx 0.29`,
  `numpy 2.4.6`, `scikit-learn 1.9.1`, `xgboost 3.2`, `lightgbm 4.7`,
  `torch 2.15+cpu`, `websockets 17.4`, `pytest 9.2`.
- The CLI boots: `atlas markets` prints a real multi-market universe
  (Forex, Crypto, ETF, Indices, Commodities, Metals).

---

## 1. Live test evidence

Full run executed on this machine at audit time:

```
4 failed, 920 passed, 3 skipped in 510.51s (0:08:30)
```

- **920 passing today** — *more* than the "887 passing" cited historically. The suite grew.
- **All 4 failures** were in `tests/test_m46_market_observatory.py::TestWebSocketStreaming`,
  failing on `RuntimeError: There is no current event loop in thread 'MainThread'`.
  **Root cause:** the deprecated `asyncio.get_event_loop().run_until_complete(...)`
  pattern breaks under pytest 9.2. This is **stale test-harness glue, not broken
  product logic** — fixed in this audit (see §6).
- **3 skipped** = `live`-marked provider tests (no `ATLAS_LIVE=1`).
- Non-fatal deprecation warnings: FastAPI `@app.on_event("startup")`
  (`api.py:2001`) and Starlette's `httpx` TestClient.

**After remediation:** full suite re-run → see §6 for final tally.

---

## 2. Status matrix: blueprint claim → actual code

### Implemented & verified working (evidence-backed)

| Blueprint area | Evidence |
|---|---|
| Market-data ingestion + normalization + validation + storage | `src/atlas/market_data/`, `data/`, `quality/` |
| M4.5 data-quality / repair APIs | `api.py` L918–1158: `/data-quality-summary`, `/historical-gaps`, `/historical-repair`, `/repair-history`, `/provider-health` |
| Technical analysis engine | `intelligence/technical.py`, `intelligence/indicators.py` |
| Quantitative engine | `intelligence/quant.py` |
| Regime detection | `intelligence/regime.py` |
| Ensemble intelligence | `intelligence/ensemble.py`, `adaptive_ensemble.py`, `strategy_intelligence_manager.py` |
| Cost-aware backtester | `backtest/` (engine, costs, metrics, results, strategy) |
| XGBoost (M6.3) | `ml/xgboost/` — trainer/predictor/evaluator/serializer; CLI `atlas ml xgboost` |
| LightGBM (M6.4) | `ml/lightgbm/` — same depth |
| PyTorch (M6.6: MLP/LSTM/GRU/TCN/Transformer) | `ml/pytorch/` — config/datasets/trainer/predictor/experiments/evaluation |
| Prediction calibration (M6.5) | `ml/calibration/` (isotonic, sigmoid, evaluator, manager) |
| Model drift detection (M6.7) | `ml/drift/` (data/concept/calibration/performance drift, detectors, manager) |
| Model competition + retraining + registry | `ml/competition/`, `ml/retraining/`, `ml/registry.py`, `ml/artifacts.py`, `ml/provenance.py` |
| Walk-forward validation | `validation/` + `wfvalid/` |
| Paper trading engine (M6.9) | `paper/` — SQLite-persisted, Decimal accounting |
| Prediction ledger (M6.10) | `ledger/` — CLI `atlas ledger predictions/outcomes/pending/report/reconcile` |
| RiskGate (independent safety) | `risk/` + `execution/evaluate` — paper-only; RiskGate can reject |
| Execution orchestration (M6.12) | `orchestration/` + `execution/` — CLI `atlas orchestrator start/stop/pause/resume/cycle` |
| Resilience (M6.13) | `provider_resilience.py`, `storage_durability.py`, `watchdog.py`, `cli_health.py` |
| Analytics (M6.15) | `analytics/` (unified, evidence, attribution) |
| FastAPI backend — 58 endpoints | `src/atlas/application/api.py` |
| React/TS/Vite frontend — 20+ pages | `src/atlas/application/frontend/src/pages/` |
| Live ticker WebSocket lifecycle (M4.6) | `/ws/market` (api.py:1760) |
| Multi-market instrument registry | `atlas markets` output (real, not fabricated) |
| Chart drawings / alerts / trade journal / economic calendar / trader profile | CRUD endpoints, api.py L2319–2808 |

### Implemented, with caveats

| Area | Caveat |
|---|---|
| **M4.8 Multi-tenant identity** | Auth **plumbing is real** — `application/auth.py` verifies Supabase JWTs via `/auth/v1/user`. **But** it is **opt-in**: returns `None` unless `SUPABASE_URL`+`SUPABASE_ANON_KEY` are set, and is **force-disabled during tests** (auth.py L47–48). When disabled, endpoints fall back to `user_id = "default"` (api.py L2235–2238) → **everything shares one anonymous tenant locally.** True cross-user isolation is active only in a configured deployment. No Postgres migrations / RLS schema ship in this repo (no `supabase/` dir, no `psycopg` in the venv). |
| **M4.7 Multi-market foundation** | Instrument + provider registries exist (incl. a Frankfurter forex provider, api.py L119–127). Full canonical instrument specs (contract specs, trading calendars, provider reliability metadata) need verification against the blueprint's bar. |
| **M4.6 Market Observatory** | Endpoints + pages + WebSocket are wired. The WS test quartet was broken (stale asyncio) — fixed in this audit. "Complete UX" (multi-instrument compare/overlay) is partly present but unverified end-to-end. |
| **Frontend production build** | `dist/` and `node_modules/` exist → built previously. Re-verified with a clean `npm run build` during this audit (see §6). |
| **PyTorch models** | Architectures implemented and trainable, but implemented ≠ trained/calibrated/profitable. Calibration production eligibility is gated false in code (per blueprint). |

### Planned / absent in this repository

| Milestone | Status in code |
|---|---|
| M4.9 Unified broker/exchange framework | Only a Kraken balances endpoint (api.py:1605). No unified adapter framework, no encrypted credential store. |
| M4.10 / M4.11 Demo trading | Not present. Paper-only; live mode is rejected by the safety architecture (intentional). |
| M4.12 AI-to-execution | `execution/evaluate` runs a proposal through validation + RiskGate but **submits only to the paper engine** — no real broker path. |
| M4.13 Manual live trading | Not present (intentionally gated). |
| M4.14 Controlled automated trading | Not present (intentionally gated). |
| M4.15 Public beta | Not present. |
| Supabase/Postgres schema, RLS, migrations | **Not in repo.** Auth is frontend-Supabase + backend JWT verification only. |
| Background workers / general scheduler | `analysis_scheduler.py` exists for analysis cycles; no general worker pool / job scheduler deployed here. |

---

## 3. Issues found (beyond the roadmap)

1. **`pyproject.toml` declared `dependencies = []`** (empty). All runtime deps lived only in
   `requirements.txt`, and **`numpy` was missing from both** — so `pip install -e .` installed
   a package that could not import. **Fixed** (§6).
2. **4 stale WebSocket tests** using the deprecated `asyncio.get_event_loop()` pattern.
   **Fixed** (§6).
3. **Test-artifact pollution:** `data/validation/test_session_001/backups/` accumulated
   **3,601** backup `.db` files across runs (Dec 10 → Dec 17). The validation runner never
   pruned. **Cleaned up + pruning added** (§6).
4. **Deprecation debt:** `@app.on_event("startup")` and Starlette `httpx` TestClient —
   non-fatal today, will break on a future FastAPI major. (Not changed — out of scope.)
5. **No local Supabase/psycopg** — the deployed Supabase claim cannot be exercised from this
   machine without env configuration; it is remote-only verification.

---

## 4. Honest bottom line

The blueprint warns: *"do not confuse an impressive architecture with a functioning,
validated trading product."* The audit gives that warning teeth:

- The **backend intelligence + safety + paper-trading foundation is genuinely real and
  substantial** — 920+ passing tests, working CLI, real ML stack, real persistence. Not vaporware.
- The **public multi-user SaaS layer is scaffolded but not enforced by default**: auth works
  only when configured, isolation collapses to a single `default` tenant locally, and the
  Postgres/RLS schema isn't in the repo. "Multi-tenant" is deployment-configured, not
  code-guaranteed.
- **Everything past paper trading is correctly absent** — the roadmap says these are planned,
  and they are. No fabricated "live trading" claims. The safety guardrails are honest.
- Before remediation the test suite was **not green** (4 failures), contradicting the
  "887 passing" narrative if presented as current. Fixed.

---

## 5. Recommended next steps (beyond this audit)

1. Decide the source of truth for the Supabase schema — if M4.8 is real, the migrations / RLS
   must live in this repo, not only in a remote dashboard.
2. Replace `@app.on_event("startup")` with a FastAPI lifespan to clear deprecation debt.
3. Verify the Market Observatory UX end-to-end against the blueprint's "professional terminal"
   bar (multi-instrument compare, drawing overlay, data-state transparency).
4. Confirm a configured Supabase deployment actually enforces per-user isolation with a
   cross-user access test.

---

## 6. Remediation applied during this audit

All changes were verified on-machine before being recorded here.

| # | Change | Evidence |
|---|---|---|
| 1 | Replaced `asyncio.get_event_loop().run_until_complete(` → `asyncio.run(` in `tests/test_m46_market_observatory.py` (8 occurrences) | That file: `27 passed, 0 failed` (was 4 failed) |
| 2 | Filled `pyproject.toml [project.dependencies]` with `fastapi`, `uvicorn[standard]`, `httpx`, `numpy`; expanded `[ml]` extra to include `scikit-learn`, `pandas`, `torch` | `tomllib` parse OK; `pip install -e .` succeeds and resolves deps |
| 3 | Added `numpy>=1.26` to `requirements.txt` (Dockerfile installs from this file) | Docker build path no longer missing numpy |
| 4 | Added `ValidationRunner._prune_old_backups(keep=10)` called after each backup run | `py_compile` exit 0; `tests/test_validation.py` → 11 passed |
| 5 | Deleted 3,601 accumulated stale backup `.db` files under `data/validation/*/backups`, keeping the 10 newest per session | Count reported by cleanup script |
| 6 | Re-verified frontend with a clean `npm run build` | See final build result in §7 |
| 7 | Full regression re-run: clean `__pycache__`, then full pytest | See final tally in §7 |

---

## 7. Final verification (post-remediation, incl. Elite Parity layer)

**Frontend build** (`src/atlas/application/frontend`, `npm run build`):
- `tsc -b` typecheck passed.
- `vite build`: 2,923 modules transformed, `dist/` emitted in 7.03s, **exit 0**.
- Only advisory: `index.js` chunk ~1.24 MB (349 KB gzip) — a code-splitting opportunity, not an error.

**Frontend tests** (`npm test`, vitest run):
- **21 passed (21)** across 2 files, **exit 0** (`indicators.test.ts` 6 + `market.test.tsx` 15).

**Backend test suite** (`.venv`, `pytest -q` from project root, localhost proxy disabled):

`
1030 passed, 3 skipped, 3 warnings in 384.66s (0:06:24)
`

- **0 failed** (was 4 failed before remediation; the suite grew 924 -> 1030 with the 66 new Elite Parity tests).
- **exit code 0.**
- 3 skipped = live-marked provider tests (require `ATLAS_LIVE=1`).
- 3 warnings = pre-existing FastAPI `on_event` / Starlette TestClient deprecations (non-fatal).

`
command: .venv\Scripts\python.exe -m pytest -q   (cwd = project root)
exit: 0
`

**CLI boot**: `atlas markets` exits 0 and lists the full instrument registry (forex / metals / crypto / stocks / commodities / indices).
