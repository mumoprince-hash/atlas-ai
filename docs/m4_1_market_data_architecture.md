# ATLAS M4.1 — Market Data Architecture & Foundation

Status: **M4.1 architecture/contracts implemented (no live provider connected)**  
Scope: architecture foundation only. No M4.2 provider wiring, no fabricated production market data, no changes to paper trading/accounting/RiskGate/validation behavior.

## 1. Architecture Audit (existing)

Inspected:
- `src/atlas/data/` — existing CSV candle ingestion/validation/quality (`MarketDataService`, `CandleStore`, `data/validate.py`, `data/quality.py`).
- `src/atlas/markets/` — existing `MarketAdapter` ABC and static instrument registry (`registry.py`).
- `src/atlas/models.py` — existing float-based `Candle`/`Signal`/`TradeProposal`.
- `src/atlas/intelligence/` and `src/atlas/ml/` — consume normalized candle/feature inputs; no direct provider coupling required.
- `src/atlas/application/` — FastAPI app serves health/accounts/executions/risk/analytics; no market-data endpoints wired.
- Storage/DB abstractions — existing SQLite-backed stores for paper/execution/validation/analytics are separate domains.

Reuse/compatibility decision:
- **Kept existing `atlas.data` + `atlas.markets` + float `atlas.models.Candle` intact** to avoid regressions/duplicate runtime systems.
- Added new canonical package **`atlas.market_data`** as the M4 foundation (Decimal/UTC/provenance/normalized provider interfaces). M4.2+ can adapt existing providers into this layer without leaking provider schemas.

## 2. Package / Module Structure

```text
src/atlas/market_data/
  __init__.py        # public exports
  models.py          # canonical contracts: InstrumentId, Candle, QuoteTick, Provenance, enums
  timeframes.py      # extensible timeframe registry + candle identity helper
  interfaces.py      # provider-independent Protocols/DTOs (discovery/history/quote/stream/health)
  storage.py         # storage abstractions + InMemory reference store (upsert/query semantics)
  events.py          # real-time event contracts, dedup, stale-feed detection, subscriber isolation

docs/
  m4_1_market_data_architecture.md

tests/
  test_m41_market_data_architecture.py
```

## 3. Architecture Diagram

```mermaid
flowchart LR
    subgraph Providers[External Providers (M4.2+ adapters only)]
        P1[Provider A]
        P2[Provider B]
    end

    subgraph Adapters[Provider Adapters (normalize only)]
        A1[Discovery Adapter]
        A2[Historical Adapter]
        A3[Quote/Stream Adapter]
    end

    subgraph Canonical[ATLAS Canonical Market Data Layer (M4.1)]
        C1[InstrumentId / Timeframe Registry]
        C2[Candle (Decimal, UTC)]
        C3[QuoteTick (optional fields explicit)]
        C4[DataProvenance + Quality Flags]
        V[Validation / Normalization]
        D[Dedup + Ordering Rules]
        S[Stale Feed Detector]
        BUS[Subscriber Bus (isolated)]
    end

    subgraph Storage[Market Data Storage (separate from accounting/execution)]
        CS[(Canonical Candle Store)]
        QS[(Quote Store / latest view)]
    end

    subgraph Consumers[Existing ATLAS Consumers]
        FEAT[Feature Engineering]
        INTEL[Intelligence / ML]
        OBS[Market Observatory API/UI (future)]
    end

    P1 --> A1 & A2 & A3
    P2 --> A1 & A2 & A3
    A1 --> C1
    A2 --> V --> C2 --> D --> CS
    A3 --> V --> C3 --> D --> BUS
    D --> S
    C4 --- C2
    C4 --- C3
    CS --> FEAT --> INTEL
    BUS --> OBS
    CS --> OBS
```

## 4. Canonical Data Contracts

### Instrument (`InstrumentId`)
- `canonical_id` (stable ATLAS ID), `symbol`, `asset_class` enum.
- Optional `base_currency`, `quote_currency`, `exchange`/`venue`.
- `provider_ids` map (provider -> provider symbol/id).
- `status` enum (`active/inactive/delisted/unknown`).
- Identity collision guard: same symbol across venue/asset class does not collapse to same identity key.

### OHLCV Candle (`Candle`)
- Identity: **`instrument_id + timeframe + open_time`**.
- Fields: `open_time`, `close_time`, OHLCV as `Decimal`, `provenance`, `is_complete`.
- UTC enforced (`timezone-aware` required; normalized to UTC).
- Validation rejects invalid records (no silent repair):
  - `high >= low`
  - `open`/`close` within `[low, high]`
  - `volume >= 0`
  - positive prices
  - `close_time >= open_time`
- Decimal-only numeric inputs for financial values (`float` rejected) to prevent precision drift.

### Quote/Tick (`QuoteTick`)
- Fields: `bid`, `ask`, `last`, `bid_size`, `ask_size`, `last_size`, `exchange_timestamp`, `receive_timestamp`, `sequence`, `provenance`.
- Missing provider fields are `None` (explicit).
- Requires at least one of bid/ask/last.
- Rejects crossed book (`bid > ask`).

### Provenance (`DataProvenance`)
- `source`, `provider_generated_at`, `received_at`, `validated_at`, `validation_passed`.
- `quality_flags` (`ok/stale/delayed/incomplete/corrected/suspect`), notes, optional `source_transition`.
- Preserved on candles and quotes; source substitution must be explicitly recorded (never silent).

## 5. Provider Interface Definitions (provider-independent)

Defined in `atlas.market_data.interfaces` (Protocols/DTOs):
- `InstrumentDiscoveryProvider.list_instruments/get_instrument`
- `HistoricalCandleProvider.get_historical_candles(HistoricalCandleRequest)`
- `LatestQuoteProvider.get_latest_quote(QuoteRequest)`
- `StreamingMarketDataProvider.subscribe/unsubscribe/events()` (normalized events)
- `ProviderHealthProvider.health/capabilities/rate_limits`
- DTOs: `ProviderCapabilities`, `ProviderHealth`, `RateLimitInfo`, `StreamSubscription`, requests.

Rule: adapters normalize provider responses into canonical models before returning; provider schemas do not leak.

## 6. Storage Architecture

Defined in `atlas.market_data.storage`:
- `CandleStore` protocol: `upsert_candles`, `get_candles(CandleQuery)`, `latest_candle`.
- `QuoteStore` protocol: `append_quote`, `latest_quote`.
- `InMemoryCandleStore` reference implementation (deterministic tests).

Design (for M4.2+ durable implementation):
- **Separate DB/domain** from paper accounting/execution ledgers (no second source of truth for trades).
- Candle table primary key / unique identity: `(instrument_id, timeframe, open_time)`.
- Upsert semantics: idempotent insert; same identity + same payload => skip; same identity + different payload => explicit update with provenance/validation policy.
- Partitioning: by timeframe (and optionally instrument/timeframe) for query locality.
- Indexes: `(instrument_id, timeframe, open_time DESC)`, source/provenance index as needed.
- Quote storage: append-only history + latest materialized view.
- Backfill: windowed requests by time range, resumable checkpoints, idempotent upserts.
- Recovery: interrupted ingestion resumes from last committed checkpoint/open_time; duplicates handled by identity upsert.
- Retention: configurable per timeframe/asset class (hot window + archive), no deletion of accounting records.

## 7. Real-Time Event Architecture

Defined in `atlas.market_data.events`:
- `MarketEvent` envelope (type, instrument, provider, received_at, exchange_ts, sequence, payload).
- `EventDeduplicator`: sequence-based dedup per provider/instrument; candle-identity dedup.
- `StaleFeedDetector`: marks stale when age exceeds threshold; never converts stale/missing to current price.
- `SubscriberBus`: handler isolation (one subscriber error does not break others).
- `MarketEventProcessor`: validates payload/type, dedups, observes staleness, dispatches.

Operational rules (for M4.4 implementation):
- No assumption of chronological arrival; order by exchange timestamp/sequence where available.
- Reconnect with backoff + resubscribe; emit provider-status events.
- Graceful shutdown: stop intake, flush handlers, close subscriptions.
- Missing/stale data surfaced as status/quality flags, not fabricated prices.

## 8. Provider Evaluation (research; no paid dependency / no account creation)

| Provider | Free tier | Assets | Historical OHLCV | Real-time | Auth | Limits / notes | Fit |
|---|---|---:|---:|---:|---|---|---|
| **Coinbase Exchange (public market data)** | Yes | Crypto spot | Yes (candles) | Yes (WS channels) | No for public market data | Rate-limited; product-specific; crypto only | Good initial crypto source |
| **Kraken** | Yes | Crypto | Yes (OHLC) | Yes (WS) | No for public market data | Rate limits; symbol naming differs | Good crypto secondary/failover candidate |
| **Binance public data** | Yes | Crypto | Yes | Yes | No for public market data | Geo/compliance restrictions possible; ToS/redistribution constraints vary by region/use | Candidate with legal/geo caution |
| **Yahoo Finance (unofficial/yfinance-style)** | Free-ish | Equities/ETFs/FX/indices/futures proxies | Partial/inconsistent | No true low-latency stream | None | Unofficial, reliability/ToS risk, delayed/inconsistent data, proxy symbols | Useful for prototyping only; not authoritative |
| **Alpaca** | Free tier exists | US equities/crypto (plan-dependent) | Yes | Yes | API key | Credential + plan limits; redistribution/commercial terms apply | Good later credentialed provider |
| **Polygon.io** | Limited free | US equities/options/FX/crypto (plan-dependent) | Yes | Yes | API key | Tight free limits; paid for robust use | Strong paid/credentialed option |
| **Tiingo / IEX Cloud / Twelve Data** | Limited/free tiers | Mostly equities/FX/crypto (varies) | Varies | Varies | API key | Free-tier quotas/restrictions | Credentialed alternatives |

**Recommendation (initial, provider-independent):**
- Implement M4.2 adapter layer against the canonical interfaces with **Coinbase (crypto public)** as first *reference* adapter for historical+streaming proof, because it is public, documented, and fits existing crypto scope.
- Design for **multi-provider failover** (Coinbase/Kraken for crypto; Alpaca/Polygon later for equities) via capability/health checks and explicit source provenance.
- **Do not** make Yahoo/unofficial sources authoritative for execution decisions; label proxies/delayed data.
- No provider is hardcoded as permanent architecture; all selection is behind interfaces.

## 9. Integration & Safety Constraints

- Market data feeds feature engineering/intelligence only (future wiring). No direct order placement.
- Predictive engines remain prediction-only; **RiskGate remains independent/authoritative**.
- No direct model-to-paper execution path.
- No automatic model promotion; no automatic risk-limit modification.
- Existing paper-trading/accounting/ledger/validation behavior unchanged.

## 10. Tests / Verification

`tests/test_m41_market_data_architecture.py` covers:
- Canonical schema validation / Decimal precision
- Invalid OHLCV rejection
- UTC timestamp normalization (naive rejected)
- Instrument identity collision guard
- Duplicate candle identity/upsert semantics
- Provider interface contracts (runtime-checkable)
- Missing optional quote fields
- Provenance preservation
- Stale-data identification
- Event dedup (sequence + candle identity) and subscriber isolation

## 11. Outstanding Design Decisions (for M4.2+)

- Durable market-data DB choice (SQLite-first vs Postgres/Timescale) and migration location (`data/market_data/` recommended, separate from ledgers).
- Canonical instrument master source (static registry vs discovered+cached catalog).
- Provider precedence/failover policy and source-transition audit records.
- Candle correction policy (replace vs versioned corrections) with provenance.
- Real-time persistence policy (persist ticks vs aggregate to candles vs both).
- Retention windows and backfill job orchestration.
- API exposure for Market Observatory (read-only endpoints) after M4.2+.
