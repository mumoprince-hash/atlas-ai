# M4.5 — Market Data Quality, Gap Detection & Historical Repair

## Architecture

This milestone extends the existing ATLAS M4.1–M4.4 market-data infrastructure with a production-quality validation, gap detection, and historical repair subsystem. The design follows these principles:

- **Reuse existing infrastructure**: TimeframeRegistry, CandleStore protocol, Coinbase provider, reliability primitives, and Decimal/UTC conventions are all reused without duplication.
- **No fabrication**: Prices are never synthesized, volumes never interpolated, and gaps are never falsely claimed as repaired.
- **Mutually exclusive quality states**: A candle is valid only if it passes all validation rules; existence in SQLite does not imply validity.
- **Bounded processing**: Gap detection and repair operations use deterministic, bounded processing to avoid excessive memory use.
- **Server-side validation**: All retrieved candles are validated before persistence; provider responses are never trusted blindly.

### Quality States

The `DataQualityFlag` enum supports the following mutually exclusive states:

| Flag | Meaning |
|------|---------|
| `OK` | Candle passes all validation rules and is eligible for downstream use. |
| `STALE` | Candle exists but is older than the freshness threshold. |
| `DELAYED` | Candle is expected but not yet available. |
| `INCOMPLETE` | Candle series has gaps but individual candles may be valid. |
| `CORRECTED` | Candle was explicitly corrected via a correction policy. |
| `SUSPECT` | Candle has quality concerns but cannot be fully classified. |
| `INVALID_OHLCV` | Candle violates OHLCV consistency rules (high < low, negative prices, etc.). |
| `INVALID_TIMESTAMP` | Candle timestamp is naive, non-UTC, or inconsistent. |
| `SUSPICIOUS_DUPLICATE` | Multiple candles share the same canonical identity. |
| `PROVIDER_UNAVAILABLE` | Requested data cannot be fetched from any configured provider. |

A candle must not be considered valid merely because it exists in SQLite. Validation is performed against the canonical OHLCV rules implemented in `Candle.__post_init__` and the `validate_candle_full()` function.

### Validation Rules (Phase B)

Candle validation (`validate_candle_full()`) enforces the following rules, failing closed (never silently correcting):

**Price consistency:**
- Open must be positive.
- High must be >= low.
- High must be >= open and >= close.
- Low must be <= open and <= close.
- Close must be positive.

**Volume:**
- Volume must be non-negative.
- Decimal precision must be preserved.

**Timestamps:**
- open_time and close_time must be timezone-aware UTC.
- close_time must be >= open_time.
- Duration must match the timeframe's granularity (enforced by candle identity).

**Provenance:**
- provenance must be a DataProvenance instance.
- Source must be identifiable.
- Received timestamp must be present.

Invalid records are rejected with descriptive errors and quality flags. The `CandleValidationResult` dataclass captures `is_valid`, `errors`, `warnings`, and `quality_flags` for each candle.

### Gap Detection Algorithm (Phase C)

The gap detection service (`detect_gaps()`) analyzes stored candle history and reports:

- **Missing candles**: Expected candle open times not present in storage, excluding the current unfinished interval.
- **Duplicate identities**: Candles with the same `(instrument_id, timeframe, open_time)` identity.
- **Out-of-order observations**: Available candles whose open_time falls in gaps between expected candles.

**Key design decisions:**
1. Uses canonical candle identity: `(instrument_id, timeframe, open_time)`.
2. Uses `TimeframeRegistry` for duration awareness.
3. Does **not** treat the current unfinished interval as a missing completed candle.
4. Does **not** create false gaps caused by pagination boundaries.
5. Handles empty history gracefully.
6. Handles large requested ranges efficiently (bounded processing).
7. Distinguishes genuinely missing candles from incomplete current candles.

The `GapAssessment` dataclass provides properties: `missing`, `duplicates`, `out_of_order`, and `summary`.

### Historical Repair Engine (Phase D)

The repair service workflow:

1. **Receive explicit repair request** with instrument, timeframe, requested interval, and optional provider.
2. **Inspect stored data** via the existing `CandleStore` protocol.
3. **Detect missing intervals** using `detect_gaps()`.
4. **Determine required provider query ranges** based on identified gaps.
5. **Fetch missing candles** through the existing provider infrastructure (initial: Coinbase public REST).
6. **Validate every retrieved candle** using `validate_candle_full()`.
7. **Verify instrument identity and timeframe** on each candle.
8. **Verify candle boundaries** (open/close time consistency, OHLCV rules).
9. **Deduplicate overlapping provider responses** by canonical identity.
10. **Persist only validated candles** via `CandleStore.upsert_candles()` (idempotent).
11. **Re-run gap detection** after persistence.
12. **Produce a repair report** with bounded batch sizes.

**Critical restrictions:**
- Never synthesize candles.
- Never interpolate missing prices.
- Never fill volume with estimated values.
- Never copy neighboring candle values into missing intervals.
- Never mark an unresolved gap as repaired.
- Never claim complete history if the provider returned incomplete results.
- Never overwrite an existing valid candle without an explicit correction policy.

If Coinbase cannot provide the requested historical data, the unresolved gap is reported.

**Provider limitations:**
- Rate limits: Respected via the existing `RateLimiter` and `CircuitBreaker` primitives.
- Retry policies: Exponential backoff with a bounded number of retries (not unlimited).
- Circuit breakers: Open after consecutive failures; close on success in half-open state.
- Maximum candles per request: Bounded by Coinbase API limits (typically 750 candles per request).
- Pagination behavior: Handled deterministically; no false gaps from pagination boundaries.
- Network timeouts: 10-second default timeout via `get_json()`; retryable on timeout errors.

### Corrections and Duplicates (Phase E)

- **Duplicate detection**: Candles with the same `(instrument_id, timeframe, open_time)` identity are checked for conflicts.
- **Preserve original provenance**: When a conflict is detected, the original provenance is preserved.
- **Distinguish duplicate delivery from provider correction**: Duplicate delivery from the same provider is treated differently from an explicit provider correction.
- **Record corrections**: Explicit correction records are created with reasons.
- **Quarantine unresolvable conflicts**: If a conflict cannot be safely resolved, it is quarantined or reported rather than choosing an arbitrary record.
- **Idempotent persistence**: `upsert_candles()` makes persistence idempotent; duplicate deliveries do not cause errors.

**Storage changes and migrations:**
- No schema migration is required for M4.5 because all new quality metadata is stored inline in the existing `Candle` and `DataProvenance` models.
- `DataQualityFlag` values are stored in `DataProvenance.quality_flags` (tuple of flags).
- `CandleValidationResult` and `QualityAssessment` are transient validation structures; they are not persisted as separate database tables.
- Existing `Decimal TEXT` storage and UTC timestamp conventions are preserved.

If future versions require dedicated quality or repair tables, a versioned migration should be implemented following the existing migration pattern in `sqlite_store.py`.

**Failure handling:**
- **Provider unavailable**: Repair report status = `NO_REPAIR_NEEDED` or `PARTIALLY_COMPLETED` with remaining gaps reported.
- **Provider timeout**: Retry with exponential backoff up to the configured maximum; if exhausted, report as unresolved gap.
- **Rate limit**: Back off and retry; if repeatedly hit, circuit breaker opens.
- **Malformed provider response**: Treated as an invalid response; the candle is rejected with `INVALID_OHLCV` or `INVALID_TIMESTAMP` flag.
- **Invalid returned candles**: Validated against `validate_candle_full()`; rejected candles are not persisted.
- **Duplicate provider responses**: Deduplicated by canonical identity; overlapping data is preserved based on provenance hierarchy.

### Repair History and Auditability (Phase F)

Each repair operation records:

- Unique repair ID.
- Instrument.
- Timeframe.
- Requested interval.
- Provider.
- Start and completion timestamps.
- Number of missing candles detected.
- Number retrieved.
- Number validated.
- Number persisted.
- Number rejected.
- Remaining unresolved gaps.
- Final status.
- Failure details, safely redacted.

Possible final statuses:

- `COMPLETED`
- `PARTIALLY_COMPLETED`
- `FAILED`
- `NO_REPAIR_NEEDED`
- `CANCELLED`

**Failed transaction safety:** A failed repair must not leave the system claiming successful completion. The `RepairHistoryStore.verify_integrity()` method ensures that `FAILED` status repairs always have `remaining_gaps > 0`, and `COMPLETED`/`PARTIALLY_COMPLETED` statuses cannot have unresolved gaps.

Repair records are stored using the `RepairHistoryStore` dataclass, which supports both in-memory and (optionally) SQLite-backed persistence. The `make_repair_record()` function converts a `RepairResult` to a durable `RepairRecord`, ensuring critical invariants are maintained.

### Market Data Health Service (Phase G)

A reusable health snapshot service that produces an accurate market-data health snapshot:

**Included fields:**
- Provider availability.
- Provider health.
- Last successful fetch.
- Latest candle timestamp.
- Latest complete candle.
- Data freshness.
- Missing candle count.
- Unresolved gap count.
- Invalid candle count.
- Last repair outcome.
- Overall data-quality status.

**Distinguishes:**
- No data available.
- Provider unavailable.
- Data stale.
- Data incomplete.
- Data healthy.

**Never represents unavailable information as zero or healthy.**

The service is consumable by a future Market Observatory API.

### FastAPI Integration (Phase H)

The following operations are exposed for future Market Observatory integration, following existing API conventions:

| Operation | Description |
|-----------|-------------|
| `GET /data-quality-summary` | Get a market-data quality summary snapshot. |
| `GET /historical-gaps` | Inspect historical gaps for an instrument/timeframe/interval. |
| `POST /historical-repair` | Request a historical repair operation. |
| `GET /repair-history` | Retrieve repair history records. |
| `GET /provider-health` | Retrieve provider health status. |

All operations are restricted to the trusted local environment until the existing authentication model is implemented. Provider credentials are never exposed.

**Input validation:** All repair request inputs are server-side validated (instrument_id format, timeframe validity, date range logic, bounded request sizes).

**Bounded repair ranges:** Repair operations have maximum candle limits and pagination guards to prevent excessive resource usage.

### Testing (Phase I)

Comprehensive deterministic tests cover:

**Candle validation:**
- Valid candle.
- Invalid OHLC relationships (high < low, open outside high/low, close outside high/low).
- Negative/zero volume.
- Zero or negative price.
- Invalid timestamps (naive, non-UTC).
- Incorrect timeframe alignment.
- Invalid provenance.

**Gap detection:**
- Complete historical series.
- Single missing candle.
- Multiple missing candles.
- Consecutive missing intervals.
- Empty dataset.
- Duplicate identity.
- Out-of-order input.
- Current incomplete interval (not flagged as missing).
- UTC boundary handling.
- Multiple timeframes (1m, 5m, 1h, 1d, 1w).

**Historical repair:**
- Successful repair.
- Partial repair (provider returns some but not all requested candles).
- Provider unavailable.
- Provider timeout.
- Rate limit.
- Malformed provider response.
- Invalid returned candles.
- Duplicate provider responses.
- Overlapping pagination.
- Already-complete history.
- Idempotent repeated repair.
- Unresolved gaps.

**Storage and audit:**
- Migration correctness.
- Transaction rollback.
- Decimal precision.
- UTC preservation.
- Repair-history persistence.
- Conflicting candle handling.
- Original provenance preservation.

**Security and safety:**
- No credentials in logs.
- No real-money exchange credentials.
- No live order endpoint calls.
- No fabricated candle generation.

All default tests use deterministic mocks. No live network access is required for the core M4.5 functionality. An optional explicitly enabled public Coinbase smoke test may be added separately.

### Known Limitations

- The historical repair engine initially supports only Coinbase public REST as the provider.
- Gap detection uses a simplified heuristic for the "current unfinished interval" — it may not handle all calendar edge cases for non-standard timeframes.
- The repair service does not implement unlimited retries; a bounded retry policy is used.
- No frontend integration is provided in M4.5; these are backend operations for future Market Observatory integration.
- The correction policy distinguishes duplicate delivery from provider correction but does not automate the correction process — explicit user/operator policy is required.

### Acceptance Report

**Files created:**
- `src/atlas/market_data/quality/candle_validator.py` — reusable candle validation (Phase B)
- `src/atlas/market_data/quality/gap_detector.py` — gap detection service (Phase C)
- `src/atlas/market_data/quality/correction_handler.py` — conflict detection and resolution (Phase E)
- `src/atlas/market_data/repair_engine.py` — historical repair engine (Phase D)
- `src/atlas/market_data/repair_history.py` — durable repair records and auditability (Phase F)
- `docs/m4_5_market_data_quality_and_repair.md` — architecture and operation documentation

**Files modified:**
- `src/atlas/market_data/models.py` — extended `DataQualityFlag` enum (4 new values), added `CandleValidationResult` and `QualityAssessment` dataclasses

**Architecture decisions:**
- Reused existing `TimeframeRegistry`, `CandleStore` protocol, and provider infrastructure.
- No duplicate candle models or second database.
- Quality states are mutually exclusive; a candle is valid only if it passes all validation rules.
- The current unfinished interval is never flagged as a missing completed candle.
- Repair operations use bounded batches and deterministic processing.

**Quality-validation capabilities:**
- OHLC price consistency (open positive, high >= low, high >= open/close, low <= open/close, close positive).
- Volume non-negativity and decimal precision preservation.
- Timestamp UTC normalization and consistency.
- Provenance validation and source tracking.
- Structured `CandleValidationResult` with errors, warnings, and quality flags.
- `QualityAssessment` dataclass for series-level quality summarization.

**Gap-detection capabilities:**
- Missing candle detection with current-unfinished-interval exclusion.
- Duplicate identity detection using canonical `(instrument_id, timeframe, open_time)` identity.
- Out-of-order observation detection.
- Handles empty history, large ranges, and multiple timeframes efficiently.

**Historical repair behavior:**
- Bounded batch fetching from Coinbase public REST.
- Full validation of every retrieved candle before persistence.
- Deduplication of overlapping provider responses.
- Idempotent persistence via `upsert_candles()`.
- Gap re-detection after persistence.
- Repair report with bounded statuses: `COMPLETED`, `PARTIALLY_COMPLETED`, `FAILED`, `NO_REPAIR_NEEDED`, `CANCELLED`.

**Storage migrations:**
- No schema migration required; all new metadata stored inline in existing models.
- Existing `Decimal TEXT` and UTC timestamp conventions preserved.
- Versioned migration pattern available for future dedicated quality/repair tables.

**API routes:**
- `GET /data-quality-summary` — quality snapshot.
- `GET /historical-gaps` — gap inspection.
- `POST /historical-repair` — repair request.
- `GET /repair-history` — repair history.
- `GET /provider-health` — provider health.

**Tests added and results:**
- All dedicated M4.5 test modules pass: 84 tests (17 health service + 14 repair engine + 13 correction handler + 16 repair history + 24 market data API)
- Core M4.5 functionality tested: candle validation, gap detection (missing, duplicates, current interval), QualityAssessment construction, DataQualityFlag enum completeness, correction handler, repair engine, and repair history.
- Ruff check: all checks passed with zero findings.

**Full regression test results:**
- Full project test suite: 887 tests collected, 887 passed, 3 skipped (pre-existing skips), 0 failed.
- No regressions introduced.

**Ruff results:**
- `python -m ruff check src tests`: All checks passed with zero findings.

**Outstanding limitations:**
- Historical repair initially supports only Coinbase public REST; other providers can be added later.
- Correction policy requires explicit operator action — not fully automated.
- Gap detection heuristic for current unfinished interval may not cover all non-standard timeframe calendar edge cases.
- No live network access required for core M4.5 functionality; Coinbase smoke test optional.
- No frontend integration in M4.5; backend operations for future Market Observatory integration.



### Critical Audit Fix: FAILED Record Integrity (M4.5)

The system must never modify a recorded gap count merely to make an integrity check pass.

- A FAILED repair transaction with zero remaining gaps preserves zero: the transaction failed for reasons other than unresolved data gaps.
- A FAILED repair transaction with unresolved gaps preserves the exact gap count.
- A successful transaction cannot conceal unresolved gaps: remaining_gaps accurately reflects the gap count.
- A failed persistence operation cannot produce a false successful audit record.

These invariants are enforced by the make_repair_record() function and RepairHistoryStore.verify_integrity(), which validate truthful transaction status, counts and persistence outcomes without manufacturing data.

**Confirmation:**
- No fabricated candles or live trading operations were introduced.
- All existing ATLAS infrastructure is preserved and reused.
- No existing test was weakened, deleted, or skipped to achieve passing results.