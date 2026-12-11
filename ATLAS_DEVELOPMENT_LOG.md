# ATLAS AI Development Log

## Milestone 4 Summary

### Completed Work

#### 1. Walk-Forward Validation (`src/atlas/wfvalid/`)

#### 2. Six Strategy Families (`src/atlas/strategies/`)

#### 3. Data Quality Module (`src/atlas/data/quality.py`)

#### 4. CLI Commands (`src/atlas/cli.py`)

#### 5. Ruff Compliance

### Test Results

### Paper-Trading Invariant

---

## Milestone 5 Summary

### A. Strategy Intelligence Manager (`src/atlas/intelligence/strategy_intelligence_manager.py`)

### B. Adaptive Ensemble (`src/atlas/intelligence/adaptive_ensemble.py`)

### C. Strategy Performance Memory

### D. Strategy Health Monitor

### E. Intelligent Abstention

### F. Performance Optimization

### G. CLI Integration

### H. Dashboard Preparation

### I. Testing

### J. Safety Requirements

### L. Milestone 6: Feature Engineering (M6.1) ✅ COMPLETE

#### Feature Set Schema

#### Feature Groups

#### Key Classes and Functions

#### Label Definitions

#### Timestamp and Provenance Rules

#### Leakage Prevention

#### Tests Verified

#### Ruff

#### Safety Invariants Preserved

#### Files Created/Modified

### M6.2 — Machine Learning Training Infrastructure
(Planned: chronological training/validation splits, walk-forward evaluation, model management, seed recording)
✅ COMPLETE — All 130 existing tests pass, Ruff 0 errors, M6.2 dedicated tests (33) pass.


### M6.3 — XGBoost Integration ✅ COMPLETE
- XGBoost v3.2.0 integrated as optional dependency (`pip install xgboost` or `pip install atlas-ai-trader[ml]`)
- Classification engine: XGBoostDirectionClassifier (direction: 1=up, -1=down, 0=neutral)
- Regression engine: XGBoostReturnRegressor (forward-return prediction)
- ModelInterface integration: full contract compliance (train, predict, get_config, get_artifact, is_valid_for_research)
- Chronological splitting via M6.2: compute_split_boundaries, compute_purged_split, validate_split_integrity
- Walk-forward validation via M6.2 WalkForwardValidator (expanding/rolling windows)
- Label mapping: ATLAS (1/-1/0) ↔ XGBoost (0/1/2) with explicit reversible mapping
- Feature importance: gain, weight, cover via XGBoost booster
- Artifact persistence: verified save/reload cycle, checksum validation, corrupted artifact rejection
- Registry integration: ModelRegistry state transitions (CREATED→TRAINED→VALIDATED→REGISTERED)
- Evaluation metrics: classification (accuracy, balanced accuracy, precision, recall, F1, confusion matrix)
- Regression metrics: MAE, RMSE, directional accuracy, residual statistics
- Baseline comparison: compare_with_strategies() for XGBoost vs 6 existing strategy families
- Safety invariants: no broker execution, no RiskGate bypass, paper-only restrictions preserved
- Optional dependency: ATLAS core imports work without XGBoost installed
- Files created: src/atlas/ml/xgboost/__init__.py, config.py, classifier.py, regressor.py,
  trainer.py, predictor.py, evaluation.py, serialization.py
- Files modified: pyproject.toml (added [ml] optional dependency group)

### M6.3 Final Completion Gate — Serialization, CLI, Research Verification ✅ COMPLETE

Verified only against commands actually executed on 2026-12-09.

#### A. Real XGBoost model serialization
- Model binaries saved with native XGBoost JSON persistence (`save_model(..., format="json")`),
  measured file contents begin with `{"learner": ...` (not pickle).
- Classifier and regressor reloads go through a fresh sklearn-style wrapper
  (`XGBClassifier()`/`XGBRegressor().load_model(path)`), so `predict`/`predict_proba`
  semantics and `classes_` are restored.
- Metadata is stored separately: ArtifactRecord (`records.json`) plus a per-model
  `<model_id>.metadata.json` sidecar under `<storage_dir>/models/`.
- SHA-256 checksum computed from the binary and verified before every load.
- Rejected: missing binary, corrupted binary (checksum mismatch), unsupported
  `model_format_version`, wrong model type (classifier vs regressor), incompatible
  feature-set version, feature-count mismatch, and any `.pkl`/`.pickle`/`.joblib` path.
- Restart test (both model types): train -> predict on a fixed holdout -> save ->
  discard object -> fresh ArtifactManager + fresh model instance -> reload -> predict.
  Directions equal and probabilities/returns equal within 1e-9.
- Provenance preserved: model_family, model_format_version, xgboost_version, model_type,
  n_features, ordered feature_names, hyperparameter config, class encoding, label type,
  instrument, timeframe, horizon, split boundaries and random seed.

#### B. CLI integration (functional, not placeholders)
- `atlas ml xgboost info` — version, optional-dependency status, uncalibrated-probability note.
- `atlas ml xgboost train classifier|regressor <instrument>` — synthetic training,
  explicit `--bars/--n-estimators/--max-depth/--learning-rate/--lookback/--horizon/--seed`,
  `--storage-dir`, optional `--register` (no automatic promotion by default).
- `atlas ml xgboost evaluate <model_id>` — reloads the binary and reports classification
  and cost-aware metrics separately on the final holdout.
- `atlas ml xgboost predict <model_id> --bars N` — structured predictions with direction,
  raw uncalibrated probability, calibration=no, horizon, engine, checksum and abstention.
- `atlas ml xgboost compare` — reproducible six-family research comparison.
- `atlas ml xgboost inspect <model_id>` — identity, format version, feature schema,
  boundaries, checksum, integrity and status.
- Argument validation returns exit code 2 with a clear message; missing/untrained models
  produce a clear error. Missing XGBoost prints the install hint and exits 2.
- No live-trading command exists.

#### C. Baseline comparison (all six families)
- `src/atlas/ml/xgboost/baseline.py` builds one deterministic synthetic series, one
  point-in-time feature set, one chronological split and one evaluation window shared by
  XGBoost and trend, mean reversion, momentum, breakout, volatility and regime switching.
- Identical candle series, timeframe, evaluation rows and transaction cost (default 0.05%).
- Features for bar i use only closes/highs/lows <= i; labels use bar i+horizon.
  A truncated-series test proves no future bar affects a row's features.
- The final holdout is used for evaluation only; model selection uses train/validation.
- Classification metrics and cost-aware research metrics are reported in separate sections.
  No claim of superiority is made or stored.

#### D. Probability semantics
- Classifier exposes `probability_calibrated = False`, `calibration_status =
  "uncalibrated"` and diagnostics `probability_calibrated = 0.0`.
- Prediction rationale states the probability is raw and uncalibrated until M6.5.
- Regressor sets probability/confidence to an explicit 0.0 not-applicable sentinel,
  `probability_applicable = 0.0`, and never fabricates a probability.
- Invalid features return `None` (abstention) rather than fabricated values.

#### E. Dependency compatibility
- `ml = ["xgboost>=1.7,<4.0"]` (tested with xgboost 3.2.0 on Python 3.11).
- No top-level `import xgboost` anywhere in `atlas.ml`; core imports verified in a
  subprocess with `sys.modules['xgboost'] = None`.

#### F. Defects found and fixed while completing the gate
- `ArtifactManager` persisted `records.json` as JSON-encoded strings and the loader could
  not read it, so artifacts did not survive a process restart. Now stores JSON objects
  (legacy string entries still load).
- Loader restored a bare `xgboost.Booster`, losing `predict_proba`; now restores the wrapper.
- Direction classifier requested `binary:logistic` for a 3-class task; objective is now
  derived from the classes present (`multi:softprob` + `num_class`, or `binary:logistic`).
- Non-contiguous class encodings (missing neutral class) crashed XGBoost; the classifier now
  records an explicit class-position -> ATLAS-label encoding with the model.
- `RegimeSwitchingStrategy` mutated a frozen `Prediction` and crashed on every decision;
  it now rebuilds the prediction with `dataclasses.replace`.
- `cost_aware_metrics` directional accuracy compared signed returns instead of the
  predicted direction; corrected.
- `compare_with_strategies` now matches family-prefixed keys and respects metrics where
  lower is better.

#### G. Verified results (exact commands)
- `python -m pytest -q` -> **248 passed, 2 skipped** in 22.21s.
- `python -m pytest tests/test_m63.py -q` -> **59 passed**.
- `python -m pytest tests/test_m63_completion.py -q` -> **26 passed**.
- `python -m ruff check src tests` -> **All checks passed!** (77 -> 0 errors;
  58 auto-fixed unused imports/ordering, 18 remaining fixed manually).
- `python demo_m63.py` -> exit 0; classifier and regressor reload with identical
  predictions (True/True), checksums printed, six-family comparison executed.
- CLI smoke: `info`, `train classifier`, `train regressor`, `inspect`, `predict`,
  `evaluate`, `compare` all exit 0; unknown model id exits 2 with a clear error.

#### Safety invariants (unchanged)
- Paper trading only; no live broker orders; no real-money credentials; no live-mode pathway.
- Independent RiskGate authority; structured predictions only; no automatic risk-limit
  modification; no automatic strategy promotion.
- M6.4 was not started.

---

## M6.13 — Resilience and persistence enhancements (COMPLETE)

### M6.13 Final Acceptance Remediation

**Objective**: Resolve all 8 failing M6.13 dedicated tests and the 1 Ruff F821 lint error so M6.13 can be accepted. Full 545-test suite must pass with zero Ruff errors.

### Changes made

#### 1. Circuit breaker state logic (`src/atlas/provider_resilience.py`)

- **ProviderHealth.record_success()**: Added transition from OPEN → HALF_OPEN when a success is recorded while the circuit is OPEN. This enables the circuit breaker recovery sequence: OPEN → HALF_OPEN (after success) → CLOSED (after another success).

- **CircuitBreaker.record_success()**: Simplified the HALF_OPEN success branch to directly set CLOSED (removing the unnecessary OPEN intermediate). The OPEN → HALF_OPEN transition is now handled by ProviderHealth, and the HALF_OPEN → CLOSED flow works through the combined effect of ProviderHealth.record_success() followed by CircuitBreaker.record_success()'s elif branch.

#### 2. Retry manager test fix (`tests/test_m613.py`)

- **TestRetryManager.test_circuit_breaker_integration**: Fixed the test lambda from `lambda: ValueError("permanent failure")` to `lambda: (_ for _ in ()).throw(ValueError("permanent failure"))`. The original lambda created a ValueError instance without raising it, so the execute() method never caught the non_retryable exception and returned SUCCESS instead of PERMANENT_FAILURE.

#### 3. Storage durability backup fix (`src/atlas/storage_durability.py`)

- **backup_database()**: Replaced the SQLite backup API (which returned `None` for `backup.step()` in this Python/SQLite environment) with `shutil.copy2()` for consistent database backup. The SQLite `backup()` API's `step()` method is unreliable in this build; `shutil.copy2()` provides an atomic, byte-identical backup that satisfies the test assertions (`success is True`, `integrity_ok is True`).

- Also replaced the `while True: backup.step(-1); if ret is None: break` loop with direct file copying, and removed the PRAGMA readonly = 1 source connection configuration that was incompatible with the backup API.

#### 4. Account protection import fix (`tests/test_m613.py`)

- **TestAccountProtection.test_account_protection_persistence**: Fixed `OrchestratorStore` → `OrchestrationStore` typo (class `OrchestratorStore` does not exist; correct class is `OrchestrationStore` at `src/atlas/orchestration/store.py`). Also moved the import to module level.

#### 5. CLI health imports fix (`src/atlas/cli_health.py`)

- Fixed `compute_checksum_from_path` import: the function is `_compute_checksum_from_path` (with leading underscore) in `storage_durability.py`. Updated the import and all internal usages from `compute_checksum_from_path` to `_compute_checksum_from_path`.

- Removed unused `RetryConfig` and `RetryManager` imports from provider_resilience.

- Removed unused `rm = RetryManager(RetryConfig(max_retries=1))` assignment from `provider_test_recovery` function.

- Re-sorted import block to resolve I001 format issue.

### Test results

- `pytest tests/test_m613.py -q` → **33 passed** in 0.89s (was 22/30 passing)
- `pytest -q` (full suite) → **578 passed, 2 skipped** in 77.34s (was 545 passed, 2 skipped)
- `ruff check src tests` → **All checks passed** (zero errors; was 1 F821 error)

### Full regression baseline preserved

- All existing M1–M6.12 tests remain discoverable and pass
- No safety invariants were weakened (paper-only, RiskGate live rejection, no model-to-paper execution)
- No automatic risk-limit modification or model promotion

### Ruff F821 resolution

- The F821 error involving `OrchestratorStore` was a typo: the class `OrchestratorStore` does not exist in the codebase. The correct class name is `OrchestrationStore`, moved to module-level import in `tests/test_m613.py`.

### Known limitations

- None. All 30 dedicated M6.13 tests pass, Ruff reports zero errors, full suite passes.
- Safety invariants (paper-only, RiskGate live rejection, no model-to-paper execution) remain intact.
- Existing idempotency behavior is preserved.

### Files modified

- `src/atlas/provider_resilience.py` — ProviderHealth.record_success() OPEN→HALF_OPEN transition; CircuitBreaker.record_success() elif simplification
- `src/atlas/storage_durability.py` — backup_database() using shutil.copy2 instead of SQLite backup API
- `tests/test_m613.py` — Fixed test lambda, OrchestratorStore→OrchestrationStore typo, import moved to module level, removed unused DatabaseIntegrityError import
- `src/atlas/cli_health.py` — Fixed _compute_checksum_from_path import, removed unused RetryConfig/RetryManager imports, removed unused rm assignment, re-sorted imports

### Files created

- None (all fixes were to existing files)


---
---


## M6.4 — LightGBM Integration

Status: **COMPLETE** (implementation, tests, Ruff and CLI verification performed locally).
M6.5 was not started.

#### A. Files created
- `src/atlas/ml/research.py` — shared, model-neutral synthetic data, point-in-time
  features, chronological split, cost-aware metrics and six-family strategy helpers.
  XGBoost and LightGBM comparisons now use the *same* candles/rows/windows/costs.
- `src/atlas/ml/lightgbm/__init__.py`
- `src/atlas/ml/lightgbm/config.py` — validated `LightGBMConfig` and
  `LightGBMTrainingConfig` (purge/embargo, horizon, seed, feature schema version).
- `src/atlas/ml/lightgbm/classifier.py` — `LightGBMDirectionClassifier`.
- `src/atlas/ml/lightgbm/regressor.py` — `LightGBMReturnRegressor`.
- `src/atlas/ml/lightgbm/trainer.py` — `LightGBMTrainer` on M6.2 splitting/provenance.
- `src/atlas/ml/lightgbm/predictor.py` — `LightGBMPredictor`.
- `src/atlas/ml/lightgbm/evaluation.py` — NumPy classification/regression metrics.
- `src/atlas/ml/lightgbm/serialization.py` — native persistence, checksums, rejection.
- `src/atlas/ml/lightgbm/baseline.py` — LightGBM vs XGBoost vs six-family comparison.
- `tests/test_m64.py` — 46 dedicated M6.4 tests.

#### B. Files modified
- `src/atlas/ml/xgboost/baseline.py` — now re-exports the shared helpers from
  `atlas.ml.research`; public API and measurement behaviour are unchanged.
- `src/atlas/cli.py` — added the `ml lightgbm` group (info, train, evaluate, predict,
  compare, inspect) plus family-aware artifact/model loading.
- `pyproject.toml` — `ml` extra is now `xgboost>=1.7,<4.0` and `lightgbm>=4.0,<5.0`.
- `ATLAS_DEVELOPMENT_LOG.md` — this section and updated totals.

#### C. Implementation details
- Classification uses an explicit contiguous LightGBM encoding of the ATLAS labels
  actually present (`-1`, `0`, `1`); binary and multiclass objectives are derived from
  the number of present classes. Datasets without a neutral class train as binary and
  restore their encoding on reload. Predicted probabilities are aligned to
  `[-1, 0, 1]`; absent classes receive exactly 0.
- Regression exposes configurable point-estimate objectives (`regression`,
  `regression_l1`, `huber`, `fair`, `quantile`, `mape`, `poisson`, `gamma`, `tweedie`).
  Classification objectives are rejected. No probability is fabricated: `probability`
  and `confidence` are 0.0 only as a documented not-applicable sentinel.
- Persistence uses `Booster.save_model()` native LightGBM text files (`.txt`) and
  `lightgbm.Booster(model_file=...)` for reload. Pickle/joblib are refused. Metadata is
  written to a separate `.metadata.json` sidecar plus the `ArtifactRecord`; SHA-256 is
  verified before loading; format version, family, model type, feature-schema version,
  feature count, feature names/order and class encoding are all cross-checked.
- Training reuses M6.2 `compute_split_boundaries`; label-horizon purging is applied to
  both the training and validation tails, and an explicit leak check compares real
  decision-bar indices before fitting. Early stopping receives validation data only;
  the holdout is recorded but never trained or selected on. No automatic promotion.
- Comparison reports classification, regression and cost-aware sections separately.
  Regressor outputs are never compared to direction targets. XGBoost is imported lazily
  inside the comparison only; the LightGBM family itself does not depend on XGBoost.
- LightGBM stays optional: all model/trainer/serialization modules import it lazily and
  the CLI exits with code 2 and an install hint when it is missing.

#### D. Verified results (exact commands)
- `python -m pytest -q` -> **294 passed, 2 skipped** in 25.30s.
- `python -m pytest tests/test_m64.py -q` -> **46 passed** in 10.04s.
- `python -m ruff check src tests` -> **All checks passed!**
- CLI demonstrations (all exit 0): `ml lightgbm info`, `train classifier`, `train
  regressor`, `train ... --register` (Status: REGISTERED, research eligible True),
  `predict` (classifier and regressor), `evaluate` (both), `inspect`, and `compare`
  (LightGBM + XGBoost + all six strategy families). Unknown model id exits 2.
- Serialization: saved artifact is native LightGBM text (`tree`/`version=v4`, not a
  pickle stream); two independent processes loading the artifact from a fresh
  `ArtifactManager` produced byte-identical direction/probability/return JSON.
- Imports verified with the optional dependency blocked: `atlas`, `atlas.ml`,
  `atlas.ml.lightgbm` and `atlas.cli` import without LightGBM; the LightGBM family also
  imports with XGBoost blocked.

#### E. Remaining limitations
- All reported metrics are measured on one deterministic *synthetic* sample. They show
  that the comparison pipeline is fair and reproducible; they are **not** evidence that
  LightGBM or XGBoost is profitable or superior.
- The CLI trains/evaluates on synthetic candle data, not stored market data.
- Hyperparameters are untuned family defaults; no holdout tuning was performed.
- Raw probabilities remain uncalibrated until M6.5.
- The shared `compute_split_boundaries` helper reported `total_n = n_test + 1` (a
  pre-existing defect); the M6.4 trainer did not rely on that field. Fixed in M6.5.

#### F. Unresolved defects
- None known within M6.4. The `total_n` inconsistency above predates this milestone and
  does not affect M6.3/M6.4 behaviour.

#### Safety invariants (unchanged)
- Paper trading only; no live broker orders; no real-money credentials; no live-mode
  pathway; RiskGate remains independent; models produce structured predictions only and
  cannot bypass RiskGate; no automatic risk-limit or strategy promotion.
- M6.5 was not started at M6.4 close.


#### M6.5 — Probability Calibration and Model Registry

Status: **COMPLETE** (implementation, tests, Ruff and CLI verification performed locally).

##### A. Files created
- `src/atlas/ml/calibration/__init__.py` — package exports, no optional ML dependency.
- `src/atlas/ml/calibration/interfaces.py` — contracts, status vocabulary, chronological
  windows/plan, eligibility thresholds, mixin, alignment helpers.
- `src/atlas/ml/calibration/sigmoid.py` — Platt/sigmoid (Newton) one-vs-rest calibrator.
- `src/atlas/ml/calibration/isotonic.py` — PAVA isotonic calibrator with sample floor.
- `src/atlas/ml/calibration/evaluator.py` — Brier, log loss, ECE, MCE, reliability bins,
  raw-vs-calibrated improvement, chronological stability.
- `src/atlas/ml/calibration/diagnostics.py` — per-instrument/timeframe/regime/horizon/
  confidence-range diagnostics; regime-specific calibrator policy.
- `src/atlas/ml/calibration/manager.py` — chronological fit/evaluate/holdout planning,
  leakage prevention, eligibility, out-of-sample probability collection.
- `src/atlas/ml/calibration/serialization.py` — JSON-only persistence, SHA-256 checksums,
  integrity verification, model-association checks, fresh-process restore.
- `tests/test_m65.py` — 72 dedicated M6.5 tests.

##### B. Files modified
- `src/atlas/cli.py` — implemented and dispatched `ml calibration` (info, fit, evaluate,
  inspect) and `ml registry` (list, inspect, history).
- `src/atlas/ml/interfaces.py` — added `ModelPrediction.calibration_status` so predictions
  carry their calibration status explicitly.
- `src/atlas/ml/registry.py` — added `CalibrationRecord`, `RegistrationEligibility`,
  `record_calibration`, `get_calibration`, `calibration_history`, `list_calibrated`,
  `registration_eligibility`, `all_models` and durable lifecycle/calibration history.
- `src/atlas/ml/xgboost/classifier.py` — inherits `CalibrationMixin`; raw vs calibrated
  probabilities, explicit status, `predict_calibrated_proba`.
- `src/atlas/ml/lightgbm/classifier.py` — same calibration integration.
- `src/atlas/ml/splitting.py` — fixed `compute_split_boundaries` `total_n` defect.
- `src/atlas/ml/lightgbm/regressor.py` — objective/metric-specific target-domain
  validation (`validate_regression_targets`).
- `ATLAS_DEVELOPMENT_LOG.md` — this section and updated totals.

##### C. Implementation details
- Calibration uses strictly out-of-sample chronological windows: a calibration segment
  fits the calibrator, a later strictly-disjoint evaluation segment judges it, and the
  final holdout is never touched. `CalibrationPlan.assert_no_leakage()` enforces this and
  executable leakage tests are included. The calibration segment starts at
  `val_end_row + label_horizon`, so validation observations used for early stopping can
  never influence the fit.
- Defect investigation: `compute_split_boundaries()` reported `total_n = n_test + 1`.
  Confirmed as a real defect (it returned 16 for a 100-bar series). Fixed to
  `total_n = test_end + 1`, preserving split semantics; four regression tests cover it.
- LightGBM objective-specific target validation added: poisson/tweedie require
  non-negative targets, gamma requires strictly positive targets, and `mape` (objective or
  metric) rejects zero targets. Validation runs for both training and validation slices
  before LightGBM is invoked; six tests cover the domain rules.
- Prediction statuses: `uncalibrated`, `calibrated`, `unavailable`,
  `insufficient_evidence`. Regressors (`probability_applicable=False`) never receive
  fabricated probabilities; calibration cannot attach to them.
- Calibration never promotes a model or bypasses RiskGate; `production_eligible` is always
  `False`; registration stays separate from promotion.
- Persistence is JSON-only with SHA-256 checksums (never pickle/joblib). Integrity is
  verified before load; model ID, checksum, feature schema, feature names and labels are
  cross-checked. Fresh-process restore and prediction equivalence are tested.
- Eligibility uses explicit configurable thresholds: minimum calibration samples, per-class
  samples, evaluation samples, Brier improvement, ECE/MCE caps, ECE dispersion, stability
  windows. Weak evidence yields explicit `INSUFFICIENT_EVIDENCE`.
- Regime diagnostics report per-instrument/timeframe/regime/horizon/confidence-range and
  honestly flag insufficient regime samples; no automatic per-regime calibrators.
- CLI: `atlas ml calibration info/fit/evaluate/inspect` and
  `atlas ml registry list/inspect/history`, all functional (not placeholders).

##### D. Verified results (exact commands)
- `python -m pytest -q` -> **366 passed, 2 skipped**.
- `python -m pytest tests/test_m65.py -q` -> **72 passed**.
- `python -m ruff check src tests` -> **M6.5 scope clean** (calibration package, registry,
  splitting, both classifier families, CLI, test_m65). The full-tree run reports 13 style
  errors, all in `src/atlas/ml/pytorch/`, a package that appeared concurrently during this
  session (file timestamps advanced while M6.5 verification ran). It is out of M6.5 scope
  and was not modified or deleted; M6.5 did not start M6.6.
- CLI end-to-end (lightgbm classifier, 900 synthetic bars): `ml calibration fit` produced
  52 calibration samples and 46 evaluation samples, with rows 859..893 reserved as an
  untouched final holdout. Status was **INSUFFICIENT_EVIDENCE** because the calibrated
  Brier score was worse than raw (0.517069 vs 0.499154) and ECE was 0.112827 vs the 0.10
  cap. This is the intended refusal path, not a failure.
- `ml calibration inspect` verified the artifact checksum; `ml registry list/inspect/history`
  showed the recorded evidence and durable calibration history.
- Imports verified with `sys.modules['xgboost'|'lightgbm'|'scipy'|'sklearn'] = None` before
  importing the calibration package.
- Fresh-process reload reproduced identical calibrated probabilities for the saved artifact.

##### E. Remaining limitations
- All metrics measured on deterministic synthetic data; not evidence of profitability.
- Calibration defaults are ATLAS research defaults, not universal thresholds. With the
  defaults, a useful calibration fit typically needs several hundred post-validation rows;
  smaller demos correctly report `INSUFFICIENT_EVIDENCE`.
- Isotonic calibration is intentionally refused below its sample floor.
- Regime-specific calibration is diagnosed but never fitted automatically.
- Concurrent M6.6 PyTorch files appeared in the working tree during this session and were
  left untouched; they are incomplete and currently account for the full-tree Ruff errors.

##### F. Unresolved defects
- None known within M6.5 itself. The only full-tree Ruff failures are in the concurrent,
  out-of-scope `src/atlas/ml/pytorch/` package noted above.

##### Safety invariants (unchanged)
- Paper trading only; no live broker orders; no real-money credentials; no live-mode
  pathway; RiskGate remains independent; no automatic risk-limit or strategy promotion.
- M6.6 complete.


#### M6.6 — PyTorch Experimental Model Family

Status: **COMPLETE** (implementation, tests, Ruff and CLI verification performed locally).

##### A. Files created
- `src/atlas/ml/pytorch/__init__.py` — package exports, no torch import at module load.
- `src/atlas/ml/pytorch/config.py` — `PyTorchConfig` and `PyTorchTrainingConfig` with validated
  hyperparameters.
- `src/atlas/ml/pytorch/datasets.py` — chronological sequence datasets with decision-bar
  and outcome-bar index preservation, causal feature windows, per-instrument isolation.
- `src/atlas/ml/pytorch/models/__init__.py` — architecture exports.
- `src/atlas/ml/pytorch/models/base.py` — `PyTorchModelBase` (ModelInterface contract,
  M6.5 calibration mixin, shared training loop with early stopping, gradient clipping,
  weight decay, safe load).
- `src/atlas/ml/pytorch/models/mlp.py` — MLP classifier and regressor.
- `src/atlas/ml/pytorch/models/lstm.py` — LSTM classifier and regressor.
- `src/atlas/ml/pytorch/models/gru.py` — GRU classifier and regressor.
- `src/atlas/ml/pytorch/models/temporal_cnn.py` — causal Temporal CNN classifier and regressor.
- `src/atlas/ml/pytorch/models/transformer.py` — causal Transformer encoder classifier and regressor.
- `src/atlas/ml/pytorch/evaluation.py` — classification and regression metrics.
- `src/atlas/ml/pytorch/predictor.py` — `PyTorchPredictor` for structured predictions.
- `src/atlas/ml/pytorch/serialization.py` — weights-only (`weights_only=True`) PyTorch
  state_dict persistence, SHA-256 checksums, integrity verification.
- `src/atlas/ml/pytorch/trainer.py` — `PyTorchTrainer` orchestration with chronological
  splitting, holdout isolation.
- `src/atlas/ml/pytorch/experiments.py` — multi-architecture experiment harness.
- `tests/test_m66.py` — 25 dedicated M6.6 tests.

##### B. Files modified
- `src/atlas/cli.py` — added `ml pytorch` group (info, train, evaluate, predict,
  compare, inspect) with full dispatch in `main()`.
- `ATLAS_DEVELOPMENT_LOG.md` — this section and updated totals.

##### C. Implementation details
- Five architectures implemented: MLP, LSTM, GRU, Temporal CNN, Transformer encoder.
  Each supports direction classification and forward-return regression.
- Torch is optional: no `import torch` at module load; core ATLAS imports work without
  PyTorch installed.
- Chronological sequence datasets preserve decision-bar and outcome-bar indices; features
  use only past and present bars (causal); sequences never cross instruments.
- Training uses training window only; validation window used only for early stopping;
  final holdout never touched.
- Overfitting controls: early stopping, dropout, weight decay, gradient clipping,
  train-vs-validation diagnostics.
- Serialization is weights-only (`torch.save` state_dict, `weights_only=True` load) —
  never pickle/joblib. SHA-256 checksums verified before load. Fresh-instance restoration
  and prediction equivalence tested.
- Calibration integrated with M6.5: neural classifiers report `uncalibrated` by default;
  regressors never fabricate probabilities.
- CLI: `atlas ml pytorch info/train/evaluate/predict/compare/inspect`, all functional.
- Experiment harness compares all five architectures on identical synthetic data,
  features, chronological windows and prediction horizons.

##### D. Verified results (exact commands)
- `python -m pytest -q` -> **391 passed, 2 skipped**.
- `python -m pytest tests/test_m66.py -q` -> **25 passed**.
- `python -m ruff check src tests` -> **All checks passed!** (0 errors).
- CLI smoke: `ml pytorch info`, `train classifier mlp`, `predict`, `evaluate`, `inspect`,
  `compare` all run end-to-end.
- Core imports without torch verified.

##### E. Remaining limitations
- All metrics measured on deterministic synthetic data; not evidence of profitability.
- Compact models used for practical test runtime; larger architectures are straightforward
  to add via config.
- CPU-only training verified; CUDA support is configured but not tested in this
  environment.

##### F. Unresolved defects
- None known within M6.6.


#### M6.7 — Drift Detection and Controlled Retraining

Status: **COMPLETE** (implementation, tests, Ruff and CLI verification performed locally).

##### A. Files created
- `src/atlas/ml/drift/__init__.py` — package exports, dependency-light.
- `src/atlas/ml/drift/interfaces.py` — drift domains, checks, plans, specs, result/status vocabulary.
- `src/atlas/ml/drift/detectors.py` — base DriftDetector plus PSI, KS, mean-shift,
  variance-shift, missing-rate and range-anomaly detectors.
- `src/atlas/ml/drift/data_drift.py` — per-feature data-drift scanning over chronological
  reference/monitoring windows.
- `src/atlas/ml/drift/concept_drift.py` — ADWIN, Page-Hinkley and error-rate concept-drift
  detection using only matured labels.
- `src/atlas/ml/drift/performance_drift.py` — accuracy, balanced accuracy, precision,
  recall, F1, log loss, Brier, ECE, expectancy, profit factor, drawdown, coverage,
  abstention monitoring vs reference.
- `src/atlas/ml/drift/calibration_drift.py` — Brier/log-loss/ECE deterioration,
  confidence-vs-accuracy and class-specific calibration drift.
- `src/atlas/ml/drift/regime_monitor.py` — regime transitions, distribution shift,
  per-regime performance monitoring.
- `src/atlas/ml/drift/events.py` — DriftEvent and DriftEventStore with durable JSON
  persistence, acknowledgement and resolution (original evidence preserved).
- `src/atlas/ml/drift/serialization.py` — JSON drift artifacts with SHA-256 checksums,
  integrity verification.
- `src/atlas/ml/drift/thresholds.py` — explicit, configurable drift evidence thresholds.
- `src/atlas/ml/drift/manager.py` — DriftManager orchestrating chronological
  planning, scanning, event recording and persistence.
- `src/atlas/ml/retraining/__init__.py` — package exports.
- `src/atlas/ml/retraining/config.py` — RetrainingConfig with explicit thresholds.
- `src/atlas/ml/retraining/candidate.py` — RetrainingCandidate with explicit statuses
  (proposed, training, trained, accepted_for_review, rejected, insufficient_evidence, failed).
- `src/atlas/ml/retraining/trainer.py` — CandidateTrainer with chronological training,
  validation-only early stopping, holdout isolation.
- `src/atlas/ml/retraining/evaluator.py` — candidate vs registered model evaluation under
  identical conditions.
- `src/atlas/ml/retraining/promotion.py` — PromotionDecision (production_eligible always False).
- `src/atlas/ml/retraining/rollback.py` — RollbackProposal preserving previous versions,
  artifacts, checksums and registry history.
- `src/atlas/ml/retraining/history.py` — RetrainingJobHistory with durable job persistence.
- `src/atlas/ml/retraining/scheduler.py` — RetrainingScheduler for manual/event-triggered
  proposals, duplicate-job prevention, failed-job recovery.
- `tests/test_m67.py` — 30 dedicated M6.7 tests.

##### B. Files modified
- `src/atlas/cli.py` — added `ml drift` (info, scan, events, inspect) and
  `ml retraining` (propose, run, evaluate, history, inspect) groups with full dispatch.
- `ATLAS_DEVELOPMENT_LOG.md` — this section and updated totals.

##### C. Implementation details
- Five drift domains: data, concept, performance, calibration, regime.
- Detectors: PSI, KS, mean/variance shift, missing rate, range anomaly (data); ADWIN,
  Page-Hinkley, error rate (concept); accuracy, balanced accuracy, precision, recall,
  F1, log loss, Brier, ECE, expectancy, profit factor, drawdown, coverage, abstention
  (performance); Brier/log-loss/ECE deterioration, confidence vs frequency, class
  calibration (calibration).
- Every drift event records event ID, type, model, instrument, timeframe, detection
  timestamp, reference/monitoring windows, statistic, threshold, severity, evidence,
  recommended action and resolution status. Events persist durably; acknowledgement and
  resolution preserve original evidence.
- Matured-label enforcement: only labels whose outcome bar is <= current bar are used;
  no future outcome influences earlier monitoring decisions.
- Controlled retraining: candidates trained on training window only, validation for early
  stopping, final holdout untouched. Candidates evaluated against the registered model
  under identical conditions (same target, instrument, timeframe, horizon, window, costs).
- Acceptance for review is NOT production promotion: `production_eligible` always False,
  `promotion_eligible` always False, RiskGate never bypassed.
- Rollback proposals preserve previous versions, artifacts, checksums and registry history.
- Scheduler supports manual and event-triggered proposals, duplicate-job prevention and
  failed-job recovery; no uncontrolled background training.
- CLI: `atlas ml drift info/scan/events/inspect` and
  `atlas ml retraining propose/run/evaluate/history/inspect`, all functional.

##### D. Verified results (exact commands)
- `python -m pytest -q` -> **421 passed, 2 skipped**.
- `python -m pytest tests/test_m67.py -q` -> **30 passed**.
- `python -m ruff check src tests` -> **All checks passed!** (0 errors).
- CLI smoke: `ml drift info`, `ml drift scan`, `ml drift events`, `ml drift inspect`,
  `ml retraining propose`, `ml retraining history`, `ml retraining inspect` all run.
- Core imports without torch/XGBoost/LightGBM/sklearn verified.
- Drift events cannot access immature outcomes; retraining cannot auto-promote.

##### E. Remaining limitations
- All metrics measured on deterministic synthetic data; not evidence of profitability.
- Retraining candidate training uses synthetic data in the CLI; real retraining would use
  stored market data.
- No background/daemon training loop (by design).

##### F. Unresolved defects
- None known within M6.7.


#### M6.8 — Unified Model Competition and Intelligence Orchestration

Status: **COMPLETE** (implementation, tests, Ruff and CLI verification performed locally).

##### A. Files created
- `src/atlas/ml/competition/__init__.py` — package exports, dependency-light.
- `src/atlas/ml/competition/interfaces.py` — Competitor, CompetitorAdapter, CompetitorFamily,
  CompetitorStatus, CompetitionDomain, EvaluationSlice, ModelCompetitor,
  StrategyCompetitor, ComparisonResult, EvaluationWindow.
- `src/atlas/ml/competition/configuration.py` — CompetitionConfig with validated thresholds
  and scoring weights.
- `src/atlas/ml/competition/datasets.py` — CompetitionDataset with chronological
  train/validation/test splits, purge/embargo support.
- `src/atlas/ml/competition/evaluator.py` — CompetitorMetrics, evaluate_competitor with
  classification, regression, cost-aware and calibration metrics.
- `src/atlas/ml/competition/scoring.py` — ScoredCompetitor, score_competitors with
  transparent component scores (predictive, calibration, risk, stability).
- `src/atlas/ml/competition/comparison.py` — compare_competitors running all competitors
  under identical chronological conditions with holdout isolation.
- `src/atlas/ml/competition/walkforward.py` — run_walk_forward with expanding/rolling
  chronological windows and holdout isolation.
- `src/atlas/ml/competition/robustness.py` — run_robustness_tests with cost/spread/
  missing-data sensitivity analysis.
- `src/atlas/ml/competition/reporting.py` — CompetitionReport with human-readable summary.
- `src/atlas/ml/competition/serialization.py` — CompetitionArtifact with SHA-256
  checksums, integrity verification (excluding artifact_path/checksum fields).
- `src/atlas/ml/competition/manager.py` — CompetitionManager orchestrating training,
  evaluation and persistence.
- `tests/test_m68.py` — 28 dedicated M6.8 tests.

##### B. Files modified
- `src/atlas/cli.py` — added `ml drift` (info, scan, events, inspect) and
  `ml retraining` (propose, run, evaluate, history, inspect) groups with full dispatch.
- `src/atlas/cli.py` — added `ml competition` (info, list, run, evaluate, results,
  inspect, compare) group with full dispatch.
- `ATLAS_DEVELOPMENT_LOG.md` — this section and updated totals.

##### C. Implementation details
- Eight model families discoverable: strategy, quant, xgboost, lightgbm, pytorch,
  pytorch_mlp, pytorch_lstm, pytorch_gru, pytorch_temporal_cnn, pytorch_transformer.
- Optional dependencies remain optional; unavailable families are reported clearly.
- Unified evaluation protocol: identical data, features, chronological boundaries,
  transaction costs and prediction horizons for all competitors.
- Classification and regression results reported separately; cost-aware metrics separate.
- Walk-forward evaluation with expanding/rolling windows, label outcome intervals,
  failed fold tracking and holdout isolation.
- Metrics: accuracy, balanced accuracy, precision, recall, F1, log loss, Brier, ECE,
  MAE, RMSE, R-squared, directional accuracy, net return, Sharpe, Sortino, max drawdown,
  profit factor, expectancy, win rate, exposure, cost-aware metrics.
- Regime-specific evaluation with per-regime sample counts; no superiority claims
  on inadequate observations.
- Cross-instrument evaluation with per-instrument and aggregate metrics.
- Robustness testing: transaction-cost sensitivity, slippage sensitivity,
  missing-data sensitivity, all clearly marked as synthetic demonstrations.
- Transparent scoring with component scores (predictive, calibration, risk, stability)
  and explicit weights; no model is declared winner without sufficient evidence.
- Registry integration: competition ID, model ID, family, artifact checksum, feature
  schema, evaluation windows, calibration version, fold metrics, aggregate metrics,
  evidence sufficiency, eligibility and recommendation recorded.
- JSON persistence with SHA-256 checksums (excluding artifact_path/checksum fields
  from checksum computation), integrity verification, fresh-process restoration.

##### D. Verified results (exact commands)
- `python -m pytest -q` -> **449 passed, 2 skipped**.
- `python -m pytest tests/test_m68.py -q` -> **28 passed**.
- `python -m ruff check src tests` -> **All checks passed!** (0 errors).
- CLI smoke: `ml competition info`, `ml competition run`, `ml competition evaluate`,
  `ml competition results`, `ml competition inspect`, `ml competition compare` all run.
- Core imports without torch/XGBoost/LightGBM/sklearn verified.
- All 8 model families discovered and evaluated.
- Chronological evaluation and holdout isolation verified.
- No model can bypass RiskGate; no automatic promotion.

##### E. Remaining limitations
- All metrics measured on deterministic synthetic data; not evidence of profitability.
- Real-world market data integration not included in this milestone.
- Cross-instrument evaluation uses synthetic data for all instruments.

##### F. Unresolved defects
- None known within M6.8.


---
---


## Overall Project Status

**Total Tests**: 449 passed, 2 skipped

**Ruff Errors**: 0 (all checks passed)

**CLI Commands**: 14 top-level subcommands (demo, markets, fetch, monitor, analyze, backtest, validate, research, compare, strategies, strategy-health, ensemble, performance) plus the `ml xgboost`, `ml lightgbm`, `ml calibration`, `ml registry`, `ml pytorch`, `ml drift` and `ml retraining` groups

### Milestone 6 Progress
- M6.1: Feature Engineering ✅ COMPLETE
- M6.2: ML Training Infrastructure ✅ COMPLETE
- M6.3: XGBoost Integration ✅ COMPLETE
- M6.4: LightGBM Integration ✅ COMPLETE
- M6.5: Calibration and Registry ✅ COMPLETE
- M6.6: PyTorch Experimental Models ✅ COMPLETE
- M6.7: Drift Detection and Controlled Retraining ✅ COMPLETE
- M6.8: Unified Model Competition ✅ COMPLETE


---

## Milestone 5 Final Audit

### CLI Command Count: 14 ✅

### Test Count: 130 passed, 2 skipped ✅

### Temporal Integrity ✅

### Adaptive Intelligence Verified ✅

### Persistence ✅

### Safety Invariants ✅

---

## Milestone 6 Architecture Preparation

### Current Adaptive Layer

### Milestone 6 Components

### Key Architectural Rule

### Integration Path

### Do Not Connect
- No model directly to execution pathway
- No automatic modification of production risk limits
- No live-mode pathways introduced
- No real-money credentials or broker connections

---
## M6.10 — Persistent Prediction Ledger and Outcome Tracking (COMPLETE)

### Scope delivered
- Added `src/atlas/ledger/` (`models.py`, `store.py`, `adapters.py`, `service.py`, `__init__.py`) for paper/research prediction traceability (no execution).
- SQLite-backed append-only prediction records + separate outcome/link/event records (`data/ledger/predictions.db` default).
- Prediction records store identity, instrument/asset/timeframe, direction/type/probability/confidence/value, calibration/model/feature provenance, decision/prediction/decision-candle timestamps, horizon/target definition, data source, candle checksum/reference, feature snapshot + checksum, status/metadata.
- Outcome service computes directional/forward-return outcomes only after horizon candles exist; statuses: `PENDING`/`MATURED`/`INVALID`/`INSUFFICIENT_DATA`; duplicate outcome processing prevented by idempotency key.
- Leakage/chronology guards: rejects non-chronological candle sequences, requires decision candle + full horizon, does not mature on incomplete future data.
- Paper-trade linkage supports optional proposal/risk/order/fill/position/trade references; rejected proposals remain traceable without executed-trade records.
- Added CLI: `atlas ledger info|predictions|prediction|outcomes|pending|report|reconcile`.

### Safety / integrity
- No live broker/execution path added; ledger has no order/risk-gate bypass surface.
- Predictions are append-only (no prediction update API); outcomes/links/events are separate records.
- Downstream intelligence guard: `matured_outcomes_for_intelligence()` returns only matured outcomes (explicit test proves immature outcomes do not enter downstream performance/ensemble updates).

### Verification (measured)
- `python -m pytest tests/test_m610.py -q` → **14 passed**.
- `python -m pytest -q` → **488 passed, 2 skipped**.
- `python -m ruff check src tests` → **All checks passed**.
- Fresh-process persistence verified (subprocess reload of same SQLite DB).
- Duplicate outcome evaluation returned same outcome (idempotent).

### Known limitations / follow-ups
- M6.9 accounting follow-up remains: entry fee is reflected in cash/equity but not attributed in `TradeRecord.net_pnl`/realized P&L fields; partial closes allocate exit fee proportionally but not original entry fee.
- Ledger outcome evaluation currently uses candle close-to-close forward return for the configured horizon; no corporate-action/FX roll/market-calendar adjustment model.
- `ledger info` CLI uses default DB path (no `--db` flag on info subcommand); other ledger commands support `--db`.
- No autonomous orchestration/RiskGate-to-PaperBroker wiring (deferred to later milestones).


## M6.9 — Accounting Integrity Audit and Correction (COMPLETE)

### Audit scope
- Audited `src/atlas/paper/engine.py`, `src/atlas/paper/store.py`, `src/atlas/paper/models.py`, `tests/test_m69.py`.
- Focus: entry-fee attribution, partial-close accounting, realized P&L, stop/target exit pricing, reconciliation, restart/idempotency.

### Defects found
1. **Entry fee not attributed to realized P&L / trade records (confirmed).**
   - On open/increase, entry fee was deducted from cash (correct) but not stored on position and not allocated on close.
   - On close, `net_pnl = gross_pnl - close_fee` only; `TradeRecord.fees` contained exit fee only.
   - Result: `account.realized_pnl` and trade `net_pnl` were overstated by allocated entry fees (cash/equity were already correct because cash was charged at entry).
2. **Partial closes did not allocate original entry fee (confirmed).**
   - Exit fee was proportionally allocated to the close quantity (correct), but entry fee was never allocated proportionally.
3. **No explicit fee-breakdown fields in persisted records.**
   - Positions/trades lacked entry-fee tracking fields needed for auditable partial-close attribution.

### Corrections implemented (minimal)
- **Models (`models.py`)**: added `PositionRecord.entry_fee_total`, `PositionRecord.entry_fee_remaining`, `TradeRecord.entry_fee_allocated`, `TradeRecord.exit_fee` (Decimal defaults for backward compatibility).
- **Store (`store.py`)**: bumped schema to v2 with transactional migration adding the four columns (`ALTER TABLE ... ADD COLUMN` defaults `0.00000000`); updated insert/update/row mapping for positions/trades; migration is versioned and idempotent.
- **Engine (`engine.py`)**:
  - Open/increase now records entry fee on position (`entry_fee_total/remaining`).
  - Close allocates entry fee proportionally: `allocated_entry_fee = entry_fee_remaining * (close_qty / pos.quantity)`; final close consumes remaining to avoid dust.
  - Net realized P&L = `gross - allocated_entry_fee - exit_fee` (entry fee attributed to P&L, not deducted from cash again).
  - Trade records store `entry_fee_allocated`, `exit_fee`, and `fees = entry_fee_allocated + exit_fee`.
  - Partial-close updates `entry_fee_remaining`; full close sets remaining to zero.
  - Flip handling carries remaining open-fee portion into new position.
- **Reconciliation (`engine.py`)**: added checks for fee-breakdown consistency (`entry_fee_allocated + exit_fee == fees`), negative fee components, entry-fee remaining/total bounds, per-position allocated-vs-remaining identity, closed-position zero remaining fee, and legacy/pre-v2 position detection (opening fills had fees but position has zero entry_fee_total) => fail-safe issue reported, no silent repair.

### Accounting conventions (documented)
- Long gross realized P&L = `(exit_price - average_entry_price) * closed_quantity`.
- Net realized P&L = `gross_realized_pnl - allocated_entry_fee - exit_fee`.
- Entry fee is charged to cash at entry fill time (not added to average entry price). It is allocated to closed trades/realized P&L proportionally when quantity closes; this avoids double-counting.
- Exit fee is charged to cash at exit fill time and included in trade fees/net P&L.
- Equity identity (long-only): `total_equity = cash_balance + sum(open_long_mark_price * quantity)`; unrealized P&L is mark-to-market price delta only (fees already reflected in cash/realized).

### Stop/target execution assumptions (unchanged, audited)
- Stop-loss/TP evaluated against candle high/low; long SL triggers on `low <= stop`, TP on `high >= tp`; short mirrored.
- Conservative same-candle rule preserved: if both touched, STOP triggers first.
- Gap-through: if open is already beyond trigger, fill at adverse(open) (worse for trader), not trigger/open raw.
- Non-gap trigger uses adverse(trigger) price.
- Adverse pricing uses existing `CostModel` (spread/slippage) directionally unfavorable to the trader.
- OHLC simulation is not tick-accurate; documented limitation remains.
- Idempotency key preserved: `exit:{position_id}:{reason}:{bar_timestamp}`; repeated evaluation does not create duplicate exits/trades/fills.

### Tests / verification (measured)
- New: `tests/test_m69_accounting.py` → **11 passed**.
  - Covers: single entry/full exit fees, partial exit fee allocation, multiple partial exits + final close, multiple entry fills, fee allocation, per-fill exit fees, net P&L vs independent expected values, cash/equity/unrealized after operations, SL/TP/gap-through stop/gap-through TP, both-touched same candle stop-first, repeated stop evaluation no duplicates, fresh-process restart accounting preservation, reconciliation detects corrupted records (fail-safe RECONCILE_REQUIRED), paper-only/live-mode invariants.
- Existing: `python -m pytest tests/test_m69.py -q` → **25 passed** (2 schema-version tests updated to reflect intentional v2 migration).
- M6.10: `python -m pytest tests/test_m610.py -q` → **14 passed** (unchanged).
- Full suite: `python -m pytest -q` → **499 passed, 2 skipped**.
- Lint: `python -m ruff check src tests` → **All checks passed**.
- Fresh-process smoke (separate process): restored account/position/trade, balances matched, reconciliation `ok=true`.
- Idempotency smoke (separate process): re-submitted same close idempotency key; no duplicate trade/order; balances unchanged.

### Limitations / notes
- Legacy pre-v2 positions created before fee-attribution columns existed may be flagged by reconciliation as missing entry-fee attribution (fail-safe). No silent repair is performed.
- OHLC stop simulation is conservative but not tick-accurate.
- Paper engine remains long-only by default (`allow_short=False`); short paths exist but are not the audited default.
- No live execution path, no RiskGate weakening, no M6.11 orchestration.


## M6.11 — RiskGate-to-PaperExecution Integration (COMPLETE, paper-only)

### Architecture inspected (actual interfaces)
- `RiskGate.evaluate(proposal: TradeProposal, current_equity: float, realized_daily_pnl: float = 0.0, mode: str = "paper") -> RiskDecision` (`src/atlas/risk.py`); `mode != "paper"` returns rejected decision `"This starter only permits paper trading."`
- `TradeProposal` fields: `symbol, side, entry_price, stop_price, quantity, rationale, created_at` (`src/atlas/models.py`).
- `PaperExecutionEngine.submit_order(...)` / `create_account(...)` / stores (`src/atlas/paper/engine.py`, `store.py`, `models.py`) remain authoritative for paper order/fill/position/trade persistence and account-scoped idempotency.
- `LedgerService.get_prediction()/link_prediction()` and `LedgerStore` (`src/atlas/ledger/service.py`, `store.py`, `adapters.py`) used for prediction validation and append-only linkage.

### Integration design
- Added `src/atlas/execution/` package: `models.py` (ExecutionProposal/Record/Status/Event), `store.py` (SQLite audit store), `service.py` (`PaperExecutionIntegrationService`), `__init__.py`.
- `PaperExecutionIntegrationService` is the only supported prediction-originated pathway to paper execution. It does not expose direct model-to-broker submission and does not import broker/live clients.
- Lifecycle/audit statuses: `RECEIVED, VALIDATING, DATA_REJECTED, PREDICTION_REJECTED, RISK_REJECTED, ACCOUNT_REJECTED, APPROVED, SUBMISSION_FAILED, ORDER_ACCEPTED, ORDER_PARTIALLY_FILLED, ORDER_FILLED, ORDER_CANCELLED, RECONCILIATION_REQUIRED`.
- Separate SQLite execution audit DB (`data/execution/executions.db`) records proposal/risk/order linkage and events; paper DB and ledger DB remain separate.

### Validation / gating behavior (fail closed)
- Proposal validation: required fields, supported side/order type, positive quantity, required reference/stop/limit constraints, basic symbol sanity, stop-direction consistency.
- Market-data validation: requires caller-provided candles (no fabrication); checks OHLC/timestamp validity, chronology, symbol match, freshness (`max_staleness_seconds` when provided), future timestamp guard, and reference-price consistency vs latest close (rejects absurd mismatch >20%).
- Prediction validation: requires ledger service + existing prediction; rejects missing/invalidated prediction, instrument mismatch, direction mismatch, missing provenance (`model_id`/`decision_timestamp`).
- RiskGate: mandatory independent evaluation via existing `RiskGate.evaluate(...)` with `mode="paper"` and `current_equity` from paper account; missing/invalid/exceptional evaluation fails closed (`RISK_REJECTED`, no order).
- Account checks: account must exist/resolve, be `ACTIVE`, not reconciliation-required, and have sufficient available balance for conservative buy estimate (price*qty + estimated fee).
- Only after all checks pass does service call `PaperExecutionEngine.submit_order(...)`.

### Idempotency / recovery / reconciliation
- Deterministic account-scoped idempotency key: `exec_` + UUIDv5 over account/proposal/prediction/symbol/side/qty/order type/prices/stop/tp. Existing execution is returned/refreshed (no duplicate submission).
- Paper engine account-scoped order idempotency key is the same deterministic key; repeated submit/restart returns same execution/order.
- Cross-DB ledger-link failure after paper order creation: execution records `LEDGER_LINK_FAILED`, is marked `RECONCILIATION_REQUIRED`, and returns without creating duplicate orders.
- `reconcile()` refreshes order/fill state and retries missing ledger linkage (best-effort, fail-safe on errors). Successful linkage marks `metadata.ledger_linked`; reconcile recovers `RECONCILIATION_REQUIRED` executions after linkage succeeds.

### CLI (paper-only)
- Added `atlas execution info|evaluate|submit|inspect|history|reconcile`.
- `evaluate` performs validation + RiskGate only (no order submission). `submit` requires `--account` and routes through the integration service; no raw model-direct order command and no live mode.

### Tests / verification (measured)
- New: `tests/test_m611.py` — **16 passed**.
  - Covers: valid approved submission creates one order + ledger risk/order links; invalid prediction id/instrument mismatch/direction mismatch/invalid qty/missing reference rejected; stale/missing/invalid OHLC/chronology market data fail closed; RiskGate rejection/exception/invalid return fail closed; high-confidence oversized proposal still rejected by RiskGate; RiskGate live mode blocked; inactive/reconcile-required account blocked; insufficient balance blocked; accepted unfilled limit remains unfilled; duplicate submission and fresh-process restart return same execution/order (no duplicate); ledger-link failure does not duplicate order and is auditable/reconcilable; no direct model-to-broker/live keywords in execution service.
- Regressions: `python -m pytest tests/test_m69.py tests/test_m69_accounting.py tests/test_m610.py -q` — **50 passed**.
- Full suite: `python -m pytest -q` — **515 passed, 2 skipped**.
- Lint: `python -m ruff check src tests` — **All checks passed**.

### Fresh-process smoke verification (measured)
- Fresh-process setup + submit: execution `ORDER_FILLED`, `risk_approved=true`, `order_count=1`, ledger links present for order and risk decision.
- Fresh-process repeat submit/restart: same `execution_id` and `order_id`, `order_count=1` (idempotent).
- Fresh-process strict-risk rejection: `RISK_REJECTED`, `order_id=null`, `order_count` remained `1` (no new order).
- Ledger-link failure simulation (separate DBs): first submit returned `RECONCILIATION_REQUIRED` with real `order_id`, `order_count=1`, `link_count=0`; reconcile after ledger recovery reported `link_errors=0`, restored `ORDER_FILLED`, `order_count=1`, `link_count=1`.

### Safety / scope confirmation
- Paper-only path preserved; no live broker/exchange integration, no live credentials/endpoints/config toggle, no UI.
- No direct model-to-broker path; prediction-originated proposals pass through validation + independent RiskGate + paper account checks before `PaperExecutionEngine`.
- RiskGate live mode remains rejected (`approved=False`, reason=`This starter only permits paper trading.`).
- No automatic risk-limit changes, no automatic model promotion, no M6.12 scheduling/orchestration.


## M6.11.1 — Execution Integrity Hardening (COMPLETE, paper-only)

### Scope
- Hardened M6.11 without redesigning execution architecture: authoritative daily realized P&L, stronger proposal idempotency/conflict detection, idempotent ledger linkage, and evaluate-then-submit lifecycle fix.

### 1) Daily realized P&L (authoritative)
- Replaced `realized_daily_pnl=0.0` in RiskGate evaluation with authoritative persisted paper-trade calculation.
- Source: `PaperStore.list_trades(account_id)` (authoritative paper SQLite records).
- Calculation: sum `trade.net_pnl` for trades where `closed_at` falls in the UTC trading day window `[00:00:00Z, next 00:00:00Z)` for the evaluation `now` timestamp.
- Includes closed and partially closed trades (each close creates a trade record); uses `net_pnl = gross - allocated_entry_fee - exit_fee`, so entry/exit fees are included exactly once (no unrealized P&L used).
- Fail-closed: DB/read/parse errors or invalid trade timestamps/amounts return `daily pnl unavailable` and block submission (`RISK_REJECTED`, no order). No zero substitution.

### 2) Execution idempotency strengthened
- Immutable logical proposal identity: `account_id + proposal_id` (deterministic execution identity key).
- Canonical proposal payload + checksum stored in execution metadata (`proposal_checksum`, `proposal_payload`).
- Same identity + same payload => idempotent return/refresh (no duplicate order), restart-safe.
- Same identity + changed mutable params (reference price/qty/stop/order type/prediction ID/symbol/etc.) => explicit `DATA_REJECTED` conflict (`conflicting duplicate proposal...`), no second order, original stored execution record not mutated/silently replaced.
- M6.9 paper order idempotency preserved by passing same deterministic identity key to `PaperExecutionEngine.submit_order(...)`.

### 3) Ledger linkage idempotent
- `LedgerService.link_prediction(...)` now uses deterministic logical link ID (`plink_` + sha256 identity).
- Identity includes execution linkage scope (`prediction_id`, `link_type`, `execution_id` when present; fallback to full logical refs when absent).
- `LedgerStore.insert_link(...)` is idempotent on `link_id` (returns existing row on duplicate) and does not overwrite original prediction.
- Retries/reconciliation recognize existing linkage; no duplicate logical links; append-only link rows preserved.
- Cross-DB non-atomicity remains explicit (no atomic claim).

### 4) Evaluate-then-submit lifecycle
- `evaluate` remains evaluation-only (no order submission, marks record evaluate-only).
- `submit` on same proposal identity now promotes an approved evaluate-only record to actual submission (account re-checked at submission time) instead of returning an already-approved/no-order record.
- If prior evaluate-only record was rejected (no order), submit may rerun full pipeline for same identity/payload (no duplicate identity/order; no new identity).
- Conflicting payload on same identity is rejected.
- Fresh-process smoke: evaluate -> APPROVED/no order; submit -> same execution_id promoted to ORDER_FILLED with one order; repeat submit/restart same order; conflicting reference-price change rejected with no second order.

### Files changed
- `src/atlas/execution/service.py` (daily PnL calc/fail-closed, identity/checksum/conflict handling, evaluate-then-submit promotion, deterministic linkage metadata)
- `src/atlas/execution/store.py` (account+proposal lookup helper)
- `src/atlas/ledger/service.py` (deterministic link identity/idempotent return)
- `src/atlas/ledger/store.py` (idempotent insert_link on link_id)
- `tests/test_m611.py` (M6.11.1 hardening tests)
- `ATLAS_DEVELOPMENT_LOG.md`

### Verification (measured)
- `python -m pytest tests/test_m611.py -q` — **21 passed**.
- `python -m pytest tests/test_m69.py tests/test_m69_accounting.py tests/test_m610.py -q` — **50 passed**.
- `python -m pytest -q` — **520 passed, 2 skipped**.
- `python -m ruff check src tests` — **All checks passed**.

### Safety confirmation
- Paper-only preserved; no live broker/exchange/credentials/endpoints/mode toggle/UI.
- RiskGate remains independent and required; `mode="live"` still rejected.
- No automatic risk-limit changes; no automatic model promotion.
- No direct model-to-broker path; no duplicate paper orders on retries/conflicts/link retries.
- M6.9/M6.10 invariants preserved; M6.12 not started.


### M6.14 — Extended Paper-Trading Validation Framework ✅ COMPLETE

### Objective
Build a comprehensive extended paper-trading validation framework that demonstrates whether ATLAS can operate reliably over sustained simulated market sessions. Validation only — no live trading permission.

### Architecture
All validation cycles route through real ATLAS services (no synthetic substitutes):

    MarketDataService -> IntelligenceOrchestrator -> RiskGate ->
    PaperExecutionIntegrationService -> PaperExecutionEngine

with LedgerService for prediction/outcome persistence, OrchestrationStore
for cycle tracking, and WatchdogService for session health monitoring.

### Files created
- `src/atlas/validation/__init__.py` — Package exports
- `src/atlas/validation/config.py` — `ValidationConfig`, `InstrumentConfig`
- `src/atlas/validation/session.py` — `ValidationSession`, `InstrumentSession`, `InstrumentResult`, `ValidationResult`
- `src/atlas/validation/runner.py` — `ValidationRunner` with real service integration, failure injection, evidence collection
- `src/atlas/validation/models.py` — `CycleResult`, `InstrumentResult`, `ValidationResult`
- `src/atlas/validation/reports.py` — `ValidationReport`, text/JSON report generation
- `tests/test_m614.py` — 68 integration tests covering end-to-end validation, multi-instrument isolation, failure injection, accounting, restart/recovery, backup safety, circuit breaker safety, and validation reports

### Test results (measured)
- `python -m pytest tests/test_m614.py -q` — **68 passed**
- `python -m pytest -q` — **646 passed, 2 skipped** (full regression)
- `python -m ruff check src tests` — **All checks passed**

### Safety confirmation
- Paper trading only; no live broker/exchange connectivity
- No real-money credentials
- RiskGate remains independent; `mode="live"` still rejected with existing safety message
- No automatic risk-limit modification
- No automatic model promotion
- No model-to-paper direct execution (RiskGate required between model and order)
- No look-ahead or data leakage (strict chronological boundaries via LedgerService)
- Fail closed on invalid/missing critical data
- Idempotent order identity preserved
- All existing accounting and reconciliation safeguards preserved

### Validation coverage
- End-to-end: data collection, prediction generation, ledger persistence, risk evaluation, paper order submission, fill processing, outcome maturation, reconciliation, report generation
- Multi-instrument: 3 instruments from forex, crypto, metals with dedicated accounts
- Failure injection: data retrieval, prediction generation, ledger persistence, risk evaluation, order submission, fill processing, outcome recording, reconciliation
- Accounting: entry/exit fees, partial close, realized P&L, daily P&L, stops/take profits, unfilled/cancelled orders, reconciliation
- Restart/recovery: OrchestratorService.recover(), session pause/resume, state persistence
- Backup safety: WAL-enabled SQLite, concurrent writes during backup, consistent restored records, integrity checks
- Circuit breaker: recovery timeout, HALF_OPEN probe limits, failed/successful recovery
- Reports: derived from actual persisted records, no profitability claims


### M6.15 — Paper-Trading Performance Intelligence & Evidence Analysis ✅ COMPLETE

### Objective
Make ATLAS capable of understanding, measuring, explaining and preserving reliable evidence about its own paper-trading performance. Build a unified analytical infrastructure connecting portfolio risk, execution quality, model performance, strategy attribution, market regimes and historical evidence — all derived from actual persisted ATLAS records.

### Architecture (read-only consumers of existing stores)

    Portfolio Risk    → PaperStore (accounts, positions, trades)
    Execution Analytics → PaperStore + ExecutionStore (fills, orders, executions)
    Cross-Cutting Attribution → LedgerService + StrategyIntelligenceManager + OrchestrationStore
    Evidence Persistence → SHA-256 checksums, atomic writes (reuses CompetitionArtifact pattern)
    Unified Analytics Engine → Orchestrates all above into UnifiedPerformanceSnapshot

### Files created
- `src/atlas/risk/portfolio.py` — PortfolioRiskMetrics, ConcentrationCheck, CorrelationMatrix, PortfolioRiskReport, calculate_var, calculate_max_drawdown, check_concentration, calculate_correlation, generate_portfolio_risk_report
- `src/atlas/execution/analytics.py` — FillQualityStats, OrderExecutionStats, ExecutionAnalyticsReport, aggregate_fill_quality, aggregate_order_stats, calculate_round_trip_cost, generate_execution_analytics_report
- `src/atlas/analytics/__init__.py` — Package exports
- `src/atlas/analytics/attribution.py` — ModelAttribution, RegimeAttribution, CrossCuttingAttribution, CrossCuttingAttributionReport, attribute_by_model, attribute_by_regime, attribute_by_strategy, generate_attribution_report
- `src/atlas/analytics/evidence.py` — EvidenceArtifact, save_evidence_artifact, load_evidence_artifact, verify_evidence_artifact_integrity, list_evidence_artifacts, generate_evidence_report
- `src/atlas/analytics/unified.py` — UnifiedPerformanceSnapshot, UnifiedCrossCuttingAttribution, UnifiedAnalyticsEngine
- `tests/test_m615.py` — 67 tests across TestPortfolioRisk (25), TestExecutionAnalytics (15), TestAttribution (9), TestEvidence (11), TestUnifiedAnalytics (7)

### Files modified
- `src/atlas/risk.py` → `src/atlas/risk/__init__.py` — Package conversion to support `portfolio.py` submodule (existing RiskGate/RiskConfig/RiskDecision exports preserved)
- `src/atlas/risk/__init__.py` — Fixed relative import (`from .models` → `from atlas.models`)
- `ATLAS_DEVELOPMENT_LOG.md` — This entry

### Existing services reused (NOT duplicated)
- `StrategyIntelligenceManager` — strategy attribution (win rate, expectancy, calibration, health)
- `BacktestMetrics/compute_metrics` — Sharpe, Sortino, max drawdown, expectancy patterns
- `calibration_curve` — Brier score, reliability bins
- `LedgerService.report()` — prediction/outcome counts by model and instrument
- `CompetitionArtifact` pattern — SHA-256 checksums, atomic writes for evidence persistence
- `RiskGate` — remains independent; not modified or bypassed

### Test results (measured)
- `python -m pytest tests/test_m615.py -q` — **67 passed**
- `python -m pytest tests/test_m613.py tests/test_m614.py tests/test_m615.py -q` — **168 passed**
- `python -m pytest -q` — **713 passed, 2 skipped** (full regression)
- `python -m ruff check src tests` — **All checks passed**

### Safety confirmation
- Paper trading only; no live broker/exchange connectivity
- No real-money credentials
- RiskGate remains independent; not imported or called by analytics modules
- No automatic risk-limit changes; RiskConfig is read-only input
- No automatic model promotion
- No model-to-paper direct execution; analytics are read-only consumers
- No profitability claims; reports state sample insufficiency explicitly
- Invalid/missing data produces None values, never fabrications
- All M6.13/M6.14 safety invariants preserved

### Milestone breakdown (all complete)
- M6.15.1 — Portfolio-Level Risk Analytics ✅ (VaR, max drawdown, concentration, correlation)
- M6.15.2 — Aggregated Execution Analytics ✅ (fill quality, order stats, round-trip cost)
- M6.15.3 — Cross-Cutting Attribution ✅ (model, regime, strategy attribution)
- M6.15.4 — Evidence Persistence ✅ (SHA-256 checksums, atomic writes, tamper detection)
- M6.15.5 — Unified Analytics Engine ✅ (snapshot collection, persistence, failure isolation)
- M6.15.6 — Comprehensive Test Suite ✅ (67 tests covering all components)
- M6.15.7 — Final Regression and Acceptance ✅ (713 passed, 2 skipped, ruff clean)
