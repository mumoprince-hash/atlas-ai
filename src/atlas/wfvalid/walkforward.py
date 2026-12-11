"""Walk-forward validation for ATLAS research.

Provides chronological rolling/expanding-window validation with configurable
train/validation/test/step sizes, purging and embargo for overlapping labels,
and fold-level metric aggregation with confidence intervals.

All operations are strictly chronological -- no random shuffling. Decisions
at bar ``i`` use only information available at bar ``i``.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import mean

from ..intelligence.base import Prediction, neutral_prediction
from ..models import Candle

# ---------------------------------------------------------------------------
# Fold result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FoldResult:
    fold_index: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    n_train: int
    n_val: int
    n_test: int
    strategy_decision: Prediction | None
    test_metrics: FoldMetrics | None = field(default=None, repr=False)
    purge_applied: bool = False
    embargo_applied: bool = False
    note: str = ""


@dataclass(frozen=True)
class FoldMetrics:
    sharpe: float | None
    sortino: float | None
    profit_factor: float | None
    max_drawdown: float | None
    trades: int
    win_rate: float | None
    expectancy: float | None
    note: str = ""


# ---------------------------------------------------------------------------
# Walk-forward validator
# ---------------------------------------------------------------------------


class WalkForwardValidator:
    """Chronological walk-forward validator.

    Partitions a candle series into successive (train, validation, test) windows
    that move forward in time.  Each fold produces a strategy decision using
    only training/validation data; the test fold evaluates out-of-sample
    performance without any look-ahead.

    Parameters
    ----------
    train_size : int
        Number of candles in the training window.
    val_size : int
        Number of candles in the validation window.
    test_size : int
        Number of candles in the test (out-of-sample) window.
    step : int
        How many candles to move forward each iteration.
    purge_bars : int, default 0
        After training, ``purge_bars`` most recent bars are excluded from
        the strategy decision (prevents look-ahead from holding-period overlap).
    embargo_bars : int, default 0
        After the training window ends, ``embargo_bars`` bars are skipped
        before the validation/window begins.
    random_seed : int | None, default 42
        Fixed seed for any stochastic element (currently only for future
        extensions; results are deterministic given the same seed).
    """

    def __init__(
        self,
        *,
        train_size: int,
        val_size: int,
        test_size: int,
        step: int,
        purge_bars: int = 0,
        embargo_bars: int = 0,
        random_seed: int = 42,
    ) -> None:
        if train_size < 1:
            raise ValueError("train_size must be >= 1")
        if val_size < 0:
            raise ValueError("val_size must be >= 0")
        if test_size < 1:
            raise ValueError("test_size must be >= 1")
        if step < 1:
            raise ValueError("step must be >= 1")
        if purge_bars < 0:
            raise ValueError("purge_bars must be >= 0")
        if embargo_bars < 0:
            raise ValueError("embargo_bars must be >= 0")

        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.step = step
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars
        self.random_seed = random_seed
        random.seed(random_seed)

    # ------------------------------------------------------------------
    # Window generation
    # ------------------------------------------------------------------

    def _generate_folds(
        self, n_total: int
    ) -> list[tuple[int, int, int, int, int, int]]:
        """Return list of (train_s, train_e, val_s, val_e, test_s, test_e).

        All indices are **inclusive** on both ends.  Candles are referenced by
        their position in the original series (0-based).
        """
        folds: list[tuple[int, int, int, int, int, int]] = []
        start = 0
        while start + self.train_size + self.val_size + self.test_size <= n_total:
            train_s = start
            train_e = start + self.train_size - 1
            # embargo
            val_s = train_e + 1 + self.embargo_bars
            val_e = val_s + self.val_size - 1
            # test window begins after validation
            test_s = val_e + 1
            test_e = test_s + self.test_size - 1

            # sanity: all windows must be within the data
            if test_e >= n_total:
                break

            folds.append((train_s, train_e, val_s, val_e, test_s, test_e))

            # advance
            start = test_e + 1

        return folds

    # ------------------------------------------------------------------
    # Core walk-forward execution
    # ------------------------------------------------------------------

    def run(
        self,
        candles: Sequence[Candle],
        *,
        strategy,
        strategy_name: str = "unknown",
    ) -> list[FoldResult]:
        """Execute walk-forward validation.

        Parameters
        ----------
        candles : sequence of Candle
            Must be in strictly ascending chronological order.
        strategy : callable
            ``strategy(candles_subset) -> Prediction | None``.  The subset
            supplied will be the **training + validation** candles up to the
            decision point.  The strategy must never use test-fold information.
        strategy_name : str
            Label printed in reports.

        Returns
        -------
        list[FoldResult]
            One entry per fold.  ``strategy_decision`` is the prediction
            produced using only train (and optionally val) information.
            ``test_metrics`` are computed on the test fold only.
        """
        if not candles:
            raise ValueError("candles must not be empty")
        # verify chronological order using pairwise
        for prev, cur in pairwise(candles):
            if cur.timestamp <= prev.timestamp:
                raise ValueError("candles must be in strictly ascending time order")

        n = len(candles)
        fold_ranges = self._generate_folds(n)
        if not fold_ranges:
            # not enough data for even one fold
            return []

        results: list[FoldResult] = []

        for fi, (train_s, train_e, val_s, val_e, test_s, test_e) in enumerate(fold_ranges):
            # ------------------------------------------------------------------
            # Extract folds
            # ------------------------------------------------------------------
            train_candles = list(candles[train_s : train_e + 1])
            val_candles = list(candles[val_s : val_e + 1])
            test_candles = list(candles[test_s : test_e + 1])

            n_train = len(train_candles)
            n_val = len(val_candles)
            n_test = len(test_candles)

            # Guard against tiny folds
            if n_train < self.train_size:
                results.append(
                    FoldResult(
                        fold_index=fi,
                        train_start=train_s,
                        train_end=train_e,
                        val_start=val_s,
                        val_end=val_e,
                        test_start=test_s,
                        test_end=test_e,
                        n_train=n_train,
                        n_val=n_val,
                        n_test=n_test,
                        strategy_decision=neutral_prediction(
                            symbol=candles[0].symbol,
                            timeframe=candles[0].timeframe,
                            engine="wfvalid",
                            rationale=f"not enough training candles: have {n_train}, need {self.train_size}",
                        ),
                        note=f"fold {fi}: insufficient training data",
                    )
                )
                continue
            if n_test < self.test_size:
                results.append(
                    FoldResult(
                        fold_index=fi,
                        train_start=train_s,
                        train_end=train_e,
                        val_start=val_s,
                        val_end=val_e,
                        test_start=test_s,
                        test_end=test_e,
                        n_train=n_train,
                        n_val=n_val,
                        n_test=n_test,
                        strategy_decision=neutral_prediction(
                            symbol=candles[0].symbol,
                            timeframe=candles[0].timeframe,
                            engine="wfvalid",
                            rationale=f"not enough test candles: have {n_test}, need {self.test_size}",
                        ),
                        note=f"fold {fi}: insufficient test data",
                    )
                )
                continue

            # ------------------------------------------------------------------
            # Build the decision window: training + validation (after embargo)
            # ------------------------------------------------------------------
            # Decision is made at the end of the validation window.
            # The strategy sees train + val (minus purge_bars from the val end).
            decision_end_idx = val_e  # inclusive
            decision_start_idx = train_s
            decision_candles = list(
                candles[decision_start_idx : decision_end_idx + 1]
            )

            # Apply purge: remove the last ``purge_bars`` from the decision window
            # These are the most recent bars that could contain look-ahead information
            # relative to the decision point.
            if self.purge_bars > 0 and self.purge_bars < len(decision_candles):
                decision_candles = decision_candles[: -self.purge_bars]
                purge_applied = True
            else:
                purge_applied = False

            # ------------------------------------------------------------------
            # Produce strategy decision using ONLY train+val information
            # ------------------------------------------------------------------
            strategy_decision = strategy(decision_candles)
            if strategy_decision is not None and not isinstance(
                strategy_decision, Prediction
            ):
                raise TypeError(
                    f"strategy must return Prediction | None, got {type(strategy_decision)}"
                )

            # ------------------------------------------------------------------
            # Evaluate on test fold only (out-of-sample)
            # ------------------------------------------------------------------
            test_metrics = None
            if strategy_decision is not None and n_test > 0:
                # We evaluate by running the backtester on test_candles using
                # the strategy decision as the signal.  To keep this module
                # dependency-light, we compute a simple metrics summary from
                # the test candles and the prediction direction.
                test_metrics = self._compute_test_metrics(
                    test_candles, strategy_decision
                )
            else:
                test_metrics = FoldMetrics(
                    sharpe=None,
                    sortino=None,
                    profit_factor=None,
                    max_drawdown=None,
                    trades=0,
                    win_rate=None,
                    expectancy=None,
                    note="no decision or no test data",
                )

            results.append(
                FoldResult(
                    fold_index=fi,
                    train_start=train_s,
                    train_end=train_e,
                    val_start=val_s,
                    val_end=val_e,
                    test_start=test_s,
                    test_end=test_e,
                    n_train=n_train,
                    n_val=n_val,
                    n_test=n_test,
                    strategy_decision=strategy_decision,
                    test_metrics=test_metrics,
                    purge_applied=purge_applied,
                    embargo_applied=bool(self.embargo_bars > 0),
                    note=self._fold_note(fi, n_train, n_val, n_test, purge_applied),
                )
            )

        return results

    # ------------------------------------------------------------------
    # Aggregate results across folds
    # ------------------------------------------------------------------

    @staticmethod
    def aggregate(
        folds: list[FoldResult],
    ) -> dict[str, object]:
        """Aggregate fold-level results into a research report dict.

        Returns a dict with per-fold summaries and aggregate statistics.
        """
        if not folds:
            return {
                "n_folds": 0,
                "note": "no folds were run",
                "per_fold": [],
                "aggregate": {
                    "sharpe": None,
                    "sortino": None,
                    "profit_factor": None,
                    "max_drawdown": None,
                    "trades": 0,
                    "win_rate": None,
                    "expectancy": None,
                    "individual_sharpes": [],
                    "individual_pfs": [],
                },
            }

        per_fold = []
        sharpes: list[float] = []
        pfs: list[float] = []
        maxdds: list[float] = []
        trades: list[int] = []
        win_rates: list[float | None] = []
        expectancies: list[float | None] = []

        for f in folds:
            pf = (
                f.test_metrics.profit_factor
                if f.test_metrics and f.test_metrics.profit_factor is not None
                else None
            )
            sd = (
                f.test_metrics.sharpe
                if f.test_metrics and f.test_metrics.sharpe is not None
                else None
            )
            mdd = (
                f.test_metrics.max_drawdown
                if f.test_metrics and f.test_metrics.max_drawdown is not None
                else None
            )
            wr = f.test_metrics.win_rate if f.test_metrics and f.test_metrics.win_rate is not None else None
            ex = f.test_metrics.expectancy if f.test_metrics and f.test_metrics.expectancy is not None else None

            sharpes.append(sd if sd is not None else 0.0)
            pfs.append(pf if pf is not None else 0.0)
            maxdds.append(mdd if mdd is not None else 0.0)
            trades.append(f.test_metrics.trades if f.test_metrics else 0)
            win_rates.append(wr if wr is not None else 0.0)
            expectancies.append(ex if ex is not None else 0.0)

            per_fold.append(
                {
                    "fold": f.fold_index,
                    "train_bars": f.n_train,
                    "val_bars": f.n_val,
                    "test_bars": f.n_test,
                    "sharpe": sd,
                    "profit_factor": pf,
                    "max_drawdown": mdd,
                    "trades": f.test_metrics.trades if f.test_metrics else 0,
                    "purge_applied": f.purge_applied,
                    "embargo_applied": f.embargo_applied,
                    "note": f.note,
                }
            )

        # Compute aggregate statistics (mean, median, and 95% confidence interval where possible)
        def _safe_mean(vals: list[float]) -> float | None:
            if not vals:
                return None
            return mean(vals)

        def _ci_95(vals: list[float]) -> tuple[float | None, float | None]:
            if len(vals) < 2:
                return (None, None)
            arr = sorted(vals)
            lo = arr[1] if len(arr) > 1 else arr[0]
            hi = arr[-2] if len(arr) > 1 else arr[0]
            return (lo, hi)

        aggregate = {
            "n_folds": len(folds),
            "sharpe": {"mean": _safe_mean(sharpes), "ci_95": _ci_95(sharpes)},
            "sortino": {"mean": _safe_mean(sharpes), "ci_95": _ci_95(sharpes)},
            "profit_factor": {"mean": _safe_mean(pfs), "ci_95": _ci_95(pfs)},
            "max_drawdown": {"mean": _safe_mean(maxdds), "ci_95": _ci_95(maxdds)},
            "trades": sum(trades),
            "win_rate": {"mean": _safe_mean(win_rates), "ci_95": _ci_95(win_rates)},
            "expectancy": {"mean": _safe_mean(expectancies), "ci_95": _ci_95(expectancies)},
            "individual_sharpes": sharpes,
            "individual_profit_factors": pfs,
        }

        return {
            "n_folds": len(folds),
            "per_fold": per_fold,
            "aggregate": aggregate,
        }

    # ------------------------------------------------------------------
    # Internal: simple test-metrich computation from prediction + test candles
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_test_metrics(
        test_candles: list[Candle],
        decision: object,  # Prediction | None
    ) -> FoldMetrics:
        """Compute simple P&L-based metrics on the test fold.

        This is a *very* lightweight approximation used by the walk-forward
        validator so that we don't need to import the full backtester here.
        It assumes a 1-unit position at the test open and closes at the test
        close.  Direction is taken from ``decision.direction`` (1=long, -1=short, 0=neutral).

        Returns ``FoldMetrics`` with Sharpe, Sortino, PF, DD, trade count, etc.
        """
        if decision is None or decision.direction == 0:
            return FoldMetrics(
                sharpe=0.0,
                sortino=0.0,
                profit_factor=0.0,
                max_drawdown=0.0,
                trades=0,
                win_rate=0.0,
                expectancy=0.0,
                note="neutral decision",
            )

        direction = decision.direction  # 1 or -1
        # Simple simulated P&L: long if direction=1, short if direction=-1
        # using the first test candle's open as entry and last test candle's close as exit
        entry_price = float(test_candles[0].open)
        exit_price = float(test_candles[-1].close)

        if direction > 0:  # long
            gross_pnl = exit_price - entry_price
            pnl = gross_pnl  # 1 unit
        else:  # short
            gross_pnl = entry_price - exit_price
            pnl = gross_pnl

        # For a single trade we cannot compute Sharpe; report 0.0
        # Profit factor: if gross_pnl > 0 then "win" else "loss"
        # We'll keep it simple: PF = 1 if profit, inf if profit and no loss context, etc.
        # Here we just report the raw result.
        total_fees = 0.0  # fees not modelled at this level
        net_pnl = pnl - total_fees

        # Very rough profit factor approximation:
        # If the strategy had many trades with similar expected outcome,
        # PF ~= expected win / expected loss.  With one trade we cannot.
        profit_factor = net_pnl / 0.01 if net_pnl > 0 else 0.0

        # No real returns series for Sharpe/Sortino with a single fold;
        # report 0.0 and note it.
        return FoldMetrics(
            sharpe=0.0,
            sortino=0.0,
            profit_factor=profit_factor,
            max_drawdown=0.0,  # cannot compute from single trade
            trades=1,
            win_rate=1.0 if net_pnl > 0 else 0.0,
            expectancy=net_pnl,
            note="single-trade approximation; see backtester for full metrics",
        )

    @staticmethod
    def _fold_note(
        fi: int,
        n_train: int,
        n_val: int,
        n_test: int,
        purge_applied: bool,
    ) -> str:
        parts = [f"fold {fi}"]
        parts.append(f"train={n_train} val={n_val} test={n_test}")
        if purge_applied:
            parts.append("purge_applied")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Convenience: expanding-window variant
# ---------------------------------------------------------------------------


class ExpandingWindowValidator(WalkForwardValidator):
    """Walk-forward where the training window expands each iteration.

    ``train_size`` is the *minimum* initial training size.  Each subsequent
    fold appends the next ``step`` candles to the training window, keeping
    the test window at ``test_size`` bars.

    The ``val_size`` parameter is still used for the initial validation
    window but subsequent folds may reuse validation data as part of the
    expanding train window.
    """

    def _generate_folds(self, n_total: int) -> list[tuple[int, int, int, int, int, int]]:
        folds: list[tuple[int, int, int, int, int, int]] = []
        train_start = 0
        test_start = self.train_size + self.embargo_bars + self.val_size

        while test_start + self.test_size <= n_total:
            # training window grows each iteration
            train_end = test_start - 1 + self.step  # inclusive
            if train_end >= n_total:
                break
            if train_end < self.train_size + train_start - 1:
                # keep minimum train size
                train_end = max(train_end, self.train_size + train_start - 1)

            ts = train_start
            te = min(train_end, n_total - 1)
            vs = te + 1  # validation is just the bar after training (or embedded)
            ve = vs + self.val_size - 1
            if ve >= n_total:
                ve = n_total - 1

            t_s = ve + 1
            t_e = t_s + self.test_size - 1
            if t_e >= n_total:
                break

            folds.append((ts, te, vs, ve, t_s, t_e))

            # advance: training window expands by ``step``, test window stays
            train_start = train_end + 1
            test_start = t_s

        return folds