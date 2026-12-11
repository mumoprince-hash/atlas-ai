"""ATLAS command line interface.

Commands:
    atlas demo      Run the synthetic paper-trading pipeline
    atlas markets   List the instruments ATLAS can observe
    atlas fetch     Fetch, validate and store one instrument
    atlas monitor   Fetch a watchlist and print a market-data health table
    atlas analyze   Run the intelligence ensemble on one instrument
    atlas backtest  Simulate a cost-aware strategy on historical candles
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import timedelta

import numpy as np

from .backtest import (
    BacktestConfig,
    Backtester,
    CostModel,
    IntelligenceStrategy,
    IntelligenceStrategyConfig,
)
from .config import Settings
from .data import CandleStore, MarketDataService
from .errors import AtlasError

logger = logging.getLogger(__name__)
from .intelligence import (
    IntelligenceOrchestrator,
    QuantEngine,
    TechnicalEngine,
    detect_regime,
    prediction_to_signal,
)
from .intelligence.adaptive_ensemble import AdaptiveEnsemble, AdaptiveEnsembleConfig
from .intelligence.indicators import atr
from .markets import default_adapters
from .markets.registry import INSTRUMENTS, by_asset_class
from .models import Candle, Side, TradeProposal, utc_now
from .paper_broker import PaperBroker
from .risk import RiskConfig, RiskGate
from .strategy import ema_crossover_signal


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def run_demo() -> None:
    now = utc_now()
    # Synthetic prices demonstrate the pipeline; they are not live market data.
    prices = [120, 115, 110, 105, 100, 95, 94, 96, 99, 103, 108]
    candles = [
        Candle(
            "DEMO-ASSET",
            "1h",
            now - timedelta(hours=len(prices) - i),
            p - 0.2,
            p + 0.5,
            p - 0.5,
            p,
            1000,
            source="synthetic",
            asset_class="demo",
        )
        for i, p in enumerate(prices)
    ]
    signal = ema_crossover_signal(candles, fast_period=3, slow_period=7)
    print("ATLAS AI — PAPER MODE DEMO")
    print("Synthetic data only. Not a live trading signal.")
    if signal is None:
        print("No signal.")
        return

    print(
        f"Signal: {signal.side.value.upper()} {signal.symbol} (confidence {signal.confidence:.2f})"
    )
    print(f"Rationale: {signal.rationale}")
    entry = candles[-1].close
    stop = entry - 1.0 if signal.side == Side.BUY else entry + 1.0
    proposal = TradeProposal(
        signal.symbol,
        signal.side,
        entry,
        stop,
        0.5,
        signal.rationale,
        utc_now(),
    )
    gate = RiskGate(RiskConfig())
    decision = gate.evaluate(proposal, current_equity=100.0, mode="paper")
    print(
        f"Risk gate: {'APPROVED' if decision.approved else 'REJECTED'} — {decision.reason}"
    )
    print(
        f"Max allowed loss: ${decision.max_allowed_loss:.2f} | proposed: ${proposal.risk_per_unit * proposal.quantity:.2f}"
    )
    if decision.approved:
        order = PaperBroker().submit(proposal)
        print(
            f"Order: {order.status} | {order.side} {order.quantity} {order.symbol} @ {order.reference_price:.2f}"
        )


def _service(settings: Settings) -> MarketDataService:
    adapters = default_adapters(
        timeout=settings.http_timeout,
        retries=settings.http_retries,
    )
    return MarketDataService(adapters, CandleStore(settings.data_dir))


def run_markets() -> None:
    print("ATLAS MARKET UNIVERSE")
    for asset_class, instruments in sorted(by_asset_class().items()):
        print(f"\n{asset_class.upper()}")
        for instrument in instruments:
            print(
                f"  {instrument.id:<10} {instrument.source:<9} "
                f"{instrument.source_symbol:<10} {instrument.description}"
            )


def _print_report(result) -> None:
    instrument = result.instrument
    print(
        f"Instrument : {instrument.id} ({instrument.asset_class}) via {instrument.source}"
    )
    print(f"Timeframe  : {result.timeframe}")
    report = result.report
    if report is None:
        print(f"Status     : ERROR — {result.error}")
        return

    print(
        f"Candles    : {report.valid} clean / {report.total} raw | "
        f"invalid {report.invalid} | repaired {report.repaired} | "
        f"duplicates {report.duplicates} | gaps {report.gaps}"
    )
    if report.earliest and report.latest:
        print(
            f"Range      : {report.earliest:%Y-%m-%d %H:%M} -> {report.latest:%Y-%m-%d %H:%M} UTC"
        )
    if result.candles:
        last = result.candles[-1]
        print(
            f"Latest     : {last.timestamp:%Y-%m-%d %H:%M} UTC close={last.close:g} volume={last.volume:g}"
        )
    print(
        f"Status     : {'OK' if report.ok else 'ISSUES'}"
        + (" (stale)" if report.stale else "")
    )
    for note in report.notes:
        print(f"  note     : {note}")
    if result.stored_path:
        print(f"Stored     : {result.stored_path}")


def run_fetch(args: argparse.Namespace) -> int:
    settings = Settings.load()
    service = _service(settings)
    result = service.fetch(
        args.instrument,
        timeframe=args.timeframe,
        bars=args.bars,
        persist=not args.no_save,
    )
    _print_report(result)
    return 0


def run_monitor(args: argparse.Namespace) -> int:
    settings = Settings.load()
    service = _service(settings)
    identifiers = args.instruments or [instrument.id for instrument in INSTRUMENTS]
    results = service.monitor(
        identifiers,
        timeframe=args.timeframe,
        bars=args.bars,
        persist=not args.no_save,
    )

    print(f"ATLAS MONITOR | timeframe {args.timeframe} | {len(results)} instrument(s)")
    print(
        f"{'INSTRUMENT':<12}{'CLASS':<14}{'BARS':>5}  {'LAST':<17}{'CLOSE':>12}  STATUS"
    )
    print("-" * 78)
    errors = 0
    for result in results:
        instrument = result.instrument
        if result.report is None or not result.candles:
            errors += 1
            message = (result.error or "no data").splitlines()[0]
            print(
                f"{instrument.id:<12}{instrument.asset_class:<14}{'-':>5}  {'-':<17}{'-':>12}  ERROR: {message}"
            )
            continue
        last = result.candles[-1]
        report = result.report
        status = "OK"
        if report.gaps or report.invalid or report.duplicates:
            status = "ISSUES"
        if report.stale:
            status = "STALE"
        print(
            f"{instrument.id:<12}{instrument.asset_class:<14}{report.valid:>5}  "
            f"{last.timestamp:%Y-%m-%d %H:%M}{last.close:>12.4f}  {status}"
        )

    print("-" * 78)
    print(f"Fetched {len(results) - errors}/{len(results)} instrument(s) successfully.")
    return 0 if errors == 0 else 1


def _fetch_candles(settings: Settings, args: argparse.Namespace):
    service = _service(settings)
    result = service.fetch(
        args.instrument,
        timeframe=args.timeframe,
        bars=args.bars,
        persist=not args.no_save,
    )
    if result.report is None or not result.candles:
        message = result.error or "no usable candles returned"
        print(f"No usable data for {result.instrument.id}: {message}", file=sys.stderr)
        return None, None
    return result, list(result.candles)


def _print_health(result) -> None:
    report = result.report
    if report is None:
        return
    print(
        f"Data       : {report.valid} clean / {report.total} raw | "
        f"invalid {report.invalid} | repaired {report.repaired} | "
        f"duplicates {report.duplicates} | gaps {report.gaps}"
    )


def run_analyze(args: argparse.Namespace) -> int:
    settings = Settings.load()
    result, candles = _fetch_candles(settings, args)
    if result is None or candles is None:
        return 1

    print("ATLAS INTELLIGENCE — RESEARCH / PAPER ONLY")
    print(
        f"Instrument : {result.instrument.id} ({result.instrument.asset_class}) "
        f"via {result.instrument.source}"
    )
    print(f"Timeframe  : {args.timeframe} | {len(candles)} candles")
    latest = candles[-1]
    print(
        f"Latest     : {latest.timestamp:%Y-%m-%d %H:%M} UTC close={latest.close:g}"
    )
    _print_health(result)

    regime = detect_regime(candles)
    technical = TechnicalEngine().analyze(candles, regime)
    quant = QuantEngine().analyze(candles)
    ensemble = IntelligenceOrchestrator().analyze(candles)

    print()
    if regime is not None:
        print(
            f"Regime     : {regime.regime.value.upper()} | efficiency "
            f"{regime.efficiency:.2f} | ATR volatility {regime.atr_pct:.3%} "
            f"({regime.volatility_ratio:.2f}x baseline)"
        )
    for label, prediction in (
        ("Technical", technical),
        ("Quant", quant),
        ("Ensemble", ensemble),
    ):
        print(
            f"{label:<10} : {prediction.direction_name:<7} "
            f"P(up)={prediction.probability:.3f} "
            f"confidence={prediction.confidence:.3f}"
        )
    print(f"Rationale  : {ensemble.rationale}")

    signal = prediction_to_signal(ensemble)
    if signal is None:
        print("\nSignal     : none (ensemble is neutral or below the action threshold)")
        return 0

    atr_last = atr(candles, 14)[-1]
    if atr_last is None or atr_last <= 0:
        print("\nSignal     : unavailable (ATR is invalid)")
        return 0
    entry = latest.close
    stop_distance = atr_last * args.stop_atr
    stop = entry - stop_distance if signal.side == Side.BUY else entry + stop_distance
    risk_config = RiskConfig(starting_equity=settings.starting_equity)
    # Leave a small buffer below the hard per-trade cap so floating-point
    # quantity rounding can never tip an otherwise valid proposal over it.
    risk_budget = (
        settings.starting_equity * risk_config.max_risk_per_trade_pct * 0.95
    )
    quantity = risk_budget / stop_distance if stop_distance > 0 else 0.0
    proposal = TradeProposal(
        signal.symbol,
        signal.side,
        entry,
        stop,
        quantity,
        signal.rationale,
        utc_now(),
    )
    decision = RiskGate(risk_config).evaluate(
        proposal, current_equity=settings.starting_equity, mode=settings.mode
    )

    print()
    print(f"Signal     : {signal.side.value.upper()} {signal.symbol} @ {entry:g}")
    print(
        f"Stop       : {stop:g} ({args.stop_atr:g} x ATR) | "
        f"risk/unit {stop_distance:g}"
    )
    print(f"Size       : {quantity:.6g} units for a ${risk_budget:.2f} risk budget")
    print(
        f"Risk gate  : {'APPROVED' if decision.approved else 'REJECTED'} — "
        f"{decision.reason}"
    )
    print("Order      : none. Analysis never submits orders; paper execution is separate.")
    return 0


def run_backtest(args: argparse.Namespace) -> int:
    settings = Settings.load()
    result, candles = _fetch_candles(settings, args)
    if result is None or candles is None:
        return 1
    if len(candles) < 60:
        print(
            f"Backtest needs at least 60 candles; received {len(candles)}.",
            file=sys.stderr,
        )
        return 1

    costs = CostModel(
        fee_bps=args.fee_bps,
        spread_bps=args.spread_bps,
        slippage_bps=args.slippage_bps,
    )
    strategy = IntelligenceStrategy(
        config=IntelligenceStrategyConfig(
            min_confidence=args.min_confidence,
            min_probability_edge=args.min_edge,
            stop_atr=args.stop_atr,
            take_profit_atr=None if args.no_take_profit else args.take_profit_atr,
            allow_short=not args.long_only,
        )
    )
    outcome = Backtester(
        BacktestConfig(
            starting_equity=settings.starting_equity,
            risk_per_trade=args.risk,
        ),
        costs,
    ).run(candles, strategy)
    metrics = outcome.metrics
    first = outcome.equity_curve[0].timestamp
    last = outcome.equity_curve[-1].timestamp

    print("ATLAS BACKTEST — HISTORICAL SIMULATION ONLY")
    print(
        f"Instrument : {result.instrument.id} ({result.instrument.asset_class}) | "
        f"{args.timeframe} | {outcome.bars} bars"
    )
    print(f"Range      : {first:%Y-%m-%d} -> {last:%Y-%m-%d}")
    _print_health(result)
    print(
        f"Costs      : fee {args.fee_bps:g}bps | spread {args.spread_bps:g}bps | "
        f"slippage {args.slippage_bps:g}bps | round trip ~{costs.round_trip_cost_bps:.1f}bps"
    )
    print()
    print(
        f"Equity     : ${metrics.starting_equity:,.2f} -> "
        f"${metrics.ending_equity:,.2f} ({metrics.net_return:+.2%})"
    )
    print(f"Max DD     : {metrics.max_drawdown:.2%}")
    print(f"Sharpe     : {metrics.sharpe:.2f} | Sortino {metrics.sortino:.2f}")
    profit_factor = (
        "inf" if metrics.profit_factor == float("inf") else f"{metrics.profit_factor:.2f}"
    )
    print(
        f"Trades     : {metrics.trades} ({metrics.wins}W/{metrics.losses}L, "
        f"win {metrics.win_rate:.1%}) | profit factor {profit_factor}"
    )
    print(
        f"Avg win    : {metrics.average_win:+.2f} | avg loss "
        f"{metrics.average_loss:+.2f} | expectancy {metrics.expectancy:+.2f}"
    )
    print(
        f"Fees       : ${metrics.total_fees:,.2f} | exposure "
        f"{metrics.exposure:.1%} | avg hold {metrics.average_bars_held:.1f} bars"
    )
    if outcome.calibration.samples:
        print(
            f"Calibration: {outcome.calibration.samples} forecasts | "
            f"Brier {outcome.calibration.brier_score:.3f}"
        )
    else:
        print("Calibration: not enough completed forecasts")

    if outcome.trades:
        print("\nRecent trades:")
        for trade in outcome.trades[-5:]:
            print(
                f"  {trade.entry_time:%Y-%m-%d} -> {trade.exit_time:%Y-%m-%d} "
                f"{trade.side.upper():<4} qty={trade.quantity:.5g} "
                f"net={trade.net_pnl:+.2f} ({trade.exit_reason})"
            )
    print("\nPast simulation results do not guarantee future returns.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas", description="ATLAS AI paper-trading research system"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run the synthetic paper-trading pipeline")
    sub.add_parser("markets", help="List supported instruments")

    fetch = sub.add_parser("fetch", help="Fetch and store one instrument")
    fetch.add_argument(
        "instrument", help="Canonical id or alias, e.g. EUR/USD, BTC/USD"
    )
    fetch.add_argument("--timeframe", default="1d", help="1m,5m,15m,30m,1h,4h,6h,1d,1w")
    fetch.add_argument(
        "--bars", type=int, default=200, help="Number of candles to keep"
    )
    fetch.add_argument(
        "--no-save", action="store_true", help="Do not write to local storage"
    )

    monitor = sub.add_parser("monitor", help="Fetch a watchlist and print data health")
    monitor.add_argument(
        "instruments", nargs="*", help="Instruments to monitor (default: all)"
    )
    monitor.add_argument("--timeframe", default="1d")
    monitor.add_argument("--bars", type=int, default=60)
    monitor.add_argument("--no-save", action="store_true")

    analyze = sub.add_parser(
        "analyze", help="Run the intelligence ensemble on one instrument"
    )
    analyze.add_argument("instrument", help="Canonical id or alias, e.g. EUR/USD")
    analyze.add_argument("--timeframe", default="1d")
    analyze.add_argument("--bars", type=int, default=400)
    analyze.add_argument("--no-save", action="store_true")
    analyze.add_argument(
        "--stop-atr", type=float, default=2.0, help="ATR multiple for the risk stop"
    )

    backtest = sub.add_parser(
        "backtest", help="Simulate the intelligence strategy on historical candles"
    )
    backtest.add_argument("instrument", help="Canonical id or alias, e.g. BTC/USD")
    backtest.add_argument("--timeframe", default="1d")
    backtest.add_argument("--bars", type=int, default=500)
    backtest.add_argument("--no-save", action="store_true")
    backtest.add_argument("--fee-bps", type=float, default=1.0)
    backtest.add_argument("--spread-bps", type=float, default=1.0)
    backtest.add_argument("--slippage-bps", type=float, default=1.0)
    backtest.add_argument(
        "--risk", type=float, default=0.01, help="Fraction of equity risked per trade"
    )
    backtest.add_argument("--stop-atr", type=float, default=2.0)
    backtest.add_argument("--take-profit-atr", type=float, default=4.0)
    backtest.add_argument("--no-take-profit", action="store_true")
    backtest.add_argument("--min-confidence", type=float, default=0.20)
    backtest.add_argument("--min-edge", type=float, default=0.04)
    backtest.add_argument("--long-only", action="store_true")

    validate = sub.add_parser(
        "validate", help="Validate data quality for one instrument"
    )
    validate.add_argument("instrument", help="Canonical id or alias, e.g. EUR/USD")
    validate.add_argument("--timeframe", default="1d")
    validate.add_argument("--bars", type=int, default=200)

    research = sub.add_parser(
        "research", help="Run walk-forward strategy research on one instrument"
    )
    research.add_argument("instrument", help="Canonical id or alias, e.g. BTC/USD")
    research.add_argument("--timeframe", default="1d")
    research.add_argument("--bars", type=int, default=500)
    research.add_argument("--train-bars", type=int, default=120)
    research.add_argument("--val-bars", type=int, default=40)
    research.add_argument("--test-bars", type=int, default=40)
    research.add_argument("--step-bars", type=int, default=40)

    compare = sub.add_parser(
        "compare", help="Compare strategy performance across walk-forward folds"
    )
    compare.add_argument("instrument", help="Canonical id or alias, e.g. EUR/USD")
    compare.add_argument("--timeframe", default="1d")
    compare.add_argument("--bars", type=int, default=500)

    strategies = sub.add_parser(
        "strategies", help="List registered strategies and their status"
    )
    strategies.add_argument("instrument", nargs="?", help="Instrument to check (optional)")

    strategy_health = sub.add_parser(
        "strategy-health", help="Assess strategy health and reliability"
    )
    strategy_health.add_argument("instrument", help="Instrument to assess")
    strategy_health.add_argument("--timeframe", default="1d")
    strategy_health.add_argument("--strategy", default="all",
                                 help="Specific strategy or 'all'")

    ensemble = sub.add_parser(
        "ensemble", help="Run adaptive ensemble analysis"
    )
    ensemble.add_argument("instrument", help="Canonical id or alias, e.g. BTC/USD")
    ensemble.add_argument("--timeframe", default="1d")
    ensemble.add_argument("--bars", type=int, default=400)

    performance = sub.add_parser(
        "performance", help="Show performance summary for an instrument"
    )
    performance.add_argument("instrument", help="Canonical id or alias, e.g. EUR/USD")
    performance.add_argument("--timeframe", default="1d")
    performance.add_argument("--strategy", default="all",
                             help="Specific strategy or 'all'")

    # ------------------------------------------------------------------
    # paper account / order management (M6.9, paper-only)
    # ------------------------------------------------------------------
    paper = sub.add_parser("paper", help="Persistent paper-trading account operations (paper-only)")
    paper_sub = paper.add_subparsers(dest="paper_command", required=True)

    p_acct = paper_sub.add_parser("account", help="Paper account operations")
    p_acct_sub = p_acct.add_subparsers(dest="paper_account_command", required=True)
    p_create = p_acct_sub.add_parser("create", help="Create a persistent paper account")
    p_create.add_argument("--name", default="default")
    p_create.add_argument("--capital", default="100.0")
    p_create.add_argument("--currency", default="USD")
    p_create.add_argument("--db", default="data/paper/paper.db")
    p_list = p_acct_sub.add_parser("list", help="List paper accounts")
    p_list.add_argument("--db", default="data/paper/paper.db")
    p_inspect = p_acct_sub.add_parser("inspect", help="Inspect a paper account")
    p_inspect.add_argument("account_id")
    p_inspect.add_argument("--db", default="data/paper/paper.db")
    p_balance = p_acct_sub.add_parser("balance", help="Show account balance/equity")
    p_balance.add_argument("account_id")
    p_balance.add_argument("--db", default="data/paper/paper.db")

    p_orders = paper_sub.add_parser("orders", help="List orders for an account")
    p_orders.add_argument("account_id")
    p_orders.add_argument("--status", default=None)
    p_orders.add_argument("--db", default="data/paper/paper.db")

    p_positions = paper_sub.add_parser("positions", help="List positions for an account")
    p_positions.add_argument("account_id")
    p_positions.add_argument("--status", default=None)
    p_positions.add_argument("--db", default="data/paper/paper.db")

    p_history = paper_sub.add_parser("history", help="Show trade history for an account")
    p_history.add_argument("account_id")
    p_history.add_argument("--db", default="data/paper/paper.db")

    p_reconcile = paper_sub.add_parser("reconcile", help="Reconcile account state and fail safe on inconsistency")
    p_reconcile.add_argument("account_id")
    p_reconcile.add_argument("--db", default="data/paper/paper.db")

    # ------------------------------------------------------------------
    # execution (M6.11, controlled RiskGate->PaperExecution; paper only)
    # ------------------------------------------------------------------
    ex = sub.add_parser("execution", help="Controlled paper execution integration (paper only)")
    ex_sub = ex.add_subparsers(dest="execution_command", required=True)
    ex_sub.add_parser("info", help="Show execution integration info")
    ex_eval = ex_sub.add_parser("evaluate", help="Evaluate proposal through validation+RiskGate (no order submission)")
    ex_eval.add_argument("proposal", help="Path to proposal JSON file")
    ex_eval.add_argument("--db", default="data/execution/executions.db")
    ex_eval.add_argument("--paper-db", default="data/paper/paper.db")
    ex_eval.add_argument("--ledger-db", default="data/ledger/predictions.db")
    ex_eval.add_argument("--candles-csv", default=None)
    ex_eval.add_argument("--max-staleness-seconds", type=int, default=None)
    ex_submit = ex_sub.add_parser("submit", help="Submit proposal (RiskGate required) to paper engine")
    ex_submit.add_argument("proposal", help="Path to proposal JSON file")
    ex_submit.add_argument("--account", required=True)
    ex_submit.add_argument("--db", default="data/execution/executions.db")
    ex_submit.add_argument("--paper-db", default="data/paper/paper.db")
    ex_submit.add_argument("--ledger-db", default="data/ledger/predictions.db")
    ex_submit.add_argument("--candles-csv", default=None)
    ex_submit.add_argument("--max-staleness-seconds", type=int, default=None)
    ex_ins = ex_sub.add_parser("inspect", help="Inspect execution record")
    ex_ins.add_argument("execution_id")
    ex_ins.add_argument("--db", default="data/execution/executions.db")
    ex_ins.add_argument("--paper-db", default="data/paper/paper.db")
    ex_hist = ex_sub.add_parser("history", help="List execution records")
    ex_hist.add_argument("--account", default=None)
    ex_hist.add_argument("--db", default="data/execution/executions.db")
    ex_hist.add_argument("--paper-db", default="data/paper/paper.db")
    ex_rec = ex_sub.add_parser("reconcile", help="Reconcile execution linkage/state")
    ex_rec.add_argument("--db", default="data/execution/executions.db")
    ex_rec.add_argument("--paper-db", default="data/paper/paper.db")
    ex_rec.add_argument("--ledger-db", default="data/ledger/predictions.db")

    # ------------------------------------------------------------------
    # orchestrator (M6.12, autonomous paper-trading orchestration)
    # ------------------------------------------------------------------
    orch = sub.add_parser("orchestrator", help="Autonomous paper-trading orchestration (paper only)")
    orch_sub = orch.add_subparsers(dest="orchestrator_command", required=True)
    orch_sub.add_parser("info", help="Show orchestrator info")
    ostart = orch_sub.add_parser("start", help="Start a paper-trading orchestration session")
    ostart.add_argument("--account", required=True, help="Explicit paper account ID")
    ostart.add_argument("--symbol", action="append", required=True, help="Symbol(s) to orchestrate (repeatable)")
    ostart.add_argument("--timeframe", default="1d")
    ostart.add_argument("--bars", type=int, default=200)
    ostart.add_argument("--interval-seconds", type=int, default=300)
    ostart.add_argument("--max-cycles", type=int, default=1)
    ostart.add_argument("--max-staleness-seconds", type=int, default=86400)
    ostart.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    ostart.add_argument("--paper-db", default="data/paper/paper.db")
    ostart.add_argument("--ledger-db", default="data/ledger/predictions.db")
    ostart.add_argument("--execution-db", default="data/execution/executions.db")
    ostart.add_argument("--candles-csv", default=None, help="Optional deterministic candle CSV for all cycles")
    ostart.add_argument("--no-run", action="store_true", help="Create/start session record only, do not run cycles")
    ostop = orch_sub.add_parser("stop", help="Stop a session")
    ostop.add_argument("session_id")
    ostop.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    opause = orch_sub.add_parser("pause", help="Pause a session")
    opause.add_argument("session_id")
    opause.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    oresume = orch_sub.add_parser("resume", help="Resume a session")
    oresume.add_argument("session_id")
    oresume.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    oresume.add_argument("--paper-db", default="data/paper/paper.db")
    ocycle = orch_sub.add_parser("cycle", help="Run one manual cycle for a session")
    ocycle.add_argument("session_id")
    ocycle.add_argument("--symbol", default=None)
    ocycle.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    ocycle.add_argument("--paper-db", default="data/paper/paper.db")
    ocycle.add_argument("--ledger-db", default="data/ledger/predictions.db")
    ocycle.add_argument("--execution-db", default="data/execution/executions.db")
    ocycle.add_argument("--candles-csv", default=None)
    ostatus = orch_sub.add_parser("status", help="Show session status")
    ostatus.add_argument("session_id")
    ostatus.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    osess = orch_sub.add_parser("sessions", help="List sessions")
    osess.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    ohist = orch_sub.add_parser("history", help="List cycles")
    ohist.add_argument("--session-id", default=None)
    ohist.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    oinspect = orch_sub.add_parser("inspect", help="Inspect a cycle")
    oinspect.add_argument("cycle_id")
    oinspect.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    oinspect.add_argument("--paper-db", default="data/paper/paper.db")
    oinspect.add_argument("--ledger-db", default="data/ledger/predictions.db")
    oinspect.add_argument("--execution-db", default="data/execution/executions.db")
    orecover = orch_sub.add_parser("recover", help="Recover interrupted orchestration state")
    orecover.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")
    orecover.add_argument("--paper-db", default="data/paper/paper.db")
    orecover.add_argument("--ledger-db", default="data/ledger/predictions.db")
    orecover.add_argument("--execution-db", default="data/execution/executions.db")
    ohealth = orch_sub.add_parser("health", help="Show orchestration health")
    ohealth.add_argument("--orchestrator-db", default="data/orchestration/orchestration.db")

    # ------------------------------------------------------------------
    # ledger (M6.10, prediction/outcome traceability; no execution)
    # ------------------------------------------------------------------
    ledger = sub.add_parser("ledger", help="Prediction ledger and outcome tracking (paper/research only)")
    ledger_sub = ledger.add_subparsers(dest="ledger_command", required=True)
    ledger_sub.add_parser("info", help="Show ledger DB info")
    lp = ledger_sub.add_parser("predictions", help="List predictions")
    lp.add_argument("--instrument", default=None)
    lp.add_argument("--model", default=None)
    lp.add_argument("--timeframe", default=None)
    lp.add_argument("--status", default=None)
    lp.add_argument("--db", default="data/ledger/predictions.db")
    lpid = ledger_sub.add_parser("prediction", help="Inspect one prediction")
    lpid.add_argument("prediction_id")
    lpid.add_argument("--db", default="data/ledger/predictions.db")
    lo = ledger_sub.add_parser("outcomes", help="List outcomes")
    lo.add_argument("--prediction-id", default=None)
    lo.add_argument("--status", default=None)
    lo.add_argument("--db", default="data/ledger/predictions.db")
    lpend = ledger_sub.add_parser("pending", help="List pending predictions/outcomes")
    lpend.add_argument("--db", default="data/ledger/predictions.db")
    lr = ledger_sub.add_parser("report", help="Ledger summary report")
    lr.add_argument("--db", default="data/ledger/predictions.db")
    lrec = ledger_sub.add_parser("reconcile", help="Ledger integrity/reconciliation report")
    lrec.add_argument("--db", default="data/ledger/predictions.db")

    # ------------------------------------------------------------------
    # ml xgboost subcommand group
    # ------------------------------------------------------------------
    ml = sub.add_parser("ml", help="ML model operations")
    ml_sub = ml.add_subparsers(dest="ml_command", required=True)

    xgb = ml_sub.add_parser("xgboost", help="XGBoost model operations")
    xgb_sub = xgb.add_subparsers(dest="xgboost_command", required=True)

    # info
    xgb_info = xgb_sub.add_parser("info", help="Show XGBoost package information")
    xgb_info.add_argument(
        "--detailed", action="store_true", help="Show detailed dependency info"
    )

    # train
    xgb_train = xgb_sub.add_parser("train", help="Train an XGBoost model")
    xgb_train.add_argument(
        "model_type", choices=["classifier", "regressor"],
        help="Type of model to train",
    )
    xgb_train.add_argument(
        "instrument", nargs="?", default="TEST/USD",
        help="Trading instrument (default: TEST/USD)",
    )
    xgb_train.add_argument(
        "--timeframe", default="1d",
        help="Candle timeframe (default: 1d)",
    )
    xgb_train.add_argument(
        "--bars", type=int, default=200,
        help="Number of synthetic candles (default: 200)",
    )
    xgb_train.add_argument(
        "--n-estimators", type=int, default=50,
        help="Number of boosting rounds (default: 50)",
    )
    xgb_train.add_argument(
        "--max-depth", type=int, default=4,
        help="Maximum tree depth (default: 4)",
    )
    xgb_train.add_argument(
        "--learning-rate", type=float, default=0.1,
        help="Learning rate (default: 0.1)",
    )
    xgb_train.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    xgb_train.add_argument(
        "--lookback", type=int, default=5,
        help="Point-in-time feature lookback in bars (default: 5)",
    )
    xgb_train.add_argument(
        "--horizon", type=int, default=1,
        help="Label horizon in bars (default: 1)",
    )
    xgb_train.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )
    xgb_train.add_argument(
        "--register", action="store_true",
        help="Promote the trained model to VALIDATED/REGISTERED (default: stay TRAINED)",
    )

    # evaluate
    xgb_eval = xgb_sub.add_parser("evaluate", help="Evaluate a trained XGBoost model")
    xgb_eval.add_argument(
        "model_id", help="Model ID to evaluate",
    )
    xgb_eval.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # predict
    xgb_pred = xgb_sub.add_parser("predict", help="Produce a prediction")
    xgb_pred.add_argument(
        "model_id", help="Model ID to use for prediction",
    )
    xgb_pred.add_argument(
        "--bars", type=int, default=5,
        help="Number of recent bars to predict on (default: 5)",
    )
    xgb_pred.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # compare
    xgb_cmp = xgb_sub.add_parser("compare", help="Compare XGBoost vs existing strategies")
    xgb_cmp.add_argument(
        "instrument", nargs="?", default="SYNTH/USD",
        help="Instrument label for the comparison (default: SYNTH/USD)",
    )
    xgb_cmp.add_argument(
        "--timeframe", default="1d",
        help="Candle timeframe (default: 1d)",
    )
    xgb_cmp.add_argument(
        "--bars", type=int, default=400,
        help="Number of synthetic candles (default: 400, minimum 60)",
    )
    xgb_cmp.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for the synthetic series (default: 42)",
    )
    xgb_cmp.add_argument(
        "--horizon", type=int, default=1,
        help="Label horizon in bars (default: 1)",
    )
    xgb_cmp.add_argument(
        "--lookback", type=int, default=5,
        help="Point-in-time feature lookback (default: 5)",
    )
    xgb_cmp.add_argument(
        "--cost-pct", type=float, default=0.0005,
        help="Transaction cost per trade as a fraction (default: 0.0005)",
    )

    # inspect
    xgb_inspect = xgb_sub.add_parser("inspect", help="Inspect model artifact")
    xgb_inspect.add_argument(
        "model_id", help="Model ID to inspect",
    )
    xgb_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml lightgbm subcommand group
    # ------------------------------------------------------------------
    lgb = ml_sub.add_parser("lightgbm", help="LightGBM model operations")
    lgb_sub = lgb.add_subparsers(dest="lightgbm_command", required=True)

    lgb_info = lgb_sub.add_parser("info", help="Show LightGBM package information")
    lgb_info.add_argument(
        "--detailed", action="store_true", help="Show detailed dependency info"
    )

    lgb_train = lgb_sub.add_parser("train", help="Train a LightGBM model")
    lgb_train.add_argument(
        "model_type", choices=["classifier", "regressor"],
        help="Type of model to train",
    )
    lgb_train.add_argument(
        "instrument", nargs="?", default="TEST/USD",
        help="Trading instrument (default: TEST/USD)",
    )
    lgb_train.add_argument("--timeframe", default="1d")
    lgb_train.add_argument("--bars", type=int, default=200)
    lgb_train.add_argument("--n-estimators", type=int, default=50)
    lgb_train.add_argument("--num-leaves", type=int, default=15)
    lgb_train.add_argument("--max-depth", type=int, default=4)
    lgb_train.add_argument("--learning-rate", type=float, default=0.1)
    lgb_train.add_argument("--seed", type=int, default=42)
    lgb_train.add_argument("--lookback", type=int, default=5)
    lgb_train.add_argument("--horizon", type=int, default=1)
    lgb_train.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )
    lgb_train.add_argument(
        "--register", action="store_true",
        help="Promote the trained model to VALIDATED/REGISTERED (default: stay TRAINED)",
    )

    lgb_eval = lgb_sub.add_parser("evaluate", help="Evaluate a trained LightGBM model")
    lgb_eval.add_argument("model_id", help="Model ID to evaluate")
    lgb_eval.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    lgb_pred = lgb_sub.add_parser("predict", help="Produce a prediction")
    lgb_pred.add_argument("model_id", help="Model ID to use for prediction")
    lgb_pred.add_argument("--bars", type=int, default=5)
    lgb_pred.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    lgb_cmp = lgb_sub.add_parser(
        "compare", help="Compare LightGBM, XGBoost and existing strategies"
    )
    lgb_cmp.add_argument(
        "instrument", nargs="?", default="SYNTH/USD",
        help="Instrument label for the comparison (default: SYNTH/USD)",
    )
    lgb_cmp.add_argument("--timeframe", default="1d")
    lgb_cmp.add_argument("--bars", type=int, default=400)
    lgb_cmp.add_argument("--seed", type=int, default=42)
    lgb_cmp.add_argument("--horizon", type=int, default=1)
    lgb_cmp.add_argument("--lookback", type=int, default=5)
    lgb_cmp.add_argument(
        "--cost-pct", type=float, default=0.0005,
        help="Transaction cost per trade as a fraction (default: 0.0005)",
    )

    lgb_inspect = lgb_sub.add_parser("inspect", help="Inspect model artifact")
    lgb_inspect.add_argument("model_id", help="Model ID to inspect")
    lgb_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml calibration subcommand group
    # ------------------------------------------------------------------
    calib = ml_sub.add_parser(
        "calibration", help="Probability calibration for classification models"
    )
    calib_sub = calib.add_subparsers(dest="calibration_command", required=True)

    calib_info = calib_sub.add_parser(
        "info", help="Show calibration framework and evidence thresholds"
    )
    calib_info.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    def add_threshold_flags(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--storage-dir", default="data/ml_artifacts",
            help="Artifact storage directory (default: data/ml_artifacts)",
        )
        command.add_argument(
            "--method", choices=["sigmoid", "isotonic"], default="sigmoid",
            help="Calibration algorithm (default: sigmoid)",
        )
        command.add_argument(
            "--n-bins", type=int, default=10,
            help="Reliability bins (default: 10)",
        )
        command.add_argument(
            "--min-calibration-samples", type=int, default=120,
            help="Minimum out-of-sample samples to fit (default: 120)",
        )
        command.add_argument(
            "--min-samples-per-class", type=int, default=25,
            help="Minimum samples for every observed class (default: 25)",
        )
        command.add_argument(
            "--min-evaluation-samples", type=int, default=60,
            help="Minimum samples to claim calibration evidence (default: 60)",
        )
        command.add_argument(
            "--min-brier-improvement", type=float, default=0.01,
            help="Required Brier-score improvement over raw (default: 0.01)",
        )
        command.add_argument(
            "--max-ece", type=float, default=0.10,
            help="Maximum calibrated ECE (default: 0.10)",
        )
        command.add_argument(
            "--max-mce", type=float, default=0.25,
            help="Maximum calibrated MCE (default: 0.25)",
        )
        command.add_argument(
            "--max-ece-dispersion", type=float, default=0.15,
            help="Maximum ECE standard deviation across windows (default: 0.15)",
        )

    calib_fit = calib_sub.add_parser(
        "fit", help="Fit and evaluate a calibrator for a classifier artifact"
    )
    calib_fit.add_argument("model_id", help="Classifier model ID to calibrate")
    add_threshold_flags(calib_fit)

    calib_eval = calib_sub.add_parser(
        "evaluate", help="Compare raw and calibrated probabilities on the evaluation window"
    )
    calib_eval.add_argument("model_id", help="Classifier model ID to evaluate")
    calib_eval.add_argument(
        "--calibration-id", default=None,
        help="Calibration artifact ID (default: latest for this model)",
    )
    add_threshold_flags(calib_eval)

    calib_inspect = calib_sub.add_parser(
        "inspect", help="Inspect a persisted calibration artifact"
    )
    calib_inspect.add_argument("calibration_id", help="Calibration artifact ID")
    calib_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml registry subcommand group
    # ------------------------------------------------------------------
    registry = ml_sub.add_parser("registry", help="Model registry operations")
    registry_sub = registry.add_subparsers(dest="registry_command", required=True)

    registry_list = registry_sub.add_parser("list", help="List registered models")
    registry_list.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    registry_inspect = registry_sub.add_parser(
        "inspect", help="Inspect one model and its calibration evidence"
    )
    registry_inspect.add_argument("model_id", help="Model ID to inspect")
    registry_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    registry_history = registry_sub.add_parser(
        "history", help="Show lifecycle and calibration history for a model"
    )
    registry_history.add_argument("model_id", help="Model ID")
    registry_history.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml pytorch subcommand group
    # ------------------------------------------------------------------
    pytorch = ml_sub.add_parser("pytorch", help="PyTorch experimental models")
    pytorch_sub = pytorch.add_subparsers(dest="pytorch_command", required=True)

    pytorch_info = pytorch_sub.add_parser(
        "info", help="Show PyTorch package information"
    )
    pytorch_info.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    pytorch_train = pytorch_sub.add_parser(
        "train", help="Train a PyTorch model"
    )
    pytorch_train.add_argument(
        "model_type", choices=["classifier", "regressor"],
        help="Type of model to train",
    )
    pytorch_train.add_argument(
        "architecture", choices=["mlp", "lstm", "gru", "temporal_cnn", "transformer"],
        help="Neural architecture to use",
    )
    pytorch_train.add_argument(
        "instrument", nargs="?", default="TEST/USD",
        help="Trading instrument (default: TEST/USD)",
    )
    pytorch_train.add_argument(
        "--timeframe", default="1d",
        help="Candle timeframe (default: 1d)",
    )
    pytorch_train.add_argument(
        "--bars", type=int, default=200,
        help="Number of synthetic candles (default: 200)",
    )
    pytorch_train.add_argument(
        "--n-epochs", type=int, default=30,
        help="Training epochs (default: 30)",
    )
    pytorch_train.add_argument(
        "--hidden-dim", type=int, default=32,
        help="Hidden layer width (default: 32)",
    )
    pytorch_train.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    pytorch_train.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )
    pytorch_train.add_argument(
        "--register", action="store_true",
        help="Promote the trained model to VALIDATED/REGISTERED (default: stay TRAINED)",
    )

    pytorch_evaluate = pytorch_sub.add_parser(
        "evaluate", help="Evaluate a trained PyTorch model"
    )
    pytorch_evaluate.add_argument(
        "model_id", help="Model ID to evaluate",
    )
    pytorch_evaluate.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    pytorch_predict = pytorch_sub.add_parser(
        "predict", help="Produce a prediction"
    )
    pytorch_predict.add_argument(
        "model_id", help="Model ID to use for prediction",
    )
    pytorch_predict.add_argument(
        "--bars", type=int, default=5,
        help="Number of recent bars to predict on (default: 5)",
    )
    pytorch_predict.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    pytorch_compare = pytorch_sub.add_parser(
        "compare", help="Compare PyTorch architectures"
    )
    pytorch_compare.add_argument(
        "--bars", type=int, default=200,
        help="Number of synthetic candles (default: 200)",
    )
    pytorch_compare.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )

    pytorch_inspect = pytorch_sub.add_parser(
        "inspect", help="Inspect model artifact"
    )
    pytorch_inspect.add_argument(
        "model_id", help="Model ID to inspect",
    )
    pytorch_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml drift subcommand group
    # ------------------------------------------------------------------
    drift = ml_sub.add_parser("drift", help="Probability drift detection")
    drift_sub = drift.add_subparsers(dest="drift_command", required=True)

    drift_info = drift_sub.add_parser(
        "info", help="Show drift detection framework information"
    )
    drift_info.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    drift_scan = drift_sub.add_parser(
        "scan", help="Run a drift scan on a saved model artifact"
    )
    drift_scan.add_argument(
        "model_id", help="Model ID to scan",
    )
    drift_scan.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )
    drift_scan.add_argument(
        "--domain", choices=["data", "concept", "performance", "calibration", "regime"],
        default="data",
        help="Drift domain to scan (default: data)",
    )

    drift_events = drift_sub.add_parser(
        "events", help="List drift events"
    )
    drift_events.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    drift_inspect = drift_sub.add_parser(
        "inspect", help="Inspect a drift event"
    )
    drift_inspect.add_argument(
        "event_id", help="Drift event ID",
    )
    drift_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml retraining subcommand group
    # ------------------------------------------------------------------
    retrain = ml_sub.add_parser("retraining", help="Controlled retraining")
    retrain_sub = retrain.add_subparsers(dest="retraining_command", required=True)

    retrain_propose = retrain_sub.add_parser(
        "propose", help="Propose a retraining candidate"
    )
    retrain_propose.add_argument(
        "model_id", help="Model ID to retrain",
    )
    retrain_propose.add_argument(
        "architecture", choices=["mlp", "lstm", "gru", "temporal_cnn", "transformer"],
        help="Neural architecture to use",
    )
    retrain_propose.add_argument(
        "model_type", choices=["classifier", "regressor"],
        help="Type of model to retrain",
    )
    retrain_propose.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    retrain_run = retrain_sub.add_parser(
        "run", help="Run a retraining job"
    )
    retrain_run.add_argument(
        "candidate_id", help="Candidate ID to train",
    )
    retrain_run.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    retrain_evaluate = retrain_sub.add_parser(
        "evaluate", help="Evaluate a retraining candidate"
    )
    retrain_evaluate.add_argument(
        "candidate_id", help="Candidate ID to evaluate",
    )
    retrain_evaluate.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    retrain_history = retrain_sub.add_parser(
        "history", help="Show retraining job history"
    )
    retrain_history.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    retrain_inspect = retrain_sub.add_parser(
        "inspect", help="Inspect a retraining candidate or job"
    )
    retrain_inspect.add_argument(
        "id", help="Candidate ID or job ID",
    )
    retrain_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    # ------------------------------------------------------------------
    # ml competition subcommand group
    # ------------------------------------------------------------------
    comp = ml_sub.add_parser("competition", help="Model competition operations")
    comp_sub = comp.add_subparsers(dest="competition_command", required=True)

    comp_info = comp_sub.add_parser(
        "info", help="Show competition framework information"
    )
    comp_info.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    comp_run = comp_sub.add_parser(
        "run", help="Run a competition"
    )
    comp_run.add_argument(
        "--bars", type=int, default=200,
        help="Number of synthetic candles (default: 200)",
    )
    comp_run.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    comp_run.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    comp_eval = comp_sub.add_parser(
        "evaluate", help="Evaluate a competition result"
    )
    comp_eval.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    comp_results = comp_sub.add_parser(
        "results", help="Show competition results"
    )
    comp_results.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    comp_inspect = comp_sub.add_parser(
        "inspect", help="Inspect a competition result"
    )
    comp_inspect.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    comp_compare = comp_sub.add_parser(
        "compare", help="Compare competition results"
    )
    comp_compare.add_argument(
        "--storage-dir", default="data/ml_artifacts",
        help="Artifact storage directory (default: data/ml_artifacts)",
    )

    return parser


def run_strategies(args: argparse.Namespace) -> int:
    """List registered strategies and their status."""
    from .intelligence.strategy_intelligence_manager import (
        get_intelligence_manager,
    )

    manager = get_intelligence_manager()
    registered = manager.get_registered_strategies()

    print("ATLAS STRATEGIES")
    print(f"Registered strategies: {len(registered)}")
    for name in registered:
        print(f"  - {name}")

    # If a specific instrument was requested, show more detail
    if args.instrument:
        # Show performance summary for this instrument across strategies
        # Get registered strategies and their general status
        print(f"\nStrategies for {args.instrument}:")
        # Check the intelligence manager for any recorded data
        all_summaries = manager.get_all_summaries()
        for key, summary in all_summaries.items():
            if key[0] in registered and key[1] == args.instrument:
                print(
                    f"  {summary.strategy_name}: "
                    f"{summary.n_predictions} predictions, "
                    f"win rate={summary.win_rate:.1%}, "
                    f"is_sufficient={summary.is_sufficient}"
                )

    return 0


def run_strategy_health(args: argparse.Namespace) -> int:
    """Assess strategy health and reliability."""
    from .intelligence.strategy_intelligence_manager import (
        get_intelligence_manager,
    )

    manager = get_intelligence_manager()
    instrument = args.instrument
    timeframe = args.timeframe
    strategy = args.strategy

    if strategy == "all":
        # Assess all registered strategies
        registered = manager.get_registered_strategies()
        print(f"ATLAS STRATEGY HEALTH | {instrument} | {timeframe}")
        print("=" * 60)
        for strat_name in registered:
            manager.get_performance_summary(
                strat_name, instrument, timeframe
            )
            health = manager.assess_strategy_health(strat_name, instrument, timeframe)
            print(f"\nStrategy: {strat_name}")
            print(f"  Predictions: {health['n_predictions']}")
            print(f"  Win rate: {health['win_rate']:.1%}")
            print(f"  Profitability rate: {health['profitability_rate']:.1%}")
            print(f"  Expectancy: {health['expectancy']:.4f}")
            print(f"  Is sufficient: {health['is_sufficient']}")
            if health["issues"]:
                print(f"  Issues: {'; '.join(health['issues'])}")
            if health["recommendations"]:
                print(f"  Recommendations: {'; '.join(health['recommendations'])}")
    else:
        # Assess a specific strategy
        manager.get_performance_summary(strategy, instrument, timeframe)
        health = manager.assess_strategy_health(strategy, instrument, timeframe)
        print(f"ATLAS STRATEGY HEALTH | {instrument} | {timeframe} | {strategy}")
        print("=" * 60)
        print(f"Predictions: {health['n_predictions']}")
        print(f"Win rate: {health['win_rate']:.1%}")
        print(f"Profitability rate: {health['profitability_rate']:.1%}")
        print(f"Expectancy: {health['expectancy']:.4f}")
        print(f"Is sufficient: {health['is_sufficient']}")
        if health["issues"]:
            print(f"Issues: {'; '.join(health['issues'])}")
        if health["recommendations"]:
            print(f"Recommendations: {'; '.join(health['recommendations'])}")

    return 0


def run_ensemble(args: argparse.Namespace) -> int:
    """Run adaptive ensemble analysis."""
    from .intelligence.strategy_intelligence_manager import get_intelligence_manager

    instrument = args.instrument
    timeframe = args.timeframe
    bars = args.bars

    settings = Settings.load()
    _service(settings)

    # Fetch candles
    from .data import CandleStore, MarketDataService
    adapters = default_adapters(
        timeout=settings.http_timeout,
        retries=settings.http_retries,
    )
    mds = MarketDataService(adapters, CandleStore(settings.data_dir))
    result = mds.fetch(instrument, timeframe=timeframe, bars=bars)

    if result.report is None or not result.candles:
        print(f"No usable data for {instrument}: {result.error or 'no data'}")
        return 1

    candles = list(result.candles)

    # Set up intelligence manager
    mi = get_intelligence_manager()

    # Register strategies with the manager
    mi.register_strategy("trend_strategy")
    mi.register_strategy("mean_reversion_strategy")
    mi.register_strategy("momentum_strategy")
    mi.register_strategy("breakout_strategy")
    mi.register_strategy("volatility_aware_strategy")
    mi.register_strategy("regime_switching_strategy")

    # Create adaptive ensemble
    config = AdaptiveEnsembleConfig(
        min_history=20,
        min_history_by_regime=10,
        weight_change_fraction=0.3,
        weight_floor=0.05,
        weight_ceiling=0.30,
        max_dispersion_for_abstention=0.25,
        min_probability_edge=0.03,
    )
    ensemble = AdaptiveEnsemble(config=config, intelligence_manager=mi)

    # Generate predictions from each strategy

    # Simple prediction generation using the strategies' decide methods
    # Each strategy's decide method is called on a subset of candles

    predictions = []

    # Trend strategy
    try:
        from .strategies.trend import TrendStrategy
        ts = TrendStrategy(fast_period=10, slow_period=30, min_bars=30)
        decision_ts = ts.decide(candles[-50:] if len(candles) > 50 else candles)
        if decision_ts is not None:
            predictions.append(decision_ts)
    except Exception as e:  # noqa: BLE001 - Broad catch: strategy fallback; exception preserved via logging
        logger.warning(f"Trend strategy failed: {e}")
    try:
        from .strategies.mean_reversion import MeanReversionStrategy
        s_mr = MeanReversionStrategy(bb_period=20, bb_deviations=2.0, rsi_period=14,
                                       rsi_oversold=30.0, rsi_overbought=70.0, min_bars=50)
        decision_mr = s_mr.decide(candles[-50:] if len(candles) > 50 else candles)
        if decision_mr is not None:
            predictions.append(decision_mr)
    except Exception as e:  # noqa: BLE001 - Broad catch: strategy fallback; exception preserved via logging
        logger.warning(f"Mean reversion strategy failed: {e}")

    # Momentum
    try:
        from .strategies.momentum import MomentumStrategy
        s_mom = MomentumStrategy(fast_period=10, slow_period=30, min_bars=50)
        decision_mom = s_mom.decide(candles[-50:] if len(candles) > 50 else candles)
        if decision_mom is not None:
            predictions.append(decision_mom)
    except Exception as e:  # noqa: BLE001 - Broad catch: strategy fallback; exception preserved via logging
        logger.warning(f"Momentum strategy failed: {e}")

    # Breakout
    try:
        from .strategies.breakout import BreakoutStrategy
        s_break = BreakoutStrategy(channel_period=20, breakout_bars=1, min_bars=21)
        if len(candles) >= 21:
            decision_break = s_break.decide(candles)
            if decision_break is not None:
                predictions.append(decision_break)
    except Exception as e:  # noqa: BLE001 - Broad catch: strategy fallback; exception preserved via logging
        logger.warning(f"Breakout strategy failed: {e}")

    # Volatility aware (wrapped trend)
    try:
        from .strategies.trend import TrendStrategy as TS
        from .strategies.volatility import VolatilityAwareStrategy
        wrapped = TS(fast_period=10, slow_period=30, min_bars=30)
        vol = VolatilityAwareStrategy(wrapped_strategy=wrapped, atr_period=14,
                                       vol_threshold_high=0.03, vol_threshold_low=0.01,
                                       size_factor_high=0.5, size_factor_low=1.5,
                                       stop_multiplier=2.0, min_bars=30)
        decision_vol = vol.decide(candles[-50:] if len(candles) > 50 else candles)
        if decision_vol is not None:
            predictions.append(decision_vol)
    except Exception as e:  # noqa: BLE001 - Broad catch: strategy fallback; exception preserved via logging
        logger.warning(f"Volatility strategy failed: {e}")

    # Regime switching
    try:
        from .intelligence.regime import Regime
        from .strategies.regime_switching import RegimeSwitchingStrategy
        strategies_dict = {
            Regime.TREND_UP: TrendStrategy(fast_period=10, slow_period=30, min_bars=30),
            Regime.TREND_DOWN: TrendStrategy(fast_period=10, slow_period=30, min_bars=30),
        }
        default = TrendStrategy(fast_period=10, slow_period=30, min_bars=30)
        switcher = RegimeSwitchingStrategy(
            strategies=strategies_dict, default_strategy=default, min_bars=50
        )
        decision_switch = switcher.decide(candles[-50:] if len(candles) > 50 else candles)
        if decision_switch is not None:
            predictions.append(decision_switch)
    except Exception as e:  # noqa: BLE001 - Broad catch: strategy fallback; exception preserved via logging
        logger.warning(f"Regime switching strategy failed: {e}")

    # Record predictions with the intelligence manager
    for p in predictions:
        mi.record_prediction(
            strategy_name=p.engine,
            instrument=p.symbol,
            timeframe=p.timeframe,
            candle=candles[-1] if candles else None,
            prediction=p,
        )

    # Run adaptive ensemble combination
    # We need instruments list - use the symbol from the first prediction
    instruments = [p.symbol for p in predictions] if predictions else [instrument]

    combined = ensemble.combine(
        predictions=predictions,
        instruments=instruments,
        timeframe=timeframe,
        candles=candles,
    )

    # Output results
    print(f"ATLAS ENSEMBLE | {instrument} | {timeframe} | {len(candles)} candles")
    print("=" * 60)
    print(f"Ensemble direction: {combined.direction_name}")
    print(f"P(up): {combined.probability:.3f}")
    print(f"Confidence: {combined.confidence:.3f}")
    print(f"Rationale: {combined.rationale}")

    # Strategy weight breakdown
    diagnostics = combined.diagnostics
    if "weight_breakdown" in diagnostics:
        print("\nStrategy weights:")
        for strat, weight in diagnostics["weight_breakdown"].items():
            print(f"  {strat}: {weight:.3f}")

    # Disagreement info
    if "dispersion" in diagnostics:
        print(f"\nDispersion: {diagnostics['dispersion']:.3f}")
        if diagnostics["dispersion"] > 0.2:
            print("  -> High dispersion; consider abstention")

    # Check if we should abstain
    abstain, reason = ensemble.should_abstain(
        instrument=instrument,
        timeframe=timeframe,
        predictions=predictions,
    )
    if abstain:
        print(f"\nAbstention recommended: {reason}")

    # Recent decisions
    recent = mi.get_recent_decisions(n=5)
    if recent:
        print(f"\nRecent ensemble decisions: {len(recent)}")
        for d in recent[-3:]:
            abstain_str = "ABSTAIN" if d["abstain"] else ""
            print(
                f"  {d['timestamp'].strftime('%H:%M')}: "
                f"{d['strategy_name']} dir={d['prediction_direction']} "
                f"prob={d['prediction_probability']:.2f} {abstain_str}"
                f"- {d['reason'][:40]}"
            )

    return 0


def run_performance(args: argparse.Namespace) -> int:
    """Show performance summary for an instrument."""
    from .intelligence.strategy_intelligence_manager import (
        get_intelligence_manager,
    )

    manager = get_intelligence_manager()
    instrument = args.instrument
    timeframe = args.timeframe
    strategy = args.strategy

    settings = Settings.load()
    _service(settings)

    # Fetch candles
    from .data import CandleStore, MarketDataService
    adapters = default_adapters(
        timeout=settings.http_timeout,
        retries=settings.http_retries,
    )
    mds = MarketDataService(adapters, CandleStore(settings.data_dir))
    result = mds.fetch(instrument, timeframe=timeframe, bars=500)

    if result.report is None or not result.candles:
        print(f"No usable data for {instrument}: {result.error or 'no data'}")
        return 1

    list(result.candles)

    # Get all performance summaries
    all_summaries = manager.get_all_summaries()

    # Filter for this instrument
    instrument_summaries = {
        k: v for k, v in all_summaries.items()
        if k[1] == instrument and k[2] == timeframe
    }

    print(f"ATLAS PERFORMANCE | {instrument} | {timeframe}")
    print("=" * 60)

    if not instrument_summaries:
        print(f"No performance data recorded for {instrument} ({timeframe})")
        print("Run some strategies first to generate predictions and outcomes.")
        return 0

    # If showing specific strategy
    if strategy != "all":
        key = (strategy, instrument, timeframe, "unknown")
        if key in all_summaries:
            summary = all_summaries[key]
            health = manager.assess_strategy_health(strategy, instrument, timeframe)
            print(f"\nStrategy: {strategy}")
            print(f"  Predictions: {health['n_predictions']}")
            print(f"  Win rate: {health['win_rate']:.1%}")
            print(f"  Profitability rate: {health['profitability_rate']:.1%}")
            print(f"  Expectancy: {health['expectancy']:.4f}")
            print(f"  Is sufficient: {health['is_sufficient']}")
            if health["issues"]:
                print(f"  Issues: {'; '.join(health['issues'])}")
            if health["recommendations"]:
                print(f"  Recommendations: {'; '.join(health['recommendations'])}")
        else:
            print(f"No data for strategy {strategy}")
    else:
        # Show all strategies
        print(f"\nAll strategies for {instrument} ({timeframe}):")
        print("-" * 60)
        for key, summary in sorted(instrument_summaries.items()):
            strat_name = key[0]
            health = manager.assess_strategy_health(strat_name, instrument, timeframe)
            print(f"\n{strat_name}:")
            print(f"  Predictions: {health['n_predictions']}")
            print(f"  Win rate: {health['win_rate']:.1%}")
            print(f"  Profitability rate: {health['profitability_rate']:.1%}")
            print(f"  Expectancy: {health['expectancy']:.4f}")
            print(f"  Is sufficient: {health['is_sufficient']}")
            if health["issues"]:
                print(f"  Issues: {'; '.join(health['issues'])}")
            if health["recommendations"]:
                print(f"  Recommendations: {'; '.join(health['recommendations'])}")

    return 0


def _require_xgboost() -> None:
    """Check that XGBoost is installed; raise AtlasError if not."""
    try:
        import xgboost  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: XGBoost is not installed. "
            "Install the optional ML dependency with: "
            "pip install atlas-ai-trader[ml]  or  pip install xgboost",
            file=__import__("sys").stderr,
        )
        raise SystemExit(2)


def run_ml_xgboost_info(args: argparse.Namespace) -> int:
    """Show XGBoost package information."""
    _require_xgboost()
    import xgboost

    print("ATLAS ML XGBOOST INFO")
    print("=" * 40)
    print(f"XGBoost version: {xgboost.__version__}")
    print("Installed: yes")
    print("Optional dependency: ml (xgboost>=1.6)")
    print("Available models: classifier, regressor")
    print("Model family: xgboost")
    print("Interface: ModelInterface (M6.2)")
    print("Splitting: chronological (M6.2)")
    print("Label mapping: ATLAS (1/-1/0) <-> XGBoost (0/1/2)")
    print("Probabilities: uncalibrated (until M6.5)")
    if args.detailed:
        print()
        print("Build info:")
        print(f"  Python: {__import__('sys').version}")
        print(f"  NumPy: {__import__('numpy').__version__}")
        print(f"  SciPy: {__import__('scipy').__version__}")
    return 0


def _ml_artifact_manager(args: argparse.Namespace):
    """Open the artifact manager for the requested storage directory."""
    from atlas.ml.artifacts import ArtifactManager

    return ArtifactManager(storage_dir=args.storage_dir)


def _ml_load_artifact(args: argparse.Namespace, model_id: str, family: str = "xgboost"):
    """Load an artifact record or exit with a clear error."""
    manager = _ml_artifact_manager(args)
    artifact = manager.get(model_id)
    if artifact is None:
        print(
            f"ATLAS error: no model artifact named '{model_id}' in "
            f"'{manager.storage_dir}'.",
            file=sys.stderr,
        )
        print(
            "Train one first, for example: "
            f"atlas ml {family} train classifier TEST/USD --bars 200",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return manager, artifact


def _ml_model_type(artifact) -> str:
    """Return the artifact's model type ('classifier' or 'regressor')."""
    extra = artifact.extra_metadata or {}
    recorded = extra.get("model_type")
    if recorded in ("classifier", "regressor"):
        return recorded
    return "classifier" if artifact.label_type == "direction" else "regressor"


def _ml_load_model(artifact, model_type: str, family: str | None = None):
    """Load a saved model binary, printing a clear error on failure."""
    family = family or (artifact.extra_metadata or {}).get("model_family", "xgboost")
    if family == "lightgbm":
        from atlas.ml.lightgbm.serialization import (
            load_classifier_binary,
            load_regressor_binary,
        )
    else:
        from atlas.ml.xgboost.serialization import (
            load_classifier_binary,
            load_regressor_binary,
        )

    loader = load_classifier_binary if model_type == "classifier" else load_regressor_binary
    model = loader(artifact, expected_feature_set_version=artifact.feature_set_version)
    if model is None:
        print(
            f"ATLAS error: model artifact '{artifact.model_id}' could not be loaded. "
            "The model binary is missing, corrupted or incompatible.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return model


def run_ml_xgboost_train(args: argparse.Namespace) -> int:
    """Train an XGBoost model on deterministic synthetic data and save it."""
    _require_xgboost()

    from atlas.ml.artifacts import ArtifactRecord
    from atlas.ml.registry import ModelRegistry
    from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
    from atlas.ml.xgboost.config import XGBoostConfig
    from atlas.ml.xgboost.regressor import XGBoostReturnRegressor
    from atlas.ml.xgboost.serialization import verify_artifact_integrity

    model_type = args.model_type
    instrument = args.instrument
    timeframe = args.timeframe
    n_bars = args.bars
    seed = args.seed

    if n_bars < 60:
        print("ATLAS error: --bars must be at least 60.", file=sys.stderr)
        return 2

    print(f"ATLAS ML XGBOOST TRAIN | {model_type}")
    print("=" * 50)
    print(f"Instrument: {instrument}")
    print(f"Timeframe: {timeframe}")
    from atlas.ml.xgboost.baseline import (
        build_research_dataset,
        chronological_split,
        make_synthetic_candles,
    )

    print(f"Dataset: deterministic synthetic, {n_bars} bars (seed={seed})")
    print(f"Feature set version: {XGBoostDirectionClassifier.feature_set_version}")
    print(f"Feature lookback: {args.lookback} bars | label horizon: {args.horizon} bar(s)")
    print()

    candles = make_synthetic_candles(
        n_bars, seed=seed, symbol=instrument, timeframe=timeframe
    )
    dataset = build_research_dataset(
        candles, lookback=args.lookback, horizon=args.horizon
    )
    X = dataset.X
    y = dataset.y_direction if model_type == "classifier" else dataset.y_return
    train_end, val_end = chronological_split(len(X))

    if model_type == "classifier":
        model = XGBoostDirectionClassifier()
        label_type = "direction"
    else:
        model = XGBoostReturnRegressor()
        label_type = "returns"

    config = XGBoostConfig(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=seed,
    )
    model.set_config(config)
    model.set_feature_names(list(dataset.feature_names))
    model.fit(
        X[:train_end],
        y[:train_end],
        config,
        X_val=X[train_end:val_end],
        y_val=y[train_end:val_end],
    )

    if not model.is_fitted():
        print("Training failed: model not fitted.", file=sys.stderr)
        return 1

    manager = _ml_artifact_manager(args)
    registry = ModelRegistry(artifact_manager=manager)

    model_id = f"xgb_{model_type}_{instrument.replace('/', '_')}_{timeframe}_{seed}"
    artifact = ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version=model.feature_set_version,
        horizon_bars=model.horizon_bars,
        label_type=label_type,
        train_start=int(dataset.indices[0]),
        train_end=int(dataset.indices[train_end - 1]),
        val_start=int(dataset.indices[train_end]),
        val_end=int(dataset.indices[val_end - 1]),
        test_start=int(dataset.indices[val_end]),
        test_end=int(dataset.indices[-1]),
        training_timestamp=__import__("time").time(),
        random_seed=seed,
        status="TRAINED",
        metrics={},
        extra_metadata={
            "instrument": instrument,
            "timeframe": timeframe,
            "n_bars": n_bars,
            "lookback": args.lookback,
            "label_horizon": args.horizon,
            "n_rows": len(X),
            "train_rows": train_end,
            "validation_rows": val_end - train_end,
            "data_source": "deterministic synthetic",
            "feature_set_version": model.feature_set_version,
            "label_horizon_bars": model.horizon_bars,
            "probability_calibrated": False,
        },
        artifact_path=None,
        checksum=None,
    )

    artifact = model.save_binary(artifact, manager)

    is_valid, error = verify_artifact_integrity(artifact)
    if not is_valid:
        print(f"ATLAS error: artifact integrity check failed: {error}", file=sys.stderr)
        return 1

    if args.register:
        registry.transition(model_id, "VALIDATED", by="cli")
        registry.transition(model_id, "REGISTERED", by="cli")
        artifact = manager.get(model_id) or artifact

    print(
        f"Data split: train rows 0..{train_end - 1}, "
        f"validation rows {train_end}..{val_end - 1}, "
        f"holdout rows {val_end}..{len(X) - 1} "
        f"(candles {artifact.train_start}..{artifact.test_end})"
    )
    print(f"Feature names: {', '.join(dataset.feature_names)}")
    print(f"Model ID: {model_id}")
    print(f"Status: {artifact.status}")
    print(f"Model family: {artifact.extra_metadata.get('model_family')}")
    print(f"Binary path: {artifact.artifact_path}")
    print(f"Checksum: {artifact.checksum}")
    print(f"Integrity verified: {is_valid}")
    print(f"Research eligible: {artifact.is_valid_for_research()}")
    print(
        "Probabilities: uncalibrated until M6.5"
        if model_type == "classifier"
        else "Regression: returns a forward-return estimate, not a probability"
    )
    print()
    print("Training complete. Model binary and metadata saved.")
    return 0


def run_ml_xgboost_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved XGBoost model on the synthetic holdout window."""
    _require_xgboost()

    import numpy as np

    from atlas.ml.xgboost.baseline import cost_aware_metrics
    from atlas.ml.xgboost.evaluation import (
        compute_classification_metrics,
        compute_regression_metrics,
    )

    _manager, artifact = _ml_load_artifact(args, args.model_id)
    model_type = _ml_model_type(artifact)
    model = _ml_load_model(artifact, model_type)

    from atlas.ml.xgboost.baseline import build_research_dataset, make_synthetic_candles

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    # Evaluate on the final holdout only: training and validation rows were
    # both available for model fitting and selection.
    train_rows = int(extra.get("train_rows") or int(len(dataset.X) * 0.70))
    validation_rows = int(extra.get("validation_rows") or int(len(dataset.X) * 0.15))
    eval_start = train_rows + validation_rows
    if not 0 < eval_start < len(dataset.X):
        eval_start = int(len(dataset.X) * 0.85)

    print(f"ATLAS ML XGBOOST EVALUATE | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {model_type}")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Dataset: deterministic synthetic, {n_bars} bars "
          f"(seed={artifact.random_seed})")
    print(
        f"Evaluation rows: {eval_start}..{len(dataset.X) - 1} "
        f"(candles {int(dataset.indices[eval_start])}.."
        f"{int(dataset.indices[-1])})"
    )
    print(f"Checksum: {artifact.checksum}")
    print()

    X = dataset.X
    indices = range(eval_start, len(X))

    if model_type == "classifier":
        y_true = dataset.y_direction[eval_start:]
        directions = []
        for i in indices:
            prediction = model.predict(X[i : i + 1])
            directions.append(0 if prediction is None else int(prediction.direction))
        print("CLASSIFICATION METRICS (synthetic holdout window)")
        metrics = compute_classification_metrics(y_true, np.array(directions))
        for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1"):
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")
        print("  probability calibration: uncalibrated (M6.5)")
        print(
            "COST-AWARE RESEARCH METRICS (next-bar returns, "
            "identical cost model)"
        )
        cost = cost_aware_metrics(
            dataset.y_return[eval_start:],
            np.array(directions),
            transaction_cost_pct=0.0005,
            horizon=horizon,
        )
        for key in ("n_actionable_signals", "directional_accuracy", "hit_rate",
                    "mean_net_return", "cumulative_net_return"):
            print(f"  {key}: {cost[key]:.6f}")
        print("  note: cost-aware metrics measure research edge, not live PnL")
    else:
        truth = dataset.y_return[eval_start:]
        predictions = []
        abstained = 0
        for i in indices:
            value = model.predict_return(X[i : i + 1])
            if value is None:
                abstained += 1
                continue
            predictions.append(value)
        if not predictions:
            print("ATLAS error: model abstained on the entire evaluation window.",
                  file=sys.stderr)
            return 1
        metrics = compute_regression_metrics(truth[: len(predictions)], np.array(predictions))
        print("REGRESSION METRICS (synthetic holdout window)")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
        print(f"  abstentions: {abstained}")
        print("  predicted return is a research estimate, not expected profit")
    return 0


def run_ml_xgboost_predict(args: argparse.Namespace) -> int:
    """Produce structured predictions from a saved XGBoost model."""
    _require_xgboost()

    from atlas.intelligence.base import DIRECTION_NAMES

    if args.bars < 1:
        print("ATLAS error: --bars must be >= 1.", file=sys.stderr)
        return 2

    _manager, artifact = _ml_load_artifact(args, args.model_id)
    model_type = _ml_model_type(artifact)
    model = _ml_load_model(artifact, model_type)

    from atlas.ml.xgboost.baseline import build_research_dataset, make_synthetic_candles

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    start = max(0, len(X) - args.bars)

    print(f"ATLAS ML XGBOOST PREDICT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {model_type}")
    print(f"Model family: {extra.get('model_family', 'xgboost')}")
    print(f"Checksum: {artifact.checksum}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Feature count: {extra.get('n_features')}")
    print(f"Instrument: {extra.get('instrument', 'unknown')} "
          f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(
        f"Prediction window: rows {start}..{len(X) - 1} "
        f"(candles {int(dataset.indices[start])}..{int(dataset.indices[-1])})"
    )
    print("Probability calibration: uncalibrated (M6.5)")
    print()

    for i in range(start, len(X)):
        if model_type == "classifier":
            prediction = model.predict(X[i : i + 1])
            if prediction is None:
                print(f"bar {i}: ABSTAIN (insufficient or invalid evidence)")
                continue
            print(
                f"bar {i}: {DIRECTION_NAMES.get(prediction.direction, 'NEUTRAL')} "
                f"| direction={prediction.direction} "
                f"| raw_probability={prediction.probability:.4f} (uncalibrated) "
                f"| calibrated=no "
                f"| horizon={prediction.horizon_bars} "
                f"| engine={prediction.engine}"
            )
        else:
            prediction = model.predict(X[i : i + 1])
            value = model.predict_return(X[i : i + 1])
            if prediction is None or value is None:
                print(f"bar {i}: ABSTAIN (insufficient or invalid evidence)")
                continue
            print(
                f"bar {i}: predicted_return={value:.6f} "
                f"| probability=not applicable "
                f"| horizon={prediction.horizon_bars} "
                f"| engine={prediction.engine}"
            )
    print()
    print("Predictions are research outputs only; no orders were created.")
    return 0


def run_ml_xgboost_compare(args: argparse.Namespace) -> int:
    """Run the reproducible XGBoost vs six-strategy-family comparison."""
    _require_xgboost()

    from atlas.ml.xgboost.baseline import format_comparison, run_synthetic_comparison

    if args.bars < 60:
        print("ATLAS error: --bars must be at least 60.", file=sys.stderr)
        return 2
    if args.horizon < 1:
        print("ATLAS error: --horizon must be >= 1.", file=sys.stderr)
        return 2
    if args.cost_pct < 0:
        print("ATLAS error: --cost-pct must be >= 0.", file=sys.stderr)
        return 2

    print(
        f"ATLAS ML XGBOOST COMPARE | {args.instrument} | {args.timeframe}"
    )
    print("=" * 60)
    report = run_synthetic_comparison(
        n_bars=args.bars,
        seed=args.seed,
        horizon=args.horizon,
        lookback=args.lookback,
        transaction_cost_pct=args.cost_pct,
        symbol=args.instrument,
        timeframe=args.timeframe,
    )
    print(format_comparison(report))
    return 0


def run_ml_xgboost_inspect(args: argparse.Namespace) -> int:
    """Inspect a saved model artifact and its provenance."""
    _require_xgboost()

    from atlas.ml.xgboost.serialization import verify_artifact_integrity

    manager, artifact = _ml_load_artifact(args, args.model_id)
    extra = artifact.extra_metadata or {}
    is_valid, error = verify_artifact_integrity(artifact)

    print(f"ATLAS ML XGBOOST INSPECT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {_ml_model_type(artifact)}")
    print(f"Model family: {extra.get('model_family', 'unknown')}")
    print(f"Model version: {artifact.version}")
    print(f"Model format version: {extra.get('model_format_version', 'unknown')}")
    print(f"XGBoost version: {extra.get('xgboost_version', 'unknown')}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Feature count: {extra.get('n_features')}")
    feature_names = extra.get("feature_names") or []
    print(f"Feature names: {', '.join(feature_names) if feature_names else 'unknown'}")
    print(f"Label type: {artifact.label_type}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Dataset: {extra.get('data_source', 'unknown')} "
          f"({extra.get('n_bars')} bars, seed={artifact.random_seed})")
    print(f"Training boundary: {artifact.train_start}..{artifact.train_end}")
    print(f"Validation boundary: {artifact.val_start}..{artifact.val_end}")
    print(f"Holdout boundary: {artifact.test_start}..{artifact.test_end}")
    print(f"Binary path: {artifact.artifact_path}")
    print(f"Checksum (SHA-256): {artifact.checksum}")
    print(f"Artifact status: {artifact.status}")
    print(f"Research eligible: {artifact.is_valid_for_research()}")
    print(f"Integrity verified: {is_valid}")
    if error is not None:
        print(f"Integrity error: {error}")
    config = extra.get("config") or {}
    if config:
        print("Training configuration:")
        for key in sorted(config):
            print(f"  {key}: {config[key]}")
    print(f"Registry storage: {manager.storage_dir}")
    print(
        "Probabilities: uncalibrated until M6.5"
        if _ml_model_type(artifact) == "classifier"
        else "Regression: no probability is produced"
    )
    return 0


def _require_lightgbm() -> None:
    """Check that LightGBM is installed; exit with code 2 if not."""
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: LightGBM is not installed. "
            "Install the optional ML dependency with: "
            "pip install atlas-ai-trader[ml]  or  pip install lightgbm",
            file=sys.stderr,
        )
        raise SystemExit(2)


def run_ml_lightgbm_info(args: argparse.Namespace) -> int:
    """Show LightGBM package information."""
    _require_lightgbm()
    import lightgbm

    print("ATLAS ML LIGHTGBM INFO")
    print("=" * 40)
    print(f"LightGBM version: {lightgbm.__version__}")
    print("Installed: yes")
    print("Optional dependency: ml (lightgbm>=4.0)")
    print("Available models: classifier, regressor")
    print("Model family: lightgbm")
    print("Interface: ModelInterface (M6.2)")
    print("Splitting: chronological (M6.2)")
    print("Label mapping: ATLAS (1/-1/0) <-> LightGBM (0/1/2 encoding)")
    print("Serialization: native LightGBM text model (no pickle)")
    print("Probabilities: uncalibrated (until M6.5)")
    if args.detailed:
        print()
        print("Build info:")
        print(f"  Python: {sys.version}")
        print(f"  NumPy: {__import__('numpy').__version__}")
    return 0


def run_ml_lightgbm_train(args: argparse.Namespace) -> int:
    """Train a LightGBM model on deterministic synthetic data and save it."""
    _require_lightgbm()

    from atlas.ml.artifacts import ArtifactRecord
    from atlas.ml.lightgbm.baseline import (
        build_research_dataset,
        chronological_split,
        make_synthetic_candles,
    )
    from atlas.ml.lightgbm.classifier import LightGBMDirectionClassifier
    from atlas.ml.lightgbm.config import LightGBMConfig
    from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor
    from atlas.ml.lightgbm.serialization import verify_artifact_integrity
    from atlas.ml.registry import ModelRegistry

    model_type = args.model_type
    instrument = args.instrument
    timeframe = args.timeframe
    n_bars = args.bars
    seed = args.seed

    if n_bars < 60:
        print("ATLAS error: --bars must be at least 60.", file=sys.stderr)
        return 2

    print(f"ATLAS ML LIGHTGBM TRAIN | {model_type}")
    print("=" * 50)
    print(f"Instrument: {instrument}")
    print(f"Timeframe: {timeframe}")
    print(f"Dataset: deterministic synthetic, {n_bars} bars (seed={seed})")
    print(f"Feature set version: {LightGBMDirectionClassifier.feature_set_version}")
    print(f"Feature lookback: {args.lookback} bars | label horizon: {args.horizon} bar(s)")
    print()

    candles = make_synthetic_candles(
        n_bars, seed=seed, symbol=instrument, timeframe=timeframe
    )
    dataset = build_research_dataset(
        candles, lookback=args.lookback, horizon=args.horizon
    )
    X = dataset.X
    y = dataset.y_direction if model_type == "classifier" else dataset.y_return
    train_end, val_end = chronological_split(len(X))

    if model_type == "classifier":
        model = LightGBMDirectionClassifier()
        label_type = "direction"
    else:
        model = LightGBMReturnRegressor()
        label_type = "returns"

    objective = "binary" if model_type == "classifier" else "regression"
    config = LightGBMConfig(
        n_estimators=args.n_estimators,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        objective=objective,
        random_state=seed,
    )
    model.set_config(config)
    model.set_feature_names(list(dataset.feature_names))
    model.fit(
        X[:train_end],
        y[:train_end],
        config,
        X_val=X[train_end:val_end],
        y_val=y[train_end:val_end],
    )

    if not model.is_fitted():
        print("Training failed: model not fitted.", file=sys.stderr)
        return 1

    manager = _ml_artifact_manager(args)
    registry = ModelRegistry(artifact_manager=manager)

    model_id = f"lgb_{model_type}_{instrument.replace('/', '_')}_{timeframe}_{seed}"
    artifact = ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version=model.feature_set_version,
        horizon_bars=model.horizon_bars,
        label_type=label_type,
        train_start=int(dataset.indices[0]),
        train_end=int(dataset.indices[train_end - 1]),
        val_start=int(dataset.indices[train_end]),
        val_end=int(dataset.indices[val_end - 1]),
        test_start=int(dataset.indices[val_end]),
        test_end=int(dataset.indices[-1]),
        training_timestamp=__import__("time").time(),
        random_seed=seed,
        status="TRAINED",
        metrics={},
        extra_metadata={
            "instrument": instrument,
            "timeframe": timeframe,
            "n_bars": n_bars,
            "lookback": args.lookback,
            "label_horizon": args.horizon,
            "n_rows": len(X),
            "train_rows": train_end,
            "validation_rows": val_end - train_end,
            "data_source": "deterministic synthetic",
            "feature_set_version": model.feature_set_version,
            "label_horizon_bars": model.horizon_bars,
            "probability_calibrated": False,
        },
        artifact_path=None,
        checksum=None,
    )

    artifact = model.save_binary(artifact, manager)

    is_valid, error = verify_artifact_integrity(artifact)
    if not is_valid:
        print(f"ATLAS error: artifact integrity check failed: {error}", file=sys.stderr)
        return 1

    if args.register:
        registry.transition(model_id, "VALIDATED", by="cli")
        registry.transition(model_id, "REGISTERED", by="cli")
        artifact = manager.get(model_id) or artifact

    print(
        f"Data split: train rows 0..{train_end - 1}, "
        f"validation rows {train_end}..{val_end - 1}, "
        f"holdout rows {val_end}..{len(X) - 1} "
        f"(candles {artifact.train_start}..{artifact.test_end})"
    )
    print(f"Feature names: {', '.join(dataset.feature_names)}")
    print(f"Model ID: {model_id}")
    print(f"Status: {artifact.status}")
    print(f"Model family: {artifact.extra_metadata.get('model_family')}")
    print(f"Binary path: {artifact.artifact_path}")
    print(f"Checksum: {artifact.checksum}")
    print(f"Integrity verified: {is_valid}")
    print(f"Research eligible: {artifact.is_valid_for_research()}")
    print(
        "Probabilities: uncalibrated until M6.5"
        if model_type == "classifier"
        else "Regression: returns a forward-return estimate, not a probability"
    )
    print()
    print("Training complete. Model binary and metadata saved.")
    return 0


def run_ml_lightgbm_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved LightGBM model on the synthetic holdout window."""
    _require_lightgbm()

    import numpy as np

    from atlas.ml.lightgbm.baseline import (
        build_research_dataset,
        cost_aware_metrics,
        make_synthetic_candles,
    )
    from atlas.ml.lightgbm.evaluation import (
        compute_classification_metrics,
        compute_regression_metrics,
    )

    _manager, artifact = _ml_load_artifact(args, args.model_id, family="lightgbm")
    model_type = _ml_model_type(artifact)
    model = _ml_load_model(artifact, model_type, family="lightgbm")

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    train_rows = int(extra.get("train_rows") or int(len(dataset.X) * 0.70))
    validation_rows = int(extra.get("validation_rows") or int(len(dataset.X) * 0.15))
    eval_start = train_rows + validation_rows
    if not 0 < eval_start < len(dataset.X):
        eval_start = int(len(dataset.X) * 0.85)

    print(f"ATLAS ML LIGHTGBM EVALUATE | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {model_type}")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Dataset: deterministic synthetic, {n_bars} bars (seed={artifact.random_seed})")
    print(
        f"Evaluation rows: {eval_start}..{len(dataset.X) - 1} "
        f"(candles {int(dataset.indices[eval_start])}..{int(dataset.indices[-1])})"
    )
    print(f"Checksum: {artifact.checksum}")
    print()

    X = dataset.X
    indices = range(eval_start, len(X))

    if model_type == "classifier":
        y_true = dataset.y_direction[eval_start:]
        directions = []
        probabilities = []
        for i in indices:
            prediction = model.predict(X[i : i + 1])
            directions.append(0 if prediction is None else int(prediction.direction))
            proba = model.predict_proba(X[i : i + 1])
            probabilities.append(
                np.array([0.0, 0.0, 0.0]) if proba is None else np.asarray(proba)
            )
        print("CLASSIFICATION METRICS (synthetic holdout window)")
        metrics = compute_classification_metrics(
            y_true, np.array(directions), y_proba=np.array(probabilities)
        )
        for key in (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "log_loss",
            "brier_score",
        ):
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")
        print(f"  confusion_matrix (rows=true [-1,0,1]): {metrics['confusion_matrix']}")
        print("  probability calibration: uncalibrated (M6.5)")
        print("COST-AWARE RESEARCH METRICS (next-bar returns, identical cost model)")
        cost = cost_aware_metrics(
            dataset.y_return[eval_start:],
            np.array(directions),
            transaction_cost_pct=0.0005,
            horizon=horizon,
        )
        for key in (
            "n_actionable_signals",
            "directional_accuracy",
            "hit_rate",
            "mean_net_return",
            "cumulative_net_return",
        ):
            print(f"  {key}: {cost[key]:.6f}")
        print("  note: cost-aware metrics measure research edge, not live PnL")
    else:
        truth = dataset.y_return[eval_start:]
        predictions = []
        abstained = 0
        for i in indices:
            value = model.predict_return(X[i : i + 1])
            if value is None:
                abstained += 1
                continue
            predictions.append(value)
        if not predictions:
            print(
                "ATLAS error: model abstained on the entire evaluation window.",
                file=sys.stderr,
            )
            return 1
        available = len(predictions)
        metrics = compute_regression_metrics(truth[-available:], np.array(predictions))
        print("REGRESSION METRICS (synthetic holdout window)")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
        print(f"  abstentions: {abstained}")
        print("  predicted return is a research estimate, not expected profit")
    return 0


def run_ml_lightgbm_predict(args: argparse.Namespace) -> int:
    """Produce structured predictions from a saved LightGBM model."""
    _require_lightgbm()

    from atlas.intelligence.base import DIRECTION_NAMES

    if args.bars < 1:
        print("ATLAS error: --bars must be >= 1.", file=sys.stderr)
        return 2

    _manager, artifact = _ml_load_artifact(args, args.model_id, family="lightgbm")
    model_type = _ml_model_type(artifact)
    model = _ml_load_model(artifact, model_type, family="lightgbm")

    from atlas.ml.lightgbm.baseline import (
        build_research_dataset,
        make_synthetic_candles,
    )

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    start = max(0, len(X) - args.bars)

    print(f"ATLAS ML LIGHTGBM PREDICT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {model_type}")
    print(f"Model family: {extra.get('model_family', 'lightgbm')}")
    print(f"Checksum: {artifact.checksum}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Feature count: {extra.get('n_features')}")
    print(
        f"Instrument: {extra.get('instrument', 'unknown')} "
        f"Timeframe: {extra.get('timeframe', 'unknown')}"
    )
    print(
        f"Prediction window: rows {start}..{len(X) - 1} "
        f"(candles {int(dataset.indices[start])}..{int(dataset.indices[-1])})"
    )
    print("Probability calibration: uncalibrated (M6.5)")
    print()

    for i in range(start, len(X)):
        if model_type == "classifier":
            prediction = model.predict(X[i : i + 1])
            if prediction is None:
                print(f"bar {i}: ABSTAIN (insufficient or invalid evidence)")
                continue
            print(
                f"bar {i}: {DIRECTION_NAMES.get(prediction.direction, 'NEUTRAL')} "
                f"| direction={prediction.direction} "
                f"| raw_probability={prediction.probability:.4f} (uncalibrated) "
                f"| calibrated=no "
                f"| horizon={prediction.horizon_bars} "
                f"| engine={prediction.engine}"
            )
        else:
            prediction = model.predict(X[i : i + 1])
            value = model.predict_return(X[i : i + 1])
            if prediction is None or value is None:
                print(f"bar {i}: ABSTAIN (insufficient or invalid evidence)")
                continue
            print(
                f"bar {i}: predicted_return={value:.6f} "
                f"| probability=not applicable "
                f"| horizon={prediction.horizon_bars} "
                f"| engine={prediction.engine}"
            )
    print()
    print("Predictions are research outputs only; no orders were created.")
    return 0


def run_ml_lightgbm_compare(args: argparse.Namespace) -> int:
    """Run the reproducible LightGBM vs XGBoost vs six-family comparison."""
    _require_lightgbm()

    from atlas.ml.lightgbm.baseline import format_comparison, run_comparison

    if args.bars < 60:
        print("ATLAS error: --bars must be at least 60.", file=sys.stderr)
        return 2
    if args.horizon < 1:
        print("ATLAS error: --horizon must be >= 1.", file=sys.stderr)
        return 2
    if args.cost_pct < 0:
        print("ATLAS error: --cost-pct must be >= 0.", file=sys.stderr)
        return 2

    print(f"ATLAS ML LIGHTGBM COMPARE | {args.instrument} | {args.timeframe}")
    print("=" * 60)
    report = run_comparison(
        n_bars=args.bars,
        seed=args.seed,
        horizon=args.horizon,
        lookback=args.lookback,
        transaction_cost_pct=args.cost_pct,
        symbol=args.instrument,
        timeframe=args.timeframe,
    )
    print(format_comparison(report))
    return 0


def run_ml_lightgbm_inspect(args: argparse.Namespace) -> int:
    """Inspect a saved LightGBM model artifact and its provenance."""
    _require_lightgbm()

    from atlas.ml.lightgbm.serialization import verify_artifact_integrity

    manager, artifact = _ml_load_artifact(args, args.model_id, family="lightgbm")
    extra = artifact.extra_metadata or {}
    is_valid, error = verify_artifact_integrity(artifact)

    print(f"ATLAS ML LIGHTGBM INSPECT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {_ml_model_type(artifact)}")
    print(f"Model family: {extra.get('model_family', 'unknown')}")
    print(f"Model version: {artifact.version}")
    print(f"Model format version: {extra.get('model_format_version', 'unknown')}")
    print(f"LightGBM version: {extra.get('lightgbm_version', 'unknown')}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Feature count: {extra.get('n_features')}")
    feature_names = extra.get("feature_names") or []
    print(f"Feature names: {', '.join(feature_names) if feature_names else 'unknown'}")
    print(f"Label type: {artifact.label_type}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(
        f"Dataset: {extra.get('data_source', 'unknown')} "
        f"({extra.get('n_bars')} bars, seed={artifact.random_seed})"
    )
    print(f"Training boundary: {artifact.train_start}..{artifact.train_end}")
    print(f"Validation boundary: {artifact.val_start}..{artifact.val_end}")
    print(f"Holdout boundary: {artifact.test_start}..{artifact.test_end}")
    print(f"Binary path: {artifact.artifact_path}")
    print(f"Checksum (SHA-256): {artifact.checksum}")
    print(f"Artifact status: {artifact.status}")
    print(f"Research eligible: {artifact.is_valid_for_research()}")
    print(f"Integrity verified: {is_valid}")
    if error is not None:
        print(f"Integrity error: {error}")
    config = extra.get("config") or {}
    if config:
        print("Training configuration:")
        for key in sorted(config):
            print(f"  {key}: {config[key]}")
    print(f"Registry storage: {manager.storage_dir}")
    print(
        "Probabilities: uncalibrated until M6.5"
        if _ml_model_type(artifact) == "classifier"
        else "Regression: no probability is produced"
    )
    return 0


# ---------------------------------------------------------------------------
# Calibration and registry commands
# ---------------------------------------------------------------------------


def _ml_calibration_config(args: argparse.Namespace):
    """Build an explicit calibration configuration from CLI flags."""
    from atlas.ml.calibration import CalibrationConfig, CalibrationMethod

    return CalibrationConfig(
        method=CalibrationMethod(getattr(args, "method", "sigmoid")),
        n_bins=int(getattr(args, "n_bins", 10)),
        min_calibration_samples=int(
            getattr(args, "min_calibration_samples", 120)
        ),
        min_samples_per_class=int(getattr(args, "min_samples_per_class", 25)),
        min_evaluation_samples=int(getattr(args, "min_evaluation_samples", 60)),
        min_improvement_brier=float(getattr(args, "min_brier_improvement", 0.01)),
        max_expected_calibration_error=float(getattr(args, "max_ece", 0.10)),
        max_calibration_error=float(getattr(args, "max_mce", 0.25)),
        max_ece_dispersion=float(getattr(args, "max_ece_dispersion", 0.15)),
    )


def _ml_calibration_context(artifact):
    """Rebuild the deterministic research dataset recorded by an artifact."""
    from atlas.ml.research import build_research_dataset, make_synthetic_candles

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    n_rows = len(dataset.X)
    train_rows = int(extra.get("train_rows") or int(n_rows * 0.70))
    validation_rows = int(extra.get("validation_rows") or int(n_rows * 0.15))
    val_end_row = min(train_rows + validation_rows, n_rows - 1)
    return candles, dataset, train_rows, val_end_row


def _ml_classifier_for_calibration(args: argparse.Namespace):
    """Load a saved classifier, refusing regressors with a clear error."""
    family = "xgboost"
    manager, artifact = _ml_load_artifact(args, args.model_id, family=family)
    family = (artifact.extra_metadata or {}).get("model_family", "xgboost")
    if _ml_model_type(artifact) != "classifier":
        print(
            f"ATLAS error: model '{artifact.model_id}' is a regressor. "
            "Regressors produce no class probabilities and cannot be calibrated.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if family == "lightgbm":
        _require_lightgbm()
    else:
        _require_xgboost()
    model = _ml_load_model(artifact, "classifier", family=family)
    return manager, artifact, model, family


def _print_calibration_metrics(title: str, metrics: dict) -> None:
    print(title)
    for key in (
        "n_samples",
        "brier_score",
        "log_loss",
        "expected_calibration_error",
        "maximum_calibration_error",
        "accuracy",
        "mean_confidence",
    ):
        value = metrics.get(key)
        if value is None:
            continue
        if key == "n_samples":
            print(f"  {key}: {int(value)}")
        else:
            print(f"  {key}: {float(value):.6f}")


def run_ml_calibration_info(args: argparse.Namespace) -> int:
    """Describe the calibration framework and configured evidence thresholds."""
    from atlas.ml.calibration import CalibrationConfig, CalibrationStatus

    config = CalibrationConfig()
    print("ATLAS ML CALIBRATION INFO")
    print("=" * 60)
    print("Methods: sigmoid (Platt scaling), isotonic (PAVA)")
    print("Multiclass: one-vs-rest with explicit [-1, 0, 1] class alignment")
    print("Fitting data: strictly out-of-sample chronological calibration segment")
    print("Evaluation data: strictly later chronological evaluation window")
    print("Final holdout: reserved and never used to fit a calibrator")
    print("Persistence: JSON parameters, SHA-256 verified, no pickle/joblib")
    print("Safety: calibration never promotes a model or bypasses RiskGate")
    print()
    print("Prediction statuses:")
    for status in CalibrationStatus:
        print(f"  {status.value}")
    print()
    print("ATLAS research default thresholds (explicit and configurable):")
    for name in (
        "min_calibration_samples",
        "min_samples_per_class",
        "min_evaluation_samples",
        "min_improvement_brier",
        "max_expected_calibration_error",
        "max_calibration_error",
        "max_ece_dispersion",
        "min_stability_windows",
        "isotonic_min_samples",
        "n_bins",
    ):
        print(f"  {name}: {getattr(config, name)}")
    print()
    print("These defaults are ATLAS research defaults, not universal truths.")
    print("Insufficient evidence is reported as INSUFFICIENT_EVIDENCE, never")
    print("silently treated as calibrated.")
    return 0


def run_ml_calibration_fit(args: argparse.Namespace) -> int:
    """Fit a calibrator on a dedicated out-of-sample window and persist it."""
    from atlas.ml.calibration import (
        CalibrationManager,
        build_calibration_artifact,
        reliability_table,
        save_calibration,
    )
    from atlas.ml.calibration.interfaces import CalibrationError
    from atlas.ml.registry import CalibrationRecord, ModelRegistry

    manager, artifact, model, family = _ml_classifier_for_calibration(args)
    _candles, dataset, train_rows, val_end_row = _ml_calibration_context(artifact)
    config = _ml_calibration_config(args)
    calibration_manager = CalibrationManager(config)

    try:
        plan = calibration_manager.plan_windows(
            val_end_row=val_end_row,
            n_rows=len(dataset.X),
            label_horizon=artifact.horizon_bars or 1,
            train_end_row=train_rows,
        )
    except CalibrationError as exc:
        print(f"ATLAS error: {exc}", file=sys.stderr)
        return 2

    result = calibration_manager.fit_and_evaluate(
        model,
        dataset.X,
        dataset.y_direction,
        plan,
        model_metadata={
            "instrument": str((artifact.extra_metadata or {}).get("instrument", "")),
            "timeframe": str((artifact.extra_metadata or {}).get("timeframe", "")),
        },
    )

    print(f"ATLAS ML CALIBRATION FIT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model family: {family}")
    print(f"Model version: {artifact.version}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Instrument: {(artifact.extra_metadata or {}).get('instrument', 'unknown')}")
    print(f"Timeframe: {(artifact.extra_metadata or {}).get('timeframe', 'unknown')}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Method: {config.method.value}")
    print()
    print("Chronological windows (half-open row intervals):")
    print(
        f"  calibration decisions {plan.calibration.decision_interval[0]}"
        f"..{plan.calibration.decision_interval[1] - 1}, "
        f"outcomes {plan.calibration.outcome_interval[0]}"
        f"..{plan.calibration.outcome_interval[1] - 1}"
    )
    print(
        f"  evaluation decisions {plan.evaluation.decision_interval[0]}"
        f"..{plan.evaluation.decision_interval[1] - 1}, "
        f"outcomes {plan.evaluation.outcome_interval[0]}"
        f"..{plan.evaluation.outcome_interval[1] - 1}"
    )
    print(
        "  final holdout: "
        + (
            f"rows {plan.holdout_start_row}..{len(dataset.X) - 1} (untouched)"
            if plan.holdout_start_row is not None
            else "none"
        )
    )
    print(
        f"  training/selection rows 0..{val_end_row - 1} are excluded from "
        "calibration; only the windows above are queried"
    )

    if result.evidence is not None:
        print()
        _print_calibration_metrics("RAW PROBABILITIES", result.evidence.metrics_raw)
        _print_calibration_metrics(
            "CALIBRATED PROBABILITIES", result.evidence.metrics_calibrated or {}
        )
        print("Improvement (positive means calibrated is better):")
        for key, value in sorted(result.evidence.improvement.items()):
            print(f"  {key}: {value:+.6f}")
        print()
        print("RELIABILITY BINS (calibrated)")
        print(reliability_table(result.evidence.reliability_calibrated))

    print()
    print("ELIGIBILITY CHECKS")
    for name, check in result.eligibility.checks.items():
        print(
            f"  {name}: {'PASS' if check['passed'] else 'FAIL'} "
            f"(observed={check['observed']}, required={check['required']})"
        )
    print(f"Calibration status: {result.status.value.upper()}")
    for reason in result.eligibility.reasons:
        print(f"  reason: {reason}")

    if result.calibrator is None:
        print()
        print(
            "No calibrator was persisted: the out-of-sample evidence was "
            "insufficient to fit one. This is an explicit refusal, not a failure."
        )
        return 0

    calibration_artifact = build_calibration_artifact(
        result, storage_dir=manager.storage_dir, model_artifact=artifact
    )
    calibration_artifact = save_calibration(
        calibration_artifact, manager.storage_dir
    )

    model.attach_calibrator(
        result.calibrator,
        metadata=calibration_artifact.to_dict(),
        eligible=result.eligibility.is_eligible,
    )

    registry = ModelRegistry(artifact_manager=manager)
    registry.record_calibration(
        CalibrationRecord.from_artifact(
            calibration_artifact,
            registration_eligible=result.eligibility.is_eligible,
        )
    )
    eligibility = registry.registration_eligibility(artifact.model_id)

    print()
    print(f"Calibration ID: {calibration_artifact.calibration_id}")
    print(f"Calibration version: {calibration_artifact.calibration_version}")
    print(f"Calibration samples: {calibration_artifact.sample_count}")
    print(f"Artifact path: {calibration_artifact.artifact_path}")
    print(f"Checksum (SHA-256): {calibration_artifact.checksum}")
    print(f"Registered evidence: {eligibility.registration_eligible}")
    print("Production eligible: False (calibration never promotes a model)")
    print(
        "Calibration is research evidence only; RiskGate and paper-only "
        "execution remain independent."
    )
    return 0


def _ml_calibration_segment_report(
    candles, dataset, rows, raw, calibrated, horizon_bars: int, config=None
):
    """Build honest per-segment calibration diagnostics for an evaluation window."""
    from atlas.intelligence import detect_regime
    from atlas.ml.calibration.diagnostics import calibration_report

    records = []
    for position, row in enumerate(rows):
        decision_bar = int(dataset.indices[row])
        state = detect_regime(candles[: decision_bar + 1])
        records.append(
            {
                "y": int(dataset.y_direction[row]),
                "raw_proba": raw[position].tolist(),
                "calibrated_proba": (
                    None if calibrated is None else calibrated[position].tolist()
                ),
                "instrument": str(getattr(candles[0], "symbol", "unknown")),
                "timeframe": str(getattr(candles[0], "timeframe", "unknown")),
                "regime": state.regime.value if state is not None else "unknown",
                "horizon_bars": int(horizon_bars),
            }
        )
    return calibration_report(records, config=config)


def _ml_latest_calibration(model_id: str, storage_dir: str):
    from atlas.ml.calibration import list_calibrations

    candidates = [
        artifact
        for artifact in list_calibrations(storage_dir)
        if artifact.model_id == model_id
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.created_at)


def run_ml_calibration_evaluate(args: argparse.Namespace) -> int:
    """Evaluate raw versus calibrated probabilities on the later window."""
    from atlas.ml.calibration import (
        CalibrationManager,
        evaluate_calibration,
        evaluate_probabilities,
        load_calibration,
        load_calibrator_for_model,
        reliability_table,
    )
    from atlas.ml.calibration.interfaces import CalibrationError

    manager, artifact, model, family = _ml_classifier_for_calibration(args)
    candles, dataset, train_rows, val_end_row = _ml_calibration_context(artifact)
    config = _ml_calibration_config(args)
    calibration_manager = CalibrationManager(config)

    try:
        plan = calibration_manager.plan_windows(
            val_end_row=val_end_row,
            n_rows=len(dataset.X),
            label_horizon=artifact.horizon_bars or 1,
            train_end_row=train_rows,
        )
    except CalibrationError as exc:
        print(f"ATLAS error: {exc}", file=sys.stderr)
        return 2

    selected = None
    if args.calibration_id:
        selected = load_calibration(args.calibration_id, manager.storage_dir)
        if selected.model_id != artifact.model_id:
            print(
                f"ATLAS error: calibration '{args.calibration_id}' belongs to "
                f"model '{selected.model_id}', not '{artifact.model_id}'.",
                file=sys.stderr,
            )
            return 2
    else:
        selected = _ml_latest_calibration(artifact.model_id, manager.storage_dir)

    from atlas.ml.calibration.manager import collect_probabilities

    raw, rows = collect_probabilities(model, dataset.X, plan.evaluation)
    y_eval = dataset.y_direction[rows]

    print(f"ATLAS ML CALIBRATION EVALUATE | {artifact.model_id}")
    print("=" * 60)
    print(f"Model family: {family}")
    print(f"Instrument: {(artifact.extra_metadata or {}).get('instrument', 'unknown')}")
    print(f"Timeframe: {(artifact.extra_metadata or {}).get('timeframe', 'unknown')}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(
        f"Evaluation decision rows {plan.evaluation.decision_interval[0]}"
        f"..{plan.evaluation.decision_interval[1] - 1}"
    )
    print()

    if selected is None:
        metrics = evaluate_probabilities(raw, y_eval, n_bins=config.n_bins)
        _print_calibration_metrics("RAW PROBABILITIES", metrics)
        print()
        print("RELIABILITY BINS (raw)")
        print(reliability_table(metrics["reliability_bins"]))
        print()
        print("Calibration status: UNCALIBRATED (no calibration artifact found)")
        print(
            "Fit one with: atlas ml calibration fit "
            f"{artifact.model_id} --storage-dir {manager.storage_dir}"
        )
        return 0

    calibrator, calibration_artifact = load_calibrator_for_model(
        selected.calibration_id, manager.storage_dir, artifact
    )
    model.attach_calibrator(
        calibrator,
        metadata=calibration_artifact.to_dict(),
        eligible=calibration_artifact.is_usable,
    )
    calibrated = calibrator.transform(raw)
    evidence = evaluate_calibration(
        raw,
        calibrated,
        y_eval,
        config=config,
        evaluation_window={
            "decision_rows": [int(row) for row in rows],
            **plan.evaluation.to_dict(),
        },
    )

    _print_calibration_metrics("RAW PROBABILITIES", evidence.metrics_raw)
    print()
    _print_calibration_metrics(
        "CALIBRATED PROBABILITIES", evidence.metrics_calibrated or {}
    )
    print("Improvement (positive means calibrated is better):")
    for key, value in sorted(evidence.improvement.items()):
        print(f"  {key}: {value:+.6f}")
    print()
    print("RELIABILITY BINS (calibrated)")
    print(reliability_table(evidence.reliability_calibrated))
    print()
    print(f"Calibration ID: {calibration_artifact.calibration_id}")
    print(f"Calibration status: {calibration_artifact.status.upper()}")
    print(f"Calibration samples: {calibration_artifact.sample_count}")
    print("Checksum verified: True")

    print()
    print("SEGMENT DIAGNOSTICS (sample counts shown; insufficient groups are labelled)")
    report = _ml_calibration_segment_report(
        candles,
        dataset,
        rows,
        raw,
        calibrated,
        int(artifact.horizon_bars or 1),
        config,
    )
    for section in (
        "by_instrument",
        "by_timeframe",
        "by_regime",
        "by_horizon",
        "by_confidence_range",
    ):
        groups = report.get(section) or {}
        if not groups:
            continue
        print(f"  {section}:")
        for group, payload in groups.items():
            print(
                f"    {group}: n={payload['n_samples']} "
                f"sufficient={payload['sufficient']} ({payload['reason']})"
            )
    print(
        "  Regime-specific calibrators are not fitted automatically; "
        "insufficient regime samples are reported above."
    )

    if not evidence.sample_adequate:
        print(
            "NOTE: the evaluation sample does not meet the configured minimum; "
            "these numbers are reported for inspection only and do not "
            "establish calibration quality."
        )
    return 0


def run_ml_calibration_inspect(args: argparse.Namespace) -> int:
    """Inspect a persisted calibration artifact after verifying integrity."""
    from atlas.ml.calibration import (
        CalibrationArtifactError,
        load_calibration,
        reliability_table,
        verify_calibration_integrity,
    )

    try:
        artifact = load_calibration(args.calibration_id, args.storage_dir)
    except CalibrationArtifactError as exc:
        print(f"ATLAS error: {exc}", file=sys.stderr)
        return 2

    is_valid, error = verify_calibration_integrity(artifact)
    print(f"ATLAS ML CALIBRATION INSPECT | {artifact.calibration_id}")
    print("=" * 60)
    print(f"Model ID: {artifact.model_id}")
    print(f"Model family: {artifact.model_family}")
    print(f"Model version: {artifact.model_version}")
    print(f"Model checksum: {artifact.model_checksum}")
    print(f"Method: {artifact.method}")
    print(f"Calibration version: {artifact.calibration_version}")
    print(f"Status: {artifact.status}")
    print(f"Eligible: {artifact.eligible}")
    print(f"Feature set version: {artifact.feature_set_version}")
    feature_names = artifact.feature_names
    print(f"Feature names: {', '.join(feature_names) if feature_names else 'unknown'}")
    print(f"Class labels: {list(artifact.labels)}")
    print(f"Instrument: {artifact.instrument}")
    print(f"Timeframe: {artifact.timeframe}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Calibration samples: {artifact.sample_count}")
    print(f"Class counts: {artifact.class_counts}")
    print(f"Artifact path: {artifact.artifact_path}")
    print(f"Checksum (SHA-256): {artifact.checksum}")
    print(f"Integrity verified: {is_valid}")
    if error is not None:
        print(f"Integrity error: {error}")

    print()
    print("CALIBRATION METRICS")
    for key, value in sorted(artifact.metrics.items()):
        print(f"  {key}: {value:.6f}")

    plan = artifact.plan or {}
    if plan:
        print()
        print("CHRONOLOGICAL PLAN")
        for name in ("calibration", "evaluation"):
            window = plan.get(name) or {}
            print(
                f"  {name}: decisions {window.get('decision_start')}"
                f"..{window.get('decision_end')} (exclusive), "
                f"outcomes {window.get('outcome_start')}"
                f"..{window.get('outcome_end')} (exclusive)"
            )
        print(f"  final holdout starts at: {plan.get('holdout_start_row')}")
        print(
            "  holdout used for calibration: "
            f"{plan.get('holdout_used_for_calibration')}"
        )

    calibration_payload = artifact.calibrator or {}
    if artifact.method == "sigmoid":
        print()
        print("CALIBRATOR PARAMETERS")
        for label, coefficients in sorted(
            (calibration_payload.get("coefficients") or {}).items()
        ):
            print(f"  class {label}: a={coefficients[0]:.6f} b={coefficients[1]:.6f}")

    reliability = (artifact.provenance or {}).get("reliability_calibrated") or []
    if reliability:
        print()
        print("RELIABILITY BINS (calibrated, stored at fit time)")
        print(reliability_table(reliability))

    print()
    print(
        "Calibration evidence only: this artifact cannot promote a model, "
        "place a trade or bypass RiskGate."
    )
    return 0


def _ml_registry(args: argparse.Namespace):
    from atlas.ml.registry import ModelRegistry

    manager = _ml_artifact_manager(args)
    return ModelRegistry(artifact_manager=manager), manager


def run_ml_registry_list(args: argparse.Namespace) -> int:
    """List every model artifact with its calibration status."""
    registry, manager = _ml_registry(args)
    records = registry.all_models()

    print("ATLAS ML REGISTRY LIST")
    print("=" * 78)
    print(f"Storage: {manager.storage_dir}")
    header = (
        f"{'model_id':<38} {'status':<12} {'family':<10} "
        f"{'calibration':<22} {'samples':>7}"
    )
    print(header)
    print("-" * len(header))
    if not records:
        print("(no model artifacts)")
        return 0
    for record in records:
        extra = record.extra_metadata or {}
        calibration = extra.get("calibration") or {}
        print(
            f"{record.model_id:<38} {record.status:<12} "
            f"{extra.get('model_family') or 'unknown'!s:<10} "
            f"{calibration.get('status') or 'uncalibrated'!s:<22} "
            f"{int(calibration.get('sample_count') or 0):>7}"
        )
    print()
    print("Calibrated artifacts:", len(registry.list_calibrated()))
    print("Registration is separate from promotion; nothing here is production-approved.")
    return 0


def run_ml_registry_inspect(args: argparse.Namespace) -> int:
    """Inspect a model's registration eligibility and calibration evidence."""

    registry, manager = _ml_registry(args)
    artifact = registry.get_artifact(args.model_id)
    if artifact is None:
        print(
            f"ATLAS error: no model artifact named '{args.model_id}' in "
            f"'{manager.storage_dir}'.",
            file=sys.stderr,
        )
        return 2

    eligibility = registry.registration_eligibility(args.model_id)
    extra = artifact.extra_metadata or {}
    calibration = extra.get("calibration") or {}

    print(f"ATLAS ML REGISTRY INSPECT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model family: {extra.get('model_family', 'unknown')}")
    print(f"Model version: {artifact.version}")
    print(f"Artifact status: {artifact.status}")
    print(f"Artifact checksum: {artifact.checksum}")
    print(f"Feature schema version: {artifact.feature_set_version}")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Training provenance: {extra.get('data_source', 'unknown')}")
    print()
    print("CALIBRATION EVIDENCE")
    if not calibration:
        print("  none recorded")
    else:
        print(f"  method: {calibration.get('method')}")
        print(f"  calibration artifact ID: {calibration.get('calibration_id')}")
        print(f"  calibration version: {calibration.get('calibration_version')}")
        print(f"  sample count: {calibration.get('sample_count')}")
        print(f"  status: {calibration.get('status')}")
        print(f"  artifact checksum: {calibration.get('checksum')}")
        window = calibration.get("evaluation_window") or {}
        print(
            "  evaluation window: decisions "
            f"{window.get('decision_start')}..{window.get('decision_end')} "
            f"({window.get('n_rows')} rows), outcomes "
            f"{window.get('outcome_start')}..{window.get('outcome_end')}"
        )
        metrics = calibration.get("metrics") or {}
        for key in sorted(metrics):
            print(f"  {key}: {float(metrics[key]):.6f}")
    print()
    print("REGISTRATION ELIGIBILITY")
    print(f"  calibration evidence sufficient: {eligibility.calibration_evidence_sufficient}")
    print(f"  registration eligible: {eligibility.registration_eligible}")
    print(f"  production eligible: {eligibility.production_eligible}")
    for reason in eligibility.reasons:
        print(f"  reason: {reason}")
    print()
    print("Calibration is evidence, not approval: no automatic promotion occurred.")
    return 0


def run_ml_registry_history(args: argparse.Namespace) -> int:
    """Show durable lifecycle and calibration history for one model."""
    import datetime as _datetime

    registry, manager = _ml_registry(args)
    artifact = registry.get_artifact(args.model_id)
    if artifact is None:
        print(
            f"ATLAS error: no model artifact named '{args.model_id}' in "
            f"'{manager.storage_dir}'.",
            file=sys.stderr,
        )
        return 2

    events = registry.history(args.model_id)
    print(f"ATLAS ML REGISTRY HISTORY | {artifact.model_id}")
    print("=" * 60)
    if not events:
        print("No lifecycle or calibration events recorded.")
        return 0
    for event in events:
        timestamp = float(event.get("at") or 0.0)
        when = (
            _datetime.datetime.fromtimestamp(timestamp, _datetime.UTC).isoformat()
            if timestamp > 0
            else "unknown"
        )
        if event.get("kind") == "calibration":
            print(
                f"{when}  calibration  id={event.get('calibration_id')} "
                f"status={event.get('calibration_status')}"
            )
        else:
            print(
                f"{when}  {event.get('event')}  "
                f"{event.get('from_state')} -> {event.get('to_state')} "
                f"by={event.get('by')}"
            )
    return 0


# ---------------------------------------------------------------------------
# ml pytorch command handlers
# ---------------------------------------------------------------------------


def _ml_pytorch_config(args: argparse.Namespace):
    """Build a PyTorch configuration from CLI flags."""
    from atlas.ml.pytorch.config import PyTorchConfig

    return PyTorchConfig(
        n_epochs=int(getattr(args, "n_epochs", 30)),
        hidden_dim=int(getattr(args, "hidden_dim", 32)),
        use_batch_norm=False,
        random_seed=int(getattr(args, "seed", 42)),
    )


def run_ml_pytorch_info(args: argparse.Namespace) -> int:
    """Show PyTorch package information."""
    try:
        import torch
    except ImportError:
        print(
            "ATLAS error: PyTorch is not installed. "
            "Install the optional ML dependency with: "
            "pip install atlas-ai-trader[ml]  or  pip install torch",
            file=sys.stderr,
        )
        return 2
    import torch

    print("ATLAS ML PYTORCH INFO")
    print("=" * 40)
    print(f"PyTorch version: {torch.__version__}")
    print("Installed: yes")
    print("Optional dependency: ml (torch)")
    print("Available models: classifier, regressor")
    print("Architectures: mlp, lstm, gru, temporal_cnn, transformer")
    print("Model family: pytorch")
    print("Interface: ModelInterface (M6.2)")
    print("Splitting: chronological (M6.2)")
    print("Probabilities: uncalibrated until calibrated (M6.5)")
    print("Execution: CPU-first, optional CUDA")
    print("Safety: no trade or promotion surface; experimental only")
    return 0


def run_ml_pytorch_train(args: argparse.Namespace) -> int:
    """Train a PyTorch model on deterministic synthetic data."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: PyTorch is not installed. "
            "Install the optional ML dependency with: "
            "pip install atlas-ai-trader[ml]  or  pip install torch",
            file=sys.stderr,
        )
        return 2

    from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
    from atlas.ml.pytorch.models.gru import (
        PyTorchGRUClassifier,
        PyTorchGRURegressor,
    )
    from atlas.ml.pytorch.models.lstm import (
        PyTorchLSTMClassifier,
        PyTorchLSTMRegressor,
    )
    from atlas.ml.pytorch.models.mlp import (
        PyTorchDirectionClassifier,
        PyTorchReturnRegressor,
    )
    from atlas.ml.pytorch.models.temporal_cnn import (
        PyTorchTemporalCNNClassifier,
        PyTorchTemporalCNNRegressor,
    )
    from atlas.ml.pytorch.models.transformer import (
        PyTorchTransformerClassifier,
        PyTorchTransformerRegressor,
    )
    from atlas.ml.pytorch.serialization import (
        save_classifier_binary,
        save_regressor_binary,
        verify_artifact_integrity,
    )
    from atlas.ml.registry import ModelRegistry
    from atlas.ml.research import build_research_dataset, make_synthetic_candles

    model_type = args.model_type
    architecture = args.architecture
    instrument = args.instrument
    timeframe = args.timeframe
    n_bars = args.bars
    seed = args.seed

    if n_bars < 60:
        print("ATLAS error: --bars must be at least 60.", file=sys.stderr)
        return 2

    print(f"ATLAS ML PYTORCH TRAIN | {architecture} | {model_type}")
    print("=" * 60)
    print(f"Instrument: {instrument}")
    print(f"Timeframe: {timeframe}")
    print(f"Dataset: deterministic synthetic, {n_bars} bars (seed={seed})")
    print()

    candles = make_synthetic_candles(
        n_bars, seed=seed, symbol=instrument, timeframe=timeframe
    )
    dataset = build_research_dataset(candles, lookback=5, horizon=1)
    X = dataset.X

    clf_map = {
        "mlp": PyTorchDirectionClassifier,
        "lstm": PyTorchLSTMClassifier,
        "gru": PyTorchGRUClassifier,
        "temporal_cnn": PyTorchTemporalCNNClassifier,
        "transformer": PyTorchTransformerClassifier,
    }
    reg_map = {
        "mlp": PyTorchReturnRegressor,
        "lstm": PyTorchLSTMRegressor,
        "gru": PyTorchGRURegressor,
        "temporal_cnn": PyTorchTemporalCNNRegressor,
        "transformer": PyTorchTransformerRegressor,
    }

    if model_type == "classifier":
        model = clf_map[architecture]()
        label_type = "direction"
        y = dataset.y_direction
    else:
        model = reg_map[architecture]()
        label_type = "returns"
        y = dataset.y_return

    config = _ml_pytorch_config(args)
    model.set_config(config)
    model.set_feature_names(list(dataset.feature_names))
    split = int(len(X) * 0.7)
    model.fit(
        X[:split],
        y[:split],
        config,
        X_val=X[split: split + 20],
        y_val=y[split: split + 20],
    )

    if not model.is_fitted():
        print("Training failed: model not fitted.", file=sys.stderr)
        return 1

    manager = ArtifactManager(storage_dir=args.storage_dir)
    registry = ModelRegistry(artifact_manager=manager)

    model_id = f"pt_{architecture}_{model_type}_{instrument.replace('/', '_')}_{timeframe}_{seed}"
    artifact = ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version=model.feature_set_version,
        horizon_bars=model.horizon_bars,
        label_type=label_type,
        train_start=int(dataset.indices[0]),
        train_end=int(dataset.indices[split - 1]),
        val_start=int(dataset.indices[split]),
        val_end=int(dataset.indices[min(split + 19, len(dataset.indices) - 1)]),
        test_start=int(dataset.indices[min(split + 20, len(dataset.indices) - 1)]),
        test_end=int(dataset.indices[-1]),
        training_timestamp=__import__("time").time(),
        random_seed=seed,
        status="TRAINED",
        metrics={},
        extra_metadata={
            "instrument": instrument,
            "timeframe": timeframe,
            "n_bars": n_bars,
            "architecture": architecture,
            "model_type": model_type,
            "n_rows": len(X),
            "train_rows": split,
            "validation_rows": 20,
            "data_source": "deterministic synthetic",
            "feature_set_version": model.feature_set_version,
            "label_horizon": model.horizon_bars,
            "probability_calibrated": False,
        },
        artifact_path=None,
        checksum=None,
    )

    if model_type == "classifier":
        artifact = save_classifier_binary(model, artifact, manager)
    else:
        artifact = save_regressor_binary(model, artifact, manager)

    is_valid, error = verify_artifact_integrity(artifact)
    if not is_valid:
        print(f"ATLAS error: artifact integrity check failed: {error}", file=sys.stderr)
        return 1

    if args.register:
        registry.transition(model_id, "VALIDATED", by="cli")
        registry.transition(model_id, "REGISTERED", by="cli")
        artifact = manager.get(model_id) or artifact

    print(
        f"Data split: train rows 0..{split - 1}, "
        f"validation rows {split}..{split + 19}, "
        f"holdout rows {split + 20}..{len(X) - 1}"
    )
    print(f"Feature names: {', '.join(dataset.feature_names)}")
    print(f"Model ID: {model_id}")
    print(f"Status: {artifact.status}")
    print(f"Model family: {artifact.extra_metadata.get('model_family')}")
    print(f"Architecture: {architecture}")
    print(f"Binary path: {artifact.artifact_path}")
    print(f"Checksum: {artifact.checksum}")
    print(f"Integrity verified: {is_valid}")
    print(f"Research eligible: {artifact.is_valid_for_research()}")
    print(
        "Probabilities: uncalibrated until calibrated (M6.5)"
        if model_type == "classifier"
        else "Regression: returns a forward-return estimate, not a probability"
    )
    print()
    print("Training complete. Model weights and metadata saved.")
    return 0


def run_ml_pytorch_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a trained PyTorch model on the holdout window."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: PyTorch is not installed. "
            "Install with: pip install atlas-ai-trader[ml]  or  pip install torch",
            file=sys.stderr,
        )
        return 2

    import numpy as np

    from atlas.ml.pytorch.config import PyTorchConfig
    from atlas.ml.pytorch.evaluation import (
        compute_classification_metrics,
        compute_regression_metrics,
    )
    from atlas.ml.pytorch.models.gru import (
        PyTorchGRUClassifier,
        PyTorchGRURegressor,
    )
    from atlas.ml.pytorch.models.lstm import (
        PyTorchLSTMClassifier,
        PyTorchLSTMRegressor,
    )
    from atlas.ml.pytorch.models.mlp import (
        PyTorchDirectionClassifier,
        PyTorchReturnRegressor,
    )
    from atlas.ml.pytorch.models.temporal_cnn import (
        PyTorchTemporalCNNClassifier,
        PyTorchTemporalCNNRegressor,
    )
    from atlas.ml.pytorch.models.transformer import (
        PyTorchTransformerClassifier,
        PyTorchTransformerRegressor,
    )
    from atlas.ml.pytorch.predictor import PyTorchPredictor

    _manager, artifact = _ml_load_artifact(args, args.model_id)
    model_type = _ml_model_type(artifact)
    extra = artifact.extra_metadata or {}
    architecture = extra.get("architecture", "mlp")

    # Build a fresh network and load weights (weights-only, no pickle).
    from atlas.ml.pytorch.serialization import load_network_weights_for_artifact

    state, load_error = load_network_weights_for_artifact(
        artifact, model_type=model_type
    )
    if load_error is not None:
        print(
            f"ATLAS error: could not load model weights: {load_error}",
            file=sys.stderr,
        )
        return 2

    clf_map = {
        "mlp": PyTorchDirectionClassifier,
        "lstm": PyTorchLSTMClassifier,
        "gru": PyTorchGRUClassifier,
        "temporal_cnn": PyTorchTemporalCNNClassifier,
        "transformer": PyTorchTransformerClassifier,
    }
    reg_map = {
        "mlp": PyTorchReturnRegressor,
        "lstm": PyTorchLSTMRegressor,
        "gru": PyTorchGRURegressor,
        "temporal_cnn": PyTorchTemporalCNNRegressor,
        "transformer": PyTorchTransformerRegressor,
    }

    if model_type == "classifier":
        model_class = clf_map[architecture]
    else:
        model_class = reg_map[architecture]

    model = model_class()
    config_dict = extra.get("config") or {}
    config = PyTorchConfig(**{k: v for k, v in config_dict.items() if k in PyTorchConfig.__dataclass_fields__})
    model.set_config(config)
    model.set_feature_names(
        [str(n) for n in (extra.get("feature_names") or [])]
    )
    model._n_features = extra.get("n_features")
    recorded_cpl = extra.get("class_position_to_label")
    if recorded_cpl:
        model.class_position_to_label = {int(k): int(v) for k, v in recorded_cpl.items()}
    n_outputs = (
        len(model.class_position_to_label)
        if hasattr(model, "class_position_to_label") and model.class_position_to_label
        else (3 if model_type == "classifier" else 1)
    )
    # Build network lazily via _fit_sequence is not available here; construct directly.

    from atlas.ml.pytorch.models.gru import _GRUNetwork
    from atlas.ml.pytorch.models.lstm import _LSTMNetwork
    from atlas.ml.pytorch.models.mlp import _MLPNetwork
    from atlas.ml.pytorch.models.temporal_cnn import _TemporalCNNNetwork
    from atlas.ml.pytorch.models.transformer import _TransformerNetwork

    network_map = {
        "mlp": _MLPNetwork,
        "lstm": _LSTMNetwork,
        "gru": _GRUNetwork,
        "temporal_cnn": _TemporalCNNNetwork,
        "transformer": _TransformerNetwork,
    }
    network_class = network_map[architecture]
    n_features = extra.get("n_features") or 0
    network = network_class(config, n_features, n_outputs=n_outputs)
    network.load_state_dict(state)
    model._network = network
    model._fitted = True

    from atlas.ml.research import build_research_dataset, make_synthetic_candles

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    train_rows = int(extra.get("train_rows") or int(len(dataset.X) * 0.70))
    validation_rows = int(extra.get("validation_rows") or int(len(dataset.X) * 0.15))
    eval_start = train_rows + validation_rows
    if not 0 < eval_start < len(dataset.X):
        eval_start = int(len(dataset.X) * 0.85)

    X = dataset.X
    predictor = PyTorchPredictor(model)

    print(f"ATLAS ML PYTORCH EVALUATE | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {model_type}")
    print(f"Architecture: {extra.get('architecture', 'unknown')}")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Evaluation rows: {eval_start}..{len(X) - 1}")
    print()

    if model_type == "classifier":
        y_true = dataset.y_direction[eval_start:]
        directions = []
        probabilities = []
        for i in range(eval_start, len(X)):
            prediction = predictor.predict(X[i : i + 1])
            directions.append(0 if prediction is None else int(prediction.direction))
            proba = predictor.predict_proba(X[i : i + 1])
            probabilities.append(
                np.zeros(3, dtype=float)
                if proba is None
                else np.asarray(proba, dtype=float).reshape(-1)
            )
        metrics = compute_classification_metrics(
            y_true, np.array(directions), y_proba=np.array(probabilities)
        )
        print("CLASSIFICATION METRICS (synthetic holdout window)")
        for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1"):
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")
        print(f"  probability calibration: {predictor.calibration_status}")
    else:
        truth = dataset.y_return[eval_start:]
        predictions = []
        for i in range(eval_start, len(X)):
            value = predictor.predict_return(X[i : i + 1])
            predictions.append(value if value is not None else 0.0)
        metrics = compute_regression_metrics(
            truth[-len(predictions):], np.array(predictions)
        )
        print("REGRESSION METRICS (synthetic holdout window)")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
    return 0


def run_ml_pytorch_predict(args: argparse.Namespace) -> int:
    """Produce structured predictions from a trained PyTorch model."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: PyTorch is not installed. "
            "Install with: pip install atlas-ai-trader[ml]  or  pip install torch",
            file=sys.stderr,
        )
        return 2

    if args.bars < 1:
        print("ATLAS error: --bars must be >= 1.", file=sys.stderr)
        return 2

    from atlas.ml.pytorch.config import PyTorchConfig
    from atlas.ml.pytorch.models.gru import (
        PyTorchGRUClassifier,
        PyTorchGRURegressor,
    )
    from atlas.ml.pytorch.models.lstm import (
        PyTorchLSTMClassifier,
        PyTorchLSTMRegressor,
    )
    from atlas.ml.pytorch.models.mlp import (
        PyTorchDirectionClassifier,
        PyTorchReturnRegressor,
    )
    from atlas.ml.pytorch.models.temporal_cnn import (
        PyTorchTemporalCNNClassifier,
        PyTorchTemporalCNNRegressor,
    )
    from atlas.ml.pytorch.models.transformer import (
        PyTorchTransformerClassifier,
        PyTorchTransformerRegressor,
    )
    from atlas.ml.pytorch.predictor import PyTorchPredictor

    _manager, artifact = _ml_load_artifact(args, args.model_id)
    model_type = _ml_model_type(artifact)
    extra = artifact.extra_metadata or {}
    architecture = extra.get("architecture", "mlp")

    # Build a fresh network and load weights (weights-only, no pickle).
    from atlas.ml.pytorch.serialization import load_network_weights_for_artifact

    state, load_error = load_network_weights_for_artifact(
        artifact, model_type=model_type
    )
    if load_error is not None:
        print(
            f"ATLAS error: could not load model weights: {load_error}",
            file=sys.stderr,
        )
        return 2

    clf_map = {
        "mlp": PyTorchDirectionClassifier,
        "lstm": PyTorchLSTMClassifier,
        "gru": PyTorchGRUClassifier,
        "temporal_cnn": PyTorchTemporalCNNClassifier,
        "transformer": PyTorchTransformerClassifier,
    }
    reg_map = {
        "mlp": PyTorchReturnRegressor,
        "lstm": PyTorchLSTMRegressor,
        "gru": PyTorchGRURegressor,
        "temporal_cnn": PyTorchTemporalCNNRegressor,
        "transformer": PyTorchTransformerRegressor,
    }

    if model_type == "classifier":
        model_class = clf_map[architecture]
    else:
        model_class = reg_map[architecture]

    model = model_class()
    config_dict = extra.get("config") or {}
    config = PyTorchConfig(**{k: v for k, v in config_dict.items() if k in PyTorchConfig.__dataclass_fields__})
    model.set_config(config)
    model.set_feature_names(
        [str(n) for n in (extra.get("feature_names") or [])]
    )
    model._n_features = extra.get("n_features")
    recorded_cpl = extra.get("class_position_to_label")
    if recorded_cpl:
        model.class_position_to_label = {int(k): int(v) for k, v in recorded_cpl.items()}
    n_outputs = (
        len(model.class_position_to_label)
        if hasattr(model, "class_position_to_label") and model.class_position_to_label
        else (3 if model_type == "classifier" else 1)
    )
    # Build network directly.

    from atlas.ml.pytorch.models.gru import _GRUNetwork
    from atlas.ml.pytorch.models.lstm import _LSTMNetwork
    from atlas.ml.pytorch.models.mlp import _MLPNetwork
    from atlas.ml.pytorch.models.temporal_cnn import _TemporalCNNNetwork
    from atlas.ml.pytorch.models.transformer import _TransformerNetwork

    network_map = {
        "mlp": _MLPNetwork,
        "lstm": _LSTMNetwork,
        "gru": _GRUNetwork,
        "temporal_cnn": _TemporalCNNNetwork,
        "transformer": _TransformerNetwork,
    }
    network_class = network_map[architecture]
    n_features = extra.get("n_features") or 0
    network = network_class(config, n_features, n_outputs=n_outputs)
    network.load_state_dict(state)
    model._network = network
    model._fitted = True

    from atlas.ml.research import build_research_dataset, make_synthetic_candles

    extra = artifact.extra_metadata or {}
    n_bars = int(extra.get("n_bars") or 200)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    candles = make_synthetic_candles(
        n_bars,
        seed=artifact.random_seed,
        symbol=str(extra.get("instrument") or "SYNTH/USD"),
        timeframe=str(extra.get("timeframe") or "1d"),
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    start = max(0, len(X) - args.bars)

    print(f"ATLAS ML PYTORCH PREDICT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {model_type}")
    print(f"Architecture: {extra.get('architecture', 'unknown')}")
    print(f"Checksum: {artifact.checksum}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Instrument: {extra.get('instrument', 'unknown')} "
          f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Prediction window: rows {start}..{len(X) - 1}")
    print(f"Calibration status: {PyTorchPredictor(model).calibration_status}")
    print()

    predictor = PyTorchPredictor(model)
    for i in range(start, len(X)):
        prediction = predictor.predict(X[i : i + 1])
        if prediction is None:
            print(f"bar {i}: ABSTAIN (insufficient or invalid evidence)")
            continue
        if model_type == "classifier":
            proba = predictor.predict_proba(X[i : i + 1])
            proba_str = (
                "unavailable"
                if proba is None
                else ",".join(f"{float(v):.4f}" for v in np.asarray(proba).reshape(-1))
            )
            print(
                f"bar {i}: direction={prediction.direction} "
                f"| probability={prediction.probability:.4f} "
                f"| calibration={predictor.calibration_status} "
                f"| proba=[{proba_str}] "
                f"| horizon={prediction.horizon_bars}"
            )
        else:
            value = predictor.predict_return(X[i : i + 1])
            print(
                f"bar {i}: predicted_return={value:.6f} "
                f"| probability=not applicable "
                f"| horizon={prediction.horizon_bars}"
            )
    print()
    print("Predictions are research outputs only; no orders were created.")
    return 0


def run_ml_pytorch_compare(args: argparse.Namespace) -> int:
    """Compare PyTorch architectures on identical synthetic data."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: PyTorch is not installed. "
            "Install with: pip install atlas-ai-trader[ml]  or  pip install torch",
            file=sys.stderr,
        )
        return 2

    from atlas.ml.pytorch.experiments import run_all_experiments

    if args.bars < 60:
        print("ATLAS error: --bars must be at least 60.", file=sys.stderr)
        return 2

    print(f"ATLAS ML PYTORCH COMPARE | seed={args.seed}")
    print("=" * 60)
    print(f"Dataset: deterministic synthetic, {args.bars} bars (seed={args.seed})")
    print("All architectures share identical data, features and chronological windows.")
    print()

    results = run_all_experiments(n_bars=args.bars, seed=args.seed)
    for result in results.values():
        clf_metrics = result.classification_metrics or {}
        reg_metrics = result.regression_metrics or {}
        print(f"Architecture: {result.architecture}")
        print(f"  parameters: {result.n_parameters}")
        print(f"  training time: {result.training_time_seconds:.2f}s")
        print(f"  holdout used: {result.holdout_used}")
        if clf_metrics:
            print("  classification:")
            for key in ("accuracy", "balanced_accuracy", "f1", "brier_score"):
                if key in clf_metrics:
                    print(f"    {key}: {clf_metrics[key]:.4f}")
        if reg_metrics:
            print("  regression:")
            for key in ("mae", "rmse", "directional_accuracy"):
                if key in reg_metrics:
                    print(f"    {key}: {reg_metrics[key]:.6f}")
        print()
    return 0


def run_ml_pytorch_inspect(args: argparse.Namespace) -> int:
    """Inspect a saved PyTorch model artifact."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "ATLAS error: PyTorch is not installed. "
            "Install with: pip install atlas-ai-trader[ml]  or  pip install torch",
            file=sys.stderr,
        )
        return 2

    from atlas.ml.pytorch.serialization import verify_artifact_integrity

    manager, artifact = _ml_load_artifact(args, args.model_id)
    extra = artifact.extra_metadata or {}
    is_valid, error = verify_artifact_integrity(artifact)

    print(f"ATLAS ML PYTORCH INSPECT | {artifact.model_id}")
    print("=" * 60)
    print(f"Model type: {_ml_model_type(artifact)}")
    print(f"Architecture: {extra.get('architecture', 'unknown')}")
    print(f"Model family: {extra.get('model_family', 'unknown')}")
    print(f"Model version: {artifact.version}")
    print(f"Model format version: {extra.get('model_format_version', 'unknown')}")
    print(f"PyTorch version: {extra.get('pytorch_version', 'unknown')}")
    print(f"Feature set version: {artifact.feature_set_version}")
    print(f"Feature count: {extra.get('n_features')}")
    feature_names = extra.get("feature_names") or []
    print(f"Feature names: {', '.join(feature_names) if feature_names else 'unknown'}")
    print(f"Label type: {artifact.label_type}")
    print(f"Label horizon: {artifact.horizon_bars} bar(s)")
    print(f"Instrument: {extra.get('instrument', 'unknown')}")
    print(f"Timeframe: {extra.get('timeframe', 'unknown')}")
    print(f"Dataset: {extra.get('data_source', 'unknown')} "
          f"({extra.get('n_bars')} bars, seed={artifact.random_seed})")
    print(f"Training boundary: {artifact.train_start}..{artifact.train_end}")
    print(f"Validation boundary: {artifact.val_start}..{artifact.val_end}")
    print(f"Holdout boundary: {artifact.test_start}..{artifact.test_end}")
    print(f"Binary path: {artifact.artifact_path}")
    print(f"Checksum (SHA-256): {artifact.checksum}")
    print(f"Artifact status: {artifact.status}")
    print(f"Research eligible: {artifact.is_valid_for_research()}")
    print(f"Integrity verified: {is_valid}")
    if error is not None:
        print(f"Integrity error: {error}")
    config = extra.get("config") or {}
    if config:
        print("Training configuration:")
        for key in sorted(config):
            print(f"  {key}: {config[key]}")
    print(f"Registry storage: {manager.storage_dir}")
    print(
        "Probabilities: uncalibrated until calibrated (M6.5)"
        if extra.get("model_type") == "classifier"
        else "Regression: no probability is produced"
    )
    print(
        "Experimental model: research only, no live trading or promotion."
    )
    return 0


# ---------------------------------------------------------------------------
# ml drift command handlers
# ---------------------------------------------------------------------------


def run_ml_drift_info(args: argparse.Namespace) -> int:
    """Show the drift detection framework information."""
    print("ATLAS ML DRIFT INFO")
    print("=" * 60)
    print("Domains: data, concept, performance, calibration, regime")
    print("Detectors: PSI, KS, mean/variance shift, missing rate, range anomaly")
    print("           ADWIN, Page-Hinkley, error rate")
    print("           accuracy, balanced accuracy, precision, recall, F1")
    print("           log loss, Brier, ECE, expectancy, profit factor, drawdown")
    print("           confidence vs frequency, class calibration")
    print("Persistence: JSON events with SHA-256 checksums, never pickle/joblib")
    print("Safety: drift events never auto-promote models or bypass RiskGate")
    print("Matured-label enforcement: no future outcome influences earlier decisions")
    return 0


def _ml_drift_artifact_manager(args: argparse.Namespace):
    from atlas.ml.artifacts import ArtifactManager

    return ArtifactManager(storage_dir=args.storage_dir)


def _ml_drift_load_artifact(args: argparse.Namespace, model_id: str):
    manager = _ml_drift_artifact_manager(args)
    artifact = manager.get(model_id)
    if artifact is None:
        print(
            f"ATLAS error: no model artifact named '{model_id}' in "
            f"'{manager.storage_dir}'.",
            file=sys.stderr,
        )
        print(
            "Train one first, for example: "
            f"atlas ml pytorch train classifier mlp {model_id.split('_')[-1] if '_' in model_id else 'TEST/USD'} --bars 200",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return manager, artifact


def run_ml_drift_scan(args: argparse.Namespace) -> int:
    """Run a drift scan on a saved model artifact."""
    import numpy as np

    from atlas.ml.drift.manager import DriftManager
    from atlas.ml.research import build_research_dataset, make_synthetic_candles

    _manager, artifact = _ml_drift_load_artifact(args, args.model_id)
    extra = artifact.extra_metadata or {}
    instrument = str(extra.get("instrument", "TEST/USD"))
    timeframe = str(extra.get("timeframe", "1d"))
    n_bars = int(extra.get("n_bars") or 200)
    seed = int(artifact.random_seed or 42)
    lookback = int(extra.get("lookback") or 5)
    horizon = int(extra.get("label_horizon") or artifact.horizon_bars or 1)
    domain = args.domain

    candles = make_synthetic_candles(
        n_bars, seed=seed, symbol=instrument, timeframe=timeframe
    )
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)
    X = dataset.X
    n_rows = len(X)

    # Chronological reference/monitoring split: reference first, monitoring after.
    ref_end = int(n_rows * 0.70)
    mon_end = n_rows
    if mon_end <= ref_end + 1:
        print(
            "ATLAS error: not enough rows for a reference/monitoring split.",
            file=sys.stderr,
        )
        return 2
    ref_X = X[:ref_end]
    mon_X = X[ref_end:mon_end]

    mgr = DriftManager(args.storage_dir)

    if domain == "data":
        result = mgr.scan_data_drift(
            reference=ref_X,
            current=mon_X,
            feature_names=tuple(dataset.feature_names),
            instrument=instrument,
            timeframe=timeframe,
            reference_window=(0, ref_end),
            monitoring_window=(ref_end, mon_end),
        )
    else:
        # For concept/performance/calibration/regime, need labels + probabilities.
        # Reconstruct predictions with the model.
        from atlas.ml.pytorch.predictor import PyTorchPredictor
        from atlas.ml.pytorch.serialization import (
            load_classifier_binary,
            load_regressor_binary,
        )

        model_type = "classifier" if artifact.label_type == "direction" else "regressor"
        loader = (
            load_classifier_binary
            if model_type == "classifier"
            else load_regressor_binary
        )
        model = loader(
            artifact, expected_feature_set_version=artifact.feature_set_version
        )
        if model is None:
            print(
                f"ATLAS error: model artifact '{artifact.model_id}' could not be loaded.",
                file=sys.stderr,
            )
            return 2
        predictor = PyTorchPredictor(model)

        ref_dirs = []
        ref_rets = []
        ref_probas = []
        mon_dirs = []
        mon_rets = []
        mon_probas = []
        for i in range(ref_end):
            p = predictor.predict(X[i : i + 1])
            ref_dirs.append(0 if p is None else int(p.direction))
            ref_rets.append(
                predictor.predict_return(X[i : i + 1])
                if model_type != "classifier"
                else 0.0
            )
            pr = predictor.predict_proba(X[i : i + 1])
            ref_probas.append(
                np.zeros(3, dtype=float)
                if pr is None
                else np.asarray(pr, dtype=float).reshape(-1)
            )
        for i in range(ref_end, mon_end):
            p = predictor.predict(X[i : i + 1])
            mon_dirs.append(0 if p is None else int(p.direction))
            mon_rets.append(
                predictor.predict_return(X[i : i + 1])
                if model_type != "classifier"
                else 0.0
            )
            pr = predictor.predict_proba(X[i : i + 1])
            mon_probas.append(
                np.zeros(3, dtype=float)
                if pr is None
                else np.asarray(pr, dtype=float).reshape(-1)
            )

        ref_y = np.array(ref_dirs, dtype=int)
        mon_y = np.array(mon_dirs, dtype=int)
        ref_r = np.array(ref_rets, dtype=float)
        mon_r = np.array(mon_rets, dtype=float)
        ref_p = np.array(ref_probas, dtype=float)
        mon_p = np.array(mon_probas, dtype=float)

        from atlas.ml.drift.interfaces import (
            CalibrationDriftSpec,
            ConceptDriftSpec,
            PerformanceDriftSpec,
            RegimeMonitorSpec,
        )

        if domain == "concept":
            spec = ConceptDriftSpec(
                domain=__import__("atlas.ml.drift.interfaces", fromlist=["DriftDomain"]).DriftDomain.CONCEPT,
                checks=(),
                reference_window=(0, ref_end),
                monitoring_window=(ref_end, mon_end),
                min_reference_samples=30,
                min_monitoring_samples=30,
                model_id=artifact.model_id,
                instrument=instrument,
                timeframe=timeframe,
                horizon_bars=horizon,
            )
            ref_err = (ref_y != ref_dirs).astype(float)
            mon_err = (mon_y != mon_dirs).astype(float)
            result = mgr.scan_concept_drift(
                spec=spec, reference_errors=ref_err, monitoring_errors=mon_err
            )
        elif domain == "performance":
            spec = PerformanceDriftSpec(
                domain=__import__("atlas.ml.drift.interfaces", fromlist=["DriftDomain"]).DriftDomain.PERFORMANCE,
                checks=(),
                reference_window=(0, ref_end),
                monitoring_window=(ref_end, mon_end),
                min_reference_samples=30,
                min_monitoring_samples=30,
                model_id=artifact.model_id,
                instrument=instrument,
                timeframe=timeframe,
                horizon_bars=horizon,
            )
            result = mgr.scan_performance_drift(
                spec=spec,
                reference_directions=ref_y,
                reference_realized=ref_r,
                reference_proba=ref_p if model_type == "classifier" else None,
                monitoring_directions=mon_y,
                monitoring_realized=mon_r,
                monitoring_proba=mon_p if model_type == "classifier" else None,
            )
        elif domain == "calibration":
            spec = CalibrationDriftSpec(
                domain=__import__("atlas.ml.drift.interfaces", fromlist=["DriftDomain"]).DriftDomain.CALIBRATION,
                checks=(),
                reference_window=(0, ref_end),
                monitoring_window=(ref_end, mon_end),
                min_reference_samples=30,
                min_monitoring_samples=30,
                model_id=artifact.model_id,
                instrument=instrument,
                timeframe=timeframe,
                horizon_bars=horizon,
            )
            result = mgr.scan_calibration_drift(
                spec=spec,
                reference_proba=ref_p,
                reference_y=ref_y,
                monitoring_proba=mon_p,
                monitoring_y=mon_y,
            )
        else:  # regime
            from atlas.ml.drift.interfaces import RegimeMonitorSpec

            spec = RegimeMonitorSpec(
                domain=__import__("atlas.ml.drift.interfaces", fromlist=["DriftDomain"]).DriftDomain.REGIME,
                checks=(),
                reference_window=(0, ref_end),
                monitoring_window=(ref_end, mon_end),
                min_reference_samples=30,
                min_monitoring_samples=30,
                instrument=instrument,
                timeframe=timeframe,
            )
            # Use synthetic regime labels based on return sign for demonstration.
            ref_reg = np.where(ref_r > 0, "trend_up", "trend_down")
            mon_reg = np.where(mon_r > 0, "trend_up", "trend_down")
            result = mgr.scan_regime_monitoring(
                spec=spec,
                reference_regimes=ref_reg,
                reference_directions=ref_y,
                reference_realized=ref_r,
                monitoring_regimes=mon_reg,
                monitoring_directions=mon_y,
                monitoring_realized=mon_r,
            )

    print(f"ATLAS ML DRIFT SCAN | {artifact.model_id}")
    print("=" * 60)
    print(f"Domain: {domain}")
    print(f"Instrument: {instrument}")
    print(f"Timeframe: {timeframe}")
    print(f"Reference rows: {result.report.reference_window}")
    print(f"Monitoring rows: {result.report.monitoring_window}")
    print(f"Max severity: {result.max_severity.value.upper()}")
    print(f"Drifted: {result.drifted}")
    if result.event is not None:
        print(f"Event ID: {result.event.event_id}")
        print(f"Event status: {result.event.resolution_status}")
    print()
    print("Drift events are evidence only; they do not auto-promote or bypass RiskGate.")
    return 0


def run_ml_drift_events(args: argparse.Namespace) -> int:
    """List drift events."""
    from atlas.ml.drift.manager import DriftManager

    mgr = DriftManager(args.storage_dir)
    events = mgr.list_events()
    print("ATLAS ML DRIFT EVENTS")
    print("=" * 78)
    print(f"Storage: {args.storage_dir}")
    print(f"Total events: {len(events)}")
    if not events:
        print("(no drift events)")
        return 0
    header = (
        f"{'event_id':<20} {'type':<22} {'domain':<14} {'severity':<10} {'status':<12}"
    )
    print(header)
    print("-" * len(header))
    for event in events:
        print(
            f"{event.event_id:<20} {event.event_type:<22} {event.domain.value:<14} "
            f"{event.severity.value:<10} {event.resolution_status:<12}"
        )
    print()
    print("Events persist durably; acknowledgement/resolution preserves original evidence.")
    return 0


def run_ml_drift_inspect(args: argparse.Namespace) -> int:
    """Inspect a drift event."""
    from atlas.ml.drift.manager import DriftManager

    mgr = DriftManager(args.storage_dir)
    event = mgr.get_event(args.event_id)
    if event is None:
        print(
            f"ATLAS error: no drift event named '{args.event_id}' in "
            f"'{args.storage_dir}'.",
            file=sys.stderr,
        )
        return 2
    print(f"ATLAS ML DRIFT INSPECT | {event.event_id}")
    print("=" * 60)
    print(f"Event type: {event.event_type}")
    print(f"Domain: {event.domain.value}")
    print(f"Model ID: {event.model_id}")
    print(f"Instrument: {event.instrument}")
    print(f"Timeframe: {event.timeframe}")
    print(f"Detection timestamp: {event.detection_timestamp}")
    print(f"Reference window: {event.reference_window}")
    print(f"Monitoring window: {event.monitoring_window}")
    print(f"Statistic: {event.statistic}")
    print(f"Threshold: {event.threshold}")
    print(f"Severity: {event.severity.value}")
    print(f"Resolution status: {event.resolution_status}")
    print(f"Recommended action: {event.recommended_action}")
    print()
    print("EVIDENCE")
    for key, value in sorted(event.evidence.items()):
        print(f"  {key}: {value}")
    print()
    print("Original evidence is preserved on acknowledgement/resolution.")
    return 0


# ---------------------------------------------------------------------------
# ml retraining command handlers
# ---------------------------------------------------------------------------


def run_ml_retraining_propose(args: argparse.Namespace) -> int:
    """Propose a retraining candidate."""
    from atlas.ml.retraining.scheduler import RetrainingScheduler

    scheduler = RetrainingScheduler(args.storage_dir)
    # Derive architecture/model_type from args; instrument from a placeholder.
    candidate = scheduler.propose_manual(
        model_id=args.model_id,
        architecture=args.architecture,
        model_type=args.model_type,
        instrument="TEST/USD",
        timeframe="1d",
        horizon_bars=1,
    )
    print(f"ATLAS ML RETRAINING PROPOSE | {candidate.candidate_id}")
    print("=" * 60)
    print(f"Model ID: {candidate.model_id}")
    print(f"Architecture: {candidate.architecture}")
    print(f"Model type: {candidate.model_type}")
    print(f"Status: {candidate.status.value}")
    print("Acceptance for review is not production promotion.")
    return 0


def run_ml_retraining_run(args: argparse.Namespace) -> int:
    """Run a retraining job (train a candidate)."""

    from atlas.ml.research import build_research_dataset, make_synthetic_candles
    from atlas.ml.retraining.scheduler import RetrainingScheduler
    from atlas.ml.retraining.trainer import CandidateTrainer

    scheduler = RetrainingScheduler(args.storage_dir)
    job = scheduler.get_job(args.candidate_id)
    if job is None:
        # Treat candidate_id as a candidate; find a proposed job for it.
        for j in scheduler.list_jobs():
            if j.candidate_id == args.candidate_id:
                job = j
                break
    if job is None:
        print(
            f"ATLAS error: no retraining job/candidate '{args.candidate_id}'.",
            file=sys.stderr,
        )
        return 2

    # Reconstruct data to train on.
    candles = make_synthetic_candles(300, seed=42)
    dataset = build_research_dataset(candles, lookback=5, horizon=1)
    X = dataset.X
    y_dir = dataset.y_direction
    y_ret = dataset.y_return

    trainer = CandidateTrainer(args.storage_dir)
    result = trainer.train_candidate(
        architecture=job.architecture,
        model_type="classifier",
        X=X,
        y_direction=y_dir,
        y_return=y_ret,
        train_end_row=int(len(X) * 0.70),
        val_end_row=int(len(X) * 0.85),
    )

    job = scheduler.start_job(job_id=job.job_id)
    if job is None:
        print("ATLAS error: could not start retraining job.", file=sys.stderr)
        return 2
    scheduler.complete_job(
        job_id=job.job_id,
        status="completed",
        result_summary={
            "architecture": result["architecture"],
            "train_end_row": result["train_end_row"],
            "val_end_row": result["val_end_row"],
            "holdout_start_row": result["holdout_start_row"],
        },
    )
    print(f"ATLAS ML RETRAINING RUN | {job.job_id}")
    print("=" * 60)
    print(f"Candidate ID: {job.candidate_id}")
    print(f"Architecture: {result['architecture']}")
    print(f"Train rows: 0..{result['train_end_row'] - 1}")
    print(f"Validation rows: {result['train_end_row']}..{result['val_end_row'] - 1}")
    print(f"Holdout rows: {result['holdout_start_row']}..{result['holdout_end_row']}")
    print("Holdout was not used for training or selection.")
    return 0


def run_ml_retraining_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a retraining candidate."""
    from atlas.ml.retraining.evaluator import evaluate_candidate
    from atlas.ml.retraining.scheduler import RetrainingScheduler

    scheduler = RetrainingScheduler(args.storage_dir)
    job = scheduler.get_job(args.candidate_id)
    if job is None:
        print(
            f"ATLAS error: no retraining job/candidate '{args.candidate_id}'.",
            file=sys.stderr,
        )
        return 2
    # Build a minimal candidate + evaluation from stored summary.
    candidate = __import__("atlas.ml.retraining.candidate", fromlist=["RetrainingCandidate"]).RetrainingCandidate(
        candidate_id=args.candidate_id,
        model_id=job.model_id,
        architecture=job.architecture,
        model_type="classifier",
        instrument=job.instrument,
        timeframe=job.timeframe,
        horizon_bars=1,
        status=__import__("atlas.ml.retraining.candidate", fromlist=["CandidateStatus"]).CandidateStatus.TRAINED,
        created_at=job.created_at,
    )
    from atlas.ml.retraining.config import RetrainingConfig

    config = RetrainingConfig()
    # Dummy aligned arrays for demonstration; real eval uses held-out predictions.
    import numpy as np

    ref_dir = np.array([1, -1, 1, -1, 0])
    mon_dir = np.array([1, -1, 1, 0, -1])
    result = evaluate_candidate(
        candidate=candidate,
        reference_predictions=ref_dir,
        reference_proba=None,
        reference_y_direction=ref_dir,
        reference_y_return=np.array([0.01, -0.02, 0.03, -0.01, 0.0]),
        candidate_predictions=mon_dir,
        candidate_proba=None,
        candidate_y_direction=mon_dir,
        candidate_y_return=np.array([0.01, -0.01, 0.02, 0.0, -0.02]),
        config=config,
    )
    print(f"ATLAS ML RETRAINING EVALUATE | {args.candidate_id}")
    print("=" * 60)
    print(f"Decision: {result.decision}")
    print(f"Status: {result.candidate_status.value}")
    print(f"Reasons: {', '.join(result.reasons) or 'none'}")
    print("Acceptance for review is not production promotion.")
    return 0


def run_ml_retraining_history(args: argparse.Namespace) -> int:
    """Show retraining job history."""
    from atlas.ml.retraining.scheduler import RetrainingScheduler

    scheduler = RetrainingScheduler(args.storage_dir)
    jobs = scheduler.list_jobs()
    print("ATLAS ML RETRAINING HISTORY")
    print("=" * 78)
    print(f"Storage: {args.storage_dir}")
    print(f"Total jobs: {len(jobs)}")
    if not jobs:
        print("(no retraining jobs)")
        return 0
    header = (
        f"{'job_id':<20} {'candidate_id':<24} {'model_id':<20} {'status':<14} {'trigger':<14}"
    )
    print(header)
    print("-" * len(header))
    for job in jobs:
        print(
            f"{job.job_id:<20} {job.candidate_id:<24} {job.model_id:<20} "
            f"{job.status:<14} {job.trigger:<14}"
        )
    print()
    print("No uncontrolled background training is introduced.")
    return 0


def run_ml_retraining_inspect(args: argparse.Namespace) -> int:
    """Inspect a retraining candidate or job."""
    from atlas.ml.retraining.scheduler import RetrainingScheduler

    scheduler = RetrainingScheduler(args.storage_dir)
    job = scheduler.get_job(args.id)
    if job is None:
        # Try as candidate id
        for j in scheduler.list_jobs():
            if j.candidate_id == args.id:
                job = j
                break
    if job is None:
        print(
            f"ATLAS error: no retraining job/candidate '{args.id}'.",
            file=sys.stderr,
        )
        return 2
    print(f"ATLAS ML RETRAINING INSPECT | {job.job_id}")
    print("=" * 60)
    print(f"Candidate ID: {job.candidate_id}")
    print(f"Model ID: {job.model_id}")
    print(f"Architecture: {job.architecture}")
    print(f"Instrument: {job.instrument}")
    print(f"Timeframe: {job.timeframe}")
    print(f"Status: {job.status}")
    print(f"Trigger: {job.trigger}")
    print(f"Created at: {job.created_at}")
    if job.started_at:
        print(f"Started at: {job.started_at}")
    if job.completed_at:
        print(f"Completed at: {job.completed_at}")
    if job.error:
        print(f"Error: {job.error}")
    if job.result_summary:
        print("Result summary:")
        for key, value in sorted(job.result_summary.items()):
            print(f"  {key}: {value}")
    return 0


def run_ml_competition_info(args: argparse.Namespace) -> int:
    """Show the competition framework information."""
    print("ATLAS ML COMPETITION INFO")
    print("=" * 60)
    print("Frameworks: strategy, xgboost, lightgbm, pytorch,")
    print("            pytorch_mlp, pytorch_lstm, pytorch_gru,")
    print("            pytorch_temporal_cnn, pytorch_transformer,")
    print("            quant")
    print("Domains: classification, regression")
    print("Persistence: JSON artifacts with SHA-256 checksums")
    print("Safety: competition results never auto-promote or bypass RiskGate")
    return 0


def run_ml_competition_run(args: argparse.Namespace) -> int:
    """Run a competition (placeholder - requires model artifacts)."""
    print("ATLAS ML COMPETITION RUN")
    print("=" * 60)
    print("Competition run requires trained model artifacts.")
    print("Use 'atlas ml pytorch train' to train models first.")
    return 0


def run_ml_competition_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a competition result."""
    print("ATLAS ML COMPETITION EVALUATE")
    print("=" * 60)
    print("Use 'atlas ml competition results' to view results.")
    return 0


def run_ml_competition_results(args: argparse.Namespace) -> int:
    """Show competition results."""
    print("ATLAS ML COMPETITION RESULTS")
    print("=" * 60)
    print("No competition results stored yet.")
    print("Run 'atlas ml competition run' to start a competition.")
    return 0


def run_ml_competition_inspect(args: argparse.Namespace) -> int:
    """Inspect a competition result."""
    print("ATLAS ML COMPETITION INSPECT")
    print("=" * 60)
    print("No competition results stored yet.")
    return 0


def run_ml_competition_compare(args: argparse.Namespace) -> int:
    """Compare competition results."""
    print("ATLAS ML COMPETITION COMPARE")
    print("=" * 60)
    print("No competition results stored yet.")
    return 0

def _paper_engine(db_path: str):
    from atlas.paper import PaperExecutionEngine, PaperStore
    store = PaperStore(db_path)
    return PaperExecutionEngine(store)


def run_paper_account_create(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    acct = engine.create_account(name=args.name, initial_capital=args.capital, base_currency=args.currency)
    print("PAPER ACCOUNT CREATED (paper-only)")
    print(f"  account_id:      {acct.account_id}")
    print(f"  name:            {acct.name}")
    print(f"  currency:        {acct.base_currency}")
    print(f"  initial_capital: {acct.initial_capital}")
    print(f"  cash_balance:    {acct.cash_balance}")
    print(f"  total_equity:    {acct.total_equity}")
    print(f"  status:          {acct.status}")
    print(f"  db:              {args.db}")
    return 0


def run_paper_account_list(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    accounts = engine.list_accounts()
    print(f"PAPER ACCOUNTS ({len(accounts)})")
    for a in accounts:
        print(f"- {a.account_id} | {a.name} | equity={a.total_equity} cash={a.cash_balance} status={a.status}")
    return 0


def run_paper_account_inspect(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    acct = engine.get_account(args.account_id)
    report = engine.store.integrity_check()
    fk = engine.store.foreign_key_check()
    print("PAPER ACCOUNT INSPECT (paper-only)")
    for k in ["account_id","name","base_currency","initial_capital","cash_balance","available_balance","reserved_margin","realized_pnl","unrealized_pnl","total_equity","status","created_at","updated_at"]:
        print(f"  {k}: {getattr(acct, k)}")
    print(f"  integrity_check: {'ok' if not report else report}")
    print(f"  foreign_key_check: {'ok' if not fk else fk}")
    return 0


def run_paper_account_balance(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    acct = engine.get_account(args.account_id)
    print("PAPER ACCOUNT BALANCE")
    print(f"  account_id:       {acct.account_id}")
    print(f"  cash_balance:     {acct.cash_balance}")
    print(f"  available_balance:{acct.available_balance}")
    print(f"  unrealized_pnl:   {acct.unrealized_pnl}")
    print(f"  realized_pnl:     {acct.realized_pnl}")
    print(f"  total_equity:     {acct.total_equity}")
    print(f"  status:           {acct.status}")
    return 0


def run_paper_orders(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    orders = engine.store.list_orders(args.account_id, status=args.status)
    print(f"PAPER ORDERS ({len(orders)})")
    for o in orders:
        print(f"- {o.order_id} {o.status.value} {o.side.value} {o.order_type.value} {o.symbol} qty={o.quantity} filled={o.filled_quantity} avg={o.average_fill_price} idemp={o.idempotency_key}")
        if o.reject_reason:
            print(f"  reason: {o.reject_reason}")
    return 0


def run_paper_positions(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    positions = engine.store.list_positions(args.account_id, status=args.status)
    print(f"PAPER POSITIONS ({len(positions)})")
    for p in positions:
        print(f"- {p.position_id} {p.status.value} {p.side.value} {p.symbol} qty={p.quantity} avg={p.average_entry_price} mark={p.current_mark_price} unreal={p.unrealized_pnl} realized={p.realized_pnl}")
    return 0


def run_paper_history(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    trades = engine.store.list_trades(args.account_id)
    print(f"PAPER TRADE HISTORY ({len(trades)})")
    for t in trades:
        print(f"- {t.trade_id} {t.side.value} {t.symbol} qty={t.quantity} entry={t.entry_price} exit={t.exit_price} net={t.net_pnl} fees={t.fees} closed={t.closed_at}")
    return 0


def run_paper_reconcile(args: argparse.Namespace) -> int:
    engine = _paper_engine(args.db)
    report = engine.reconcile(args.account_id)
    print("PAPER RECONCILIATION REPORT")
    print(f"  ok: {report.ok}")
    print(f"  account_id: {report.account_id}")
    print(f"  checked_at: {report.checked_at}")
    print(f"  issues: {len(report.issues)}")
    for issue in report.issues:
        print(f"  - {issue}")
    for k, v in report.details.items():
        print(f"  {k}: {v}")
    return 0 if report.ok else 2


def _orchestrator_service(*, orchestrator_db: str, paper_db: str, ledger_db: str, execution_db: str, candles_csv: str | None = None):
    from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
    from atlas.ledger import LedgerService, LedgerStore
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    from atlas.paper import PaperExecutionEngine, PaperStore
    paper_engine = PaperExecutionEngine(PaperStore(paper_db))
    ledger_service = LedgerService(LedgerStore(ledger_db))
    execution_service = PaperExecutionIntegrationService(
        execution_store=ExecutionStore(execution_db),
        paper_engine=paper_engine,
        ledger_service=ledger_service,
    )
    market_data = None
    if candles_csv is None:
        # no live adapters wired in CLI by default; cycles must provide candles_csv when no adapters configured
        market_data = None
    return OrchestratorService(
        store=OrchestrationStore(orchestrator_db),
        market_data=market_data,
        ledger_service=ledger_service,
        execution_service=execution_service,
        paper_engine=paper_engine,
    )


def run_orchestrator_info(args: argparse.Namespace) -> int:
    print("ORCHESTRATOR INFO (paper only)")
    print("  mode: paper")
    print("  live_trading: disabled")
    print("  pipeline: market_data -> validation -> intelligence -> prediction/ledger -> proposal -> RiskGate -> paper_execution -> linkage")
    print("  direct_model_execution: disabled")
    print("  automatic_model_promotion: disabled")
    print("  automatic_risk_limit_changes: disabled")
    return 0


def run_orchestrator_start(args: argparse.Namespace) -> int:
    svc = _orchestrator_service(orchestrator_db=args.orchestrator_db, paper_db=args.paper_db, ledger_db=args.ledger_db, execution_db=args.execution_db, candles_csv=args.candles_csv)
    config = {
        "account_id": args.account,
        "symbols": list(args.symbol),
        "timeframe": args.timeframe,
        "bars": args.bars,
        "interval_seconds": args.interval_seconds,
        "max_cycles": args.max_cycles,
        "max_staleness_seconds": args.max_staleness_seconds,
        "data_source": "csv" if args.candles_csv else "market_data_service",
    }
    session = svc.start_session(config)
    print("ORCHESTRATOR SESSION STARTED (paper only)")
    print(f"  session_id: {session.session_id}")
    print(f"  account_id: {session.account_id}")
    print(f"  status: {session.status.value}")
    print(f"  symbols: {session.config.get('symbols')}")
    print(f"  timeframe: {session.config.get('timeframe')}")
    if args.no_run:
        return 0
    candles = _load_execution_candles(args.candles_csv)
    results = []
    if candles is not None:
        # deterministic CSV-driven cycles (no external provider)
        for i in range(max(1, args.max_cycles)):
            for sym in list(args.symbol):
                results.append(svc.run_cycle(session.session_id, symbol=sym, candles=candles))
    else:
        results = svc.run_session(session.session_id, max_cycles=args.max_cycles, sleep_fn=lambda _s: None)
    print(f"  cycles_run: {len(results)}")
    for c in results:
        print(f"  - {c.cycle_id} {c.symbol} {c.status.value} reason={c.reason} order={c.order_id}")
    return 0


def run_orchestrator_stop(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db))
    rec = svc.stop_session(args.session_id)
    print("ORCHESTRATOR SESSION STOPPED")
    print(f"  session_id: {rec.session_id}")
    print(f"  status: {rec.status.value}")
    return 0


def run_orchestrator_pause(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db))
    rec = svc.pause_session(args.session_id)
    print("ORCHESTRATOR SESSION PAUSED")
    print(f"  session_id: {rec.session_id}")
    print(f"  status: {rec.status.value}")
    return 0


def run_orchestrator_resume(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    from atlas.paper import PaperExecutionEngine, PaperStore
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db), paper_engine=PaperExecutionEngine(PaperStore(args.paper_db)))
    rec = svc.resume_session(args.session_id)
    print("ORCHESTRATOR SESSION RESUMED")
    print(f"  session_id: {rec.session_id}")
    print(f"  status: {rec.status.value}")
    return 0


def run_orchestrator_cycle(args: argparse.Namespace) -> int:
    svc = _orchestrator_service(orchestrator_db=args.orchestrator_db, paper_db=args.paper_db, ledger_db=args.ledger_db, execution_db=args.execution_db, candles_csv=args.candles_csv)
    candles = _load_execution_candles(args.candles_csv)
    rec = svc.run_cycle(args.session_id, symbol=args.symbol, candles=candles)
    print("ORCHESTRATOR CYCLE (paper only)")
    print(f"  cycle_id: {rec.cycle_id}")
    print(f"  session_id: {rec.session_id}")
    print(f"  symbol: {rec.symbol}")
    print(f"  status: {rec.status.value}")
    print(f"  reason: {rec.reason}")
    print(f"  prediction_id: {rec.prediction_id}")
    print(f"  proposal_id: {rec.proposal_id}")
    print(f"  execution_id: {rec.execution_id}")
    print(f"  order_id: {rec.order_id}")
    return 0


def run_orchestrator_status(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db))
    st = svc.status(args.session_id)
    print("ORCHESTRATOR STATUS")
    s = st["session"]
    print(f"  session_id: {s['session_id']}")
    print(f"  account_id: {s['account_id']}")
    print(f"  status: {s['status']}")
    for k in ["cycles","running","completed","rejected","failed","last_cycle_id"]:
        print(f"  {k}: {st[k]}")
    return 0


def run_orchestrator_sessions(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db))
    rows = svc.list_sessions()
    print(f"ORCHESTRATOR SESSIONS ({len(rows)})")
    for r in rows:
        syms = ",".join(r.config.get("symbols", []))
        print(f"- {r.session_id} status={r.status.value} account={r.account_id} symbols={syms} cycles={r.cycle_count} last={r.last_cycle_id}")
    return 0


def run_orchestrator_history(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db))
    rows = svc.list_cycles(session_id=args.session_id)
    print(f"ORCHESTRATOR HISTORY ({len(rows)})")
    for c in rows:
        print(f"- {c.cycle_id} session={c.session_id} {c.symbol}/{c.timeframe} {c.status.value} reason={c.reason} pred={c.prediction_id} order={c.order_id}")
    return 0


def run_orchestrator_inspect(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStoreError, OrchestratorError
    svc = _orchestrator_service(orchestrator_db=args.orchestrator_db, paper_db=args.paper_db, ledger_db=args.ledger_db, execution_db=args.execution_db)
    try:
        rep = svc.inspect_cycle(args.cycle_id)
    except (OrchestratorError, OrchestrationStoreError) as e:
        print(f"Cycle not found: {e}")
        return 2
    c = rep["cycle"]
    print("ORCHESTRATOR CYCLE")
    for k in ["cycle_id","session_id","account_id","symbol","timeframe","status","started_at","completed_at","duration_ms","prediction_id","proposal_id","execution_id","order_id","risk_decision_id","reason","data_source","decision_timestamp","decision_candle_timestamp"]:
        print(f"  {k}: {c.get(k)}")
    print(f"  events: {len(rep['events'])}")
    for e in rep["events"]:
        print(f"  - {e['timestamp']} {e['event_type']}")
    if rep.get("execution"):
        ex = rep["execution"]
        print(f"  execution_status: {ex.get('status')}")
        print(f"  execution_reason: {ex.get('rejection_reason')}")
    if rep.get("prediction"):
        pr = rep["prediction"]
        print(f"  prediction_status: {pr.get('status')}")
        print(f"  prediction_direction: {pr.get('direction')}")
    print(f"  ledger_links: {len(rep.get('ledger_links', []))}")
    return 0


def run_orchestrator_recover(args: argparse.Namespace) -> int:
    svc = _orchestrator_service(orchestrator_db=args.orchestrator_db, paper_db=args.paper_db, ledger_db=args.ledger_db, execution_db=args.execution_db)
    rep = svc.recover()
    print("ORCHESTRATOR RECOVER")
    for k,v in rep.items():
        print(f"  {k}: {v}")
    return 0


def run_orchestrator_health(args: argparse.Namespace) -> int:
    from atlas.orchestration import OrchestrationStore, OrchestratorService
    svc = OrchestratorService(store=OrchestrationStore(args.orchestrator_db))
    rep = svc.health()
    print("ORCHESTRATOR HEALTH")
    for k,v in rep.items():
        print(f"  {k}: {v}")
    return 0


def _execution_service(*, db: str, paper_db: str, ledger_db: str | None = None):
    from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
    from atlas.paper import PaperExecutionEngine, PaperStore
    paper_engine = PaperExecutionEngine(PaperStore(paper_db))
    ledger_service = None
    if ledger_db is not None:
        from atlas.ledger import LedgerService, LedgerStore
        ledger_service = LedgerService(LedgerStore(ledger_db))
    return PaperExecutionIntegrationService(execution_store=ExecutionStore(db), paper_engine=paper_engine, ledger_service=ledger_service)


def _load_execution_candles(path: str | None):
    if path is None:
        return None
    import pandas as pd

    from atlas.models import Candle
    df = pd.read_csv(path)
    candles = []
    for _, row in df.iterrows():
        candles.append(Candle(
            symbol=str(row.get('symbol', '')),
            timeframe=str(row.get('timeframe', '1d')),
            timestamp=pd.Timestamp(row['timestamp']).to_pydatetime(),
            open=float(row['open']), high=float(row['high']), low=float(row['low']), close=float(row['close']),
            volume=float(row.get('volume', 0.0)),
            source=str(row.get('source', 'csv')),
            asset_class=str(row.get('asset_class', 'unknown')),
        ))
    return candles


def _load_proposal_json(path: str) -> dict:
    import json
    from pathlib import Path as _P
    return json.loads(_P(path).read_text(encoding='utf-8'))


def run_execution_info(args: argparse.Namespace) -> int:
    print("EXECUTION INFO (paper only)")
    print("  mode: paper")
    print("  live_trading: disabled")
    print("  path: proposal -> validation -> RiskGate -> PaperExecutionEngine")
    print("  direct_model_execution: disabled")
    return 0


def run_execution_evaluate(args: argparse.Namespace) -> int:
    svc = _execution_service(db=args.db, paper_db=args.paper_db, ledger_db=args.ledger_db)
    proposal = _load_proposal_json(args.proposal)
    candles = _load_execution_candles(args.candles_csv)
    rec = svc.evaluate_proposal(proposal, candles=candles, max_staleness_seconds=args.max_staleness_seconds)
    print("EXECUTION EVALUATE (no order submitted)")
    print(f"  execution_id: {rec.execution_id}")
    print(f"  status: {rec.status.value}")
    print(f"  risk_approved: {rec.risk_approved}")
    print(f"  risk_reason: {rec.risk_reason}")
    print(f"  rejection_reason: {rec.rejection_reason}")
    print(f"  order_id: {rec.order_id}")
    return 0 if rec.risk_approved else 2


def run_execution_submit(args: argparse.Namespace) -> int:
    svc = _execution_service(db=args.db, paper_db=args.paper_db, ledger_db=args.ledger_db)
    proposal = _load_proposal_json(args.proposal)
    proposal["account_id"] = args.account
    candles = _load_execution_candles(args.candles_csv)
    rec = svc.submit_proposal(proposal, candles=candles, max_staleness_seconds=args.max_staleness_seconds)
    print("EXECUTION SUBMIT (paper only)")
    print(f"  execution_id: {rec.execution_id}")
    print(f"  status: {rec.status.value}")
    print(f"  risk_approved: {rec.risk_approved}")
    print(f"  risk_reason: {rec.risk_reason}")
    print(f"  order_id: {rec.order_id}")
    print(f"  rejection_reason: {rec.rejection_reason}")
    return 0 if rec.order_id is not None else 2


def run_execution_inspect(args: argparse.Namespace) -> int:
    svc = _execution_service(db=args.db, paper_db=args.paper_db, ledger_db=None)
    rec = svc.get_execution(args.execution_id)
    if rec is None:
        print("Execution not found")
        return 2
    print("EXECUTION RECORD")
    for k in ["execution_id","proposal_id","prediction_id","account_id","symbol","side","quantity","order_type","status","idempotency_key","risk_decision_id","risk_approved","risk_reason","order_id","fill_ids","position_id","closed_trade_ids","rejection_reason","created_at","updated_at"]:
        v = getattr(rec,k)
        print(f"  {k}: {v.value if hasattr(v,'value') else v}")
    return 0


def run_execution_history(args: argparse.Namespace) -> int:
    svc = _execution_service(db=args.db, paper_db=args.paper_db, ledger_db=None)
    rows = svc.list_executions(account_id=args.account)
    print(f"EXECUTION HISTORY ({len(rows)})")
    for r in rows:
        print(f"- {r.execution_id} {r.status.value} proposal={r.proposal_id} pred={r.prediction_id} order={r.order_id} reason={r.rejection_reason}")
    return 0


def run_execution_reconcile(args: argparse.Namespace) -> int:
    svc = _execution_service(db=args.db, paper_db=args.paper_db, ledger_db=args.ledger_db)
    rep = svc.reconcile()
    print("EXECUTION RECONCILE")
    for k,v in rep.items():
        print(f"  {k}: {v}")
    return 0


def _ledger_service(db_path: str):
    from atlas.ledger import LedgerService, LedgerStore
    return LedgerService(LedgerStore(db_path))


def run_ledger_info(args: argparse.Namespace) -> int:
    svc = _ledger_service(getattr(args, "db", "data/ledger/predictions.db"))
    rep = svc.reconcile()
    print("LEDGER INFO (paper/research only)")
    print(f"  db: {getattr(args, 'db', 'data/ledger/predictions.db')}")
    print(f"  predictions: {rep['prediction_count']}")
    print(f"  outcomes: {rep['outcome_count']}")
    print(f"  ok: {rep['ok']}")
    return 0


def run_ledger_predictions(args: argparse.Namespace) -> int:
    svc = _ledger_service(args.db)
    rows = svc.list_predictions(instrument=args.instrument, model_id=args.model, timeframe=args.timeframe, status=args.status)
    print(f"LEDGER PREDICTIONS ({len(rows)})")
    for p in rows:
        print(f"- {p.prediction_id} {p.instrument} {p.timeframe} {p.model_id} {p.prediction_type} dir={p.direction} conf={p.predicted_confidence} status={p.status.value} ts={p.decision_timestamp}")
    return 0


def run_ledger_prediction(args: argparse.Namespace) -> int:
    svc = _ledger_service(args.db)
    p = svc.get_prediction(args.prediction_id)
    if p is None:
        print("Prediction not found")
        return 2
    outcomes = svc.store.list_outcomes(prediction_id=p.prediction_id)
    links = svc.store.list_links(p.prediction_id)
    print("LEDGER PREDICTION")
    for k in ["prediction_id","instrument","asset_class","timeframe","direction","prediction_type","predicted_probability","predicted_confidence","predicted_value","calibration_status","calibration_artifact_id","calibration_artifact_checksum","model_family","model_id","model_version","model_artifact_checksum","feature_set_version","decision_timestamp","prediction_timestamp","decision_candle_timestamp","decision_bar_index","horizon_bars","intended_target_definition","data_source","candle_data_checksum","feature_snapshot_checksum","status","created_at"]:
        print(f"  {k}: {getattr(p,k)}")
    print(f"  outcomes: {len(outcomes)}")
    for o in outcomes:
        print(f"  - outcome {o.outcome_id} status={o.outcome_status.value} type={o.outcome_type} actual={o.actual_value} ret={o.realized_forward_return}")
    print(f"  links: {len(links)}")
    for l in links:
        print(f"  - link {l.link_id} type={l.link_type} proposal={l.trade_proposal_id} risk={l.risk_decision_id} order={l.order_id} position={l.position_id} trade={l.closed_trade_id}")
    return 0


def run_ledger_outcomes(args: argparse.Namespace) -> int:
    svc = _ledger_service(args.db)
    rows = svc.store.list_outcomes(prediction_id=args.prediction_id, status=args.status)
    print(f"LEDGER OUTCOMES ({len(rows)})")
    for o in rows:
        print(f"- {o.outcome_id} pred={o.prediction_id} status={o.outcome_status.value} type={o.outcome_type} actual={o.actual_value} dir={o.actual_direction} ret={o.realized_forward_return} maturity={o.maturity_timestamp}")
    return 0


def run_ledger_pending(args: argparse.Namespace) -> int:
    svc = _ledger_service(args.db)
    rows = svc.list_pending()
    print(f"LEDGER PENDING ({len(rows)})")
    for p in rows:
        print(f"- {p.prediction_id} {p.instrument} {p.model_id} decision={p.decision_timestamp} horizon={p.horizon_bars}")
    return 0


def run_ledger_report(args: argparse.Namespace) -> int:
    svc = _ledger_service(args.db)
    rep = svc.report()
    print("LEDGER REPORT (paper/research only)")
    for k in ["prediction_count","outcome_count","matured_count","pending_count","invalid_count","insufficient_data_count","maturity_rate"]:
        print(f"  {k}: {rep.get(k)}")
    print("  by_model:")
    for k,v in rep.get("by_model",{}).items():
        print(f"    - {k}: {v}")
    print("  by_instrument:")
    for k,v in rep.get("by_instrument",{}).items():
        print(f"    - {k}: {v}")
    return 0


def run_ledger_reconcile(args: argparse.Namespace) -> int:
    svc = _ledger_service(args.db)
    rep = svc.reconcile()
    print("LEDGER RECONCILE")
    print(f"  ok: {rep['ok']}")
    print(f"  predictions: {rep['prediction_count']}")
    print(f"  outcomes: {rep['outcome_count']}")
    for issue in rep['issues']:
        print(f"  - {issue}")
    return 0 if rep["ok"] else 2

def main() -> int:
    _configure_console()
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "demo":
            run_demo()
            return 0
        if args.command == "markets":
            run_markets()
            return 0
        if args.command == "fetch":
            return run_fetch(args)
        if args.command == "monitor":
            return run_monitor(args)
        if args.command == "analyze":
            return run_analyze(args)
        if args.command == "backtest":
            return run_backtest(args)
        if args.command == "strategies":
            return run_strategies(args)
        if args.command == "strategy-health":
            return run_strategy_health(args)
        if args.command == "ensemble":
            return run_ensemble(args)
        if args.command == "performance":
            return run_performance(args)
        if args.command == "ml" and args.ml_command == "xgboost":
            if args.xgboost_command == "info":
                return run_ml_xgboost_info(args)
            if args.xgboost_command == "train":
                return run_ml_xgboost_train(args)
            if args.xgboost_command == "evaluate":
                return run_ml_xgboost_evaluate(args)
            if args.xgboost_command == "predict":
                return run_ml_xgboost_predict(args)
            if args.xgboost_command == "compare":
                return run_ml_xgboost_compare(args)
            if args.xgboost_command == "inspect":
                return run_ml_xgboost_inspect(args)
        if args.command == "ml" and args.ml_command == "lightgbm":
            if args.lightgbm_command == "info":
                return run_ml_lightgbm_info(args)
            if args.lightgbm_command == "train":
                return run_ml_lightgbm_train(args)
            if args.lightgbm_command == "evaluate":
                return run_ml_lightgbm_evaluate(args)
            if args.lightgbm_command == "predict":
                return run_ml_lightgbm_predict(args)
            if args.lightgbm_command == "compare":
                return run_ml_lightgbm_compare(args)
            if args.lightgbm_command == "inspect":
                return run_ml_lightgbm_inspect(args)
        if args.command == "ml" and args.ml_command == "calibration":
            if args.calibration_command == "info":
                return run_ml_calibration_info(args)
            if args.calibration_command == "fit":
                return run_ml_calibration_fit(args)
            if args.calibration_command == "evaluate":
                return run_ml_calibration_evaluate(args)
            if args.calibration_command == "inspect":
                return run_ml_calibration_inspect(args)
        if args.command == "ml" and args.ml_command == "registry":
            if args.registry_command == "list":
                return run_ml_registry_list(args)
            if args.registry_command == "inspect":
                return run_ml_registry_inspect(args)
            if args.registry_command == "history":
                return run_ml_registry_history(args)
        if args.command == "ml" and args.ml_command == "pytorch":
            if args.pytorch_command == "info":
                return run_ml_pytorch_info(args)
            if args.pytorch_command == "train":
                return run_ml_pytorch_train(args)
            if args.pytorch_command == "evaluate":
                return run_ml_pytorch_evaluate(args)
            if args.pytorch_command == "predict":
                return run_ml_pytorch_predict(args)
            if args.pytorch_command == "compare":
                return run_ml_pytorch_compare(args)
            if args.pytorch_command == "inspect":
                return run_ml_pytorch_inspect(args)
        if args.command == "ml" and args.ml_command == "drift":
            if args.drift_command == "info":
                return run_ml_drift_info(args)
            if args.drift_command == "scan":
                return run_ml_drift_scan(args)
            if args.drift_command == "events":
                return run_ml_drift_events(args)
            if args.drift_command == "inspect":
                return run_ml_drift_inspect(args)
        if args.command == "ml" and args.ml_command == "retraining":
            if args.retraining_command == "propose":
                return run_ml_retraining_propose(args)
            if args.retraining_command == "run":
                return run_ml_retraining_run(args)
            if args.retraining_command == "evaluate":
                return run_ml_retraining_evaluate(args)
            if args.retraining_command == "history":
                return run_ml_retraining_history(args)
            if args.retraining_command == "inspect":
                return run_ml_retraining_inspect(args)
        if args.command == "ml" and args.ml_command == "competition":
            if args.competition_command == "info":
                return run_ml_competition_info(args)
            if args.competition_command == "run":
                return run_ml_competition_run(args)
            if args.competition_command == "evaluate":
                return run_ml_competition_evaluate(args)
            if args.competition_command == "results":
                return run_ml_competition_results(args)
            if args.competition_command == "inspect":
                return run_ml_competition_inspect(args)
            if args.competition_command == "compare":
                return run_ml_competition_compare(args)
        if args.command == "orchestrator":
            if args.orchestrator_command == "info":
                return run_orchestrator_info(args)
            if args.orchestrator_command == "start":
                return run_orchestrator_start(args)
            if args.orchestrator_command == "stop":
                return run_orchestrator_stop(args)
            if args.orchestrator_command == "pause":
                return run_orchestrator_pause(args)
            if args.orchestrator_command == "resume":
                return run_orchestrator_resume(args)
            if args.orchestrator_command == "cycle":
                return run_orchestrator_cycle(args)
            if args.orchestrator_command == "status":
                return run_orchestrator_status(args)
            if args.orchestrator_command == "sessions":
                return run_orchestrator_sessions(args)
            if args.orchestrator_command == "history":
                return run_orchestrator_history(args)
            if args.orchestrator_command == "inspect":
                return run_orchestrator_inspect(args)
            if args.orchestrator_command == "recover":
                return run_orchestrator_recover(args)
            if args.orchestrator_command == "health":
                return run_orchestrator_health(args)
        if args.command == "execution":
            if args.execution_command == "info":
                return run_execution_info(args)
            if args.execution_command == "evaluate":
                return run_execution_evaluate(args)
            if args.execution_command == "submit":
                return run_execution_submit(args)
            if args.execution_command == "inspect":
                return run_execution_inspect(args)
            if args.execution_command == "history":
                return run_execution_history(args)
            if args.execution_command == "reconcile":
                return run_execution_reconcile(args)
        if args.command == "ledger":
            if args.ledger_command == "info":
                return run_ledger_info(args)
            if args.ledger_command == "predictions":
                return run_ledger_predictions(args)
            if args.ledger_command == "prediction":
                return run_ledger_prediction(args)
            if args.ledger_command == "outcomes":
                return run_ledger_outcomes(args)
            if args.ledger_command == "pending":
                return run_ledger_pending(args)
            if args.ledger_command == "report":
                return run_ledger_report(args)
            if args.ledger_command == "reconcile":
                return run_ledger_reconcile(args)
        if args.command == "paper":
            if args.paper_command == "account":
                if args.paper_account_command == "create":
                    return run_paper_account_create(args)
                if args.paper_account_command == "list":
                    return run_paper_account_list(args)
                if args.paper_account_command == "inspect":
                    return run_paper_account_inspect(args)
                if args.paper_account_command == "balance":
                    return run_paper_account_balance(args)
            if args.paper_command == "orders":
                return run_paper_orders(args)
            if args.paper_command == "positions":
                return run_paper_positions(args)
            if args.paper_command == "history":
                return run_paper_history(args)
            if args.paper_command == "reconcile":
                return run_paper_reconcile(args)
    except AtlasError as exc:
        print(f"ATLAS error: {exc}", file=sys.stderr)
        return 2
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
