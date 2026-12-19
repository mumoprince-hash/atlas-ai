"""ATLAS strategy agent: backtest + numeric gates + optional LLM rationale.

Pipeline stages (also emitted as streaming events):
    1. loading_data
    2. computing_indicators
    3. backtesting
    4. evaluating_gates
    5. llm_rationale
    6. done

The agent is honest: when no LLM is configured it uses a deterministic rationale;
:data:`decision.approved` is ``True`` only when every numeric gate passes. An
overfit (train >> test) strategy is rejected by the train/test gap gate.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from atlas.models import Candle
from atlas.intelligence import indicators as _ind
from atlas.intelligence.llm import (
    LlmProvider,
    LlmUnavailable,
    default_provider,
    parse_strategy_response,
    stub_strategy_response,
)


@dataclass(frozen=True)
class GateConfig:
    min_sharpe: float = 1.5
    max_drawdown: float = 0.25
    max_train_test_gap: float = 0.8
    min_trades: int = 3


@dataclass
class StageEvent:
    stage: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def _sma_crossover_backtest(
    candles: Sequence[Candle], fast: int = 20, slow: int = 50
) -> dict:
    """Simple long-only SMA crossover backtest. Returns metrics + trade PnLs."""
    closes = [float(c.close) for c in candles]
    n = len(closes)
    if n < slow + 2:
        return {
            "trades": 0,
            "win_rate": None,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "total_return_pct": 0.0,
            "equity": [100.0],
            "trade_pnls": [],
        }
    fast_sma = _ind.sma(closes, fast)
    slow_sma = _ind.sma(closes, slow)
    equity = 100.0
    curve = [equity]
    trade_pnls: list[float] = []
    in_pos = False
    entry = 0.0
    for i in range(slow, n):
        if fast_sma[i] is None or slow_sma[i] is None or fast_sma[i - 1] is None:
            curve.append(equity)
            continue
        if not in_pos and fast_sma[i] > slow_sma[i] and fast_sma[i - 1] <= slow_sma[i - 1]:
            in_pos = True
            entry = closes[i]
        elif in_pos and fast_sma[i] < slow_sma[i] and fast_sma[i - 1] >= slow_sma[i - 1]:
            ret = (closes[i] - entry) / entry if entry else 0.0
            trade_pnls.append(ret)
            equity *= 1.0 + ret
            in_pos = False
        curve.append(equity)
    if in_pos:
        ret = (closes[-1] - entry) / entry if entry else 0.0
        trade_pnls.append(ret)
        equity *= 1.0 + ret
        curve[-1] = equity

    trades = len(trade_pnls)
    wins = [p for p in trade_pnls if p > 0]
    win_rate = len(wins) / trades if trades else None
    total_return_pct = (equity - 100.0)
    # per-trade sharpe (no annualization assumption for an event-driven backtest)
    if trades >= 2:
        mean_r = sum(trade_pnls) / trades
        var = sum((p - mean_r) ** 2 for p in trade_pnls) / (trades - 1)
        import math

        sharpe = mean_r / math.sqrt(var) if var > 0 else 0.0
    else:
        sharpe = 0.0
    # max drawdown on the equity curve
    peak = curve[0]
    mdd = 0.0
    for v in curve:
        peak = max(peak, v)
        if peak > 0:
            mdd = max(mdd, (peak - v) / peak)
    return {
        "trades": trades,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "total_return_pct": total_return_pct,
        "equity": curve,
        "trade_pnls": trade_pnls,
    }


def _check_gates(metrics: dict, train_metrics: dict, test_metrics: dict, gates: GateConfig) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if metrics["trades"] < gates.min_trades:
        reasons.append(f"trades {metrics['trades']} < min_trades {gates.min_trades}")
    if metrics["sharpe"] < gates.min_sharpe:
        reasons.append(f"sharpe {metrics['sharpe']:.3f} < min {gates.min_sharpe}")
    if metrics["max_drawdown"] > gates.max_drawdown:
        reasons.append(f"max_drawdown {metrics['max_drawdown']:.3f} > max {gates.max_drawdown}")
    gap = abs(train_metrics.get("sharpe", 0.0) - test_metrics.get("sharpe", 0.0))
    if gap > gates.max_train_test_gap:
        reasons.append(f"train/test sharpe gap {gap:.3f} > max {gates.max_train_test_gap}")
    return (len(reasons) == 0, reasons)


class StrategyAgent:
    """Runs the backtest + gate pipeline and (optionally) an LLM rationale pass."""

    def __init__(
        self,
        llm: LlmProvider | None = None,
        gates: GateConfig | None = None,
    ) -> None:
        self._llm = llm
        self._gates = gates or GateConfig()

    def analyze(
        self,
        symbol: str,
        candles: Sequence[Candle],
        *,
        fast: int = 20,
        slow: int = 50,
        emit: "callable[[StageEvent], None] | None" = None,
    ) -> dict:
        def _emit(stage: str, message: str) -> None:
            if emit is not None:
                emit(StageEvent(stage=stage, message=message))

        candles = list(candles)
        _emit("loading_data", f"loaded {len(candles)} candles for {symbol}")

        closes = [float(c.close) for c in candles]
        rsi = _ind.latest(_ind.rsi(closes, 14))
        _emit("computing_indicators", f"RSI(14)={rsi}")

        _emit("backtesting", f"running SMA({fast}/{slow}) crossover backtest")
        metrics = _sma_crossover_backtest(candles, fast, slow)

        # Train/test split (chronological, last 30% held out) for overfit gate.
        split = int(len(candles) * 0.7)
        train_metrics = _sma_crossover_backtest(candles[:split], fast, slow) if split > slow else metrics
        test_metrics = _sma_crossover_backtest(candles[split:], fast, slow) if (len(candles) - split) > slow else metrics

        approved, reasons = _check_gates(metrics, train_metrics, test_metrics, self._gates)
        _emit("evaluating_gates", "approved" if approved else f"rejected: {'; '.join(reasons)}")

        # --- LLM rationale (best-effort; deterministic stub when unavailable) ---
        rationale_doc: dict = {}
        llm_used = False
        prompt = (
            f"Produce JSON with decision/symbol/side/entry/stop/target/rationale and "
            f"metrics/sharpe={metrics['sharpe']:.3f} for {symbol}."
        )
        try:
            if self._llm is not None and self._llm.available():
                text = self._llm.complete(prompt, max_tokens=256)
                rationale_doc = parse_strategy_response(text)
                llm_used = True
            else:
                provider = default_provider()
                if provider.available():
                    text = provider.complete(prompt, max_tokens=256)
                    rationale_doc = parse_strategy_response(text)
                    llm_used = True
                else:
                    rationale_doc = parse_strategy_response(stub_strategy_response(symbol=symbol))
        except Exception:  # noqa: BLE001 - a slow/down LLM must degrade to the stub, never 500 the API
            llm_used = False
            rationale_doc = parse_strategy_response(stub_strategy_response(symbol=symbol))
        _emit("llm_rationale", "live LLM" if llm_used else "deterministic stub (no LLM configured)")

        # Numeric truth overrides any LLM claim: approved comes from gates only.
        llm_decision = rationale_doc.get("decision", {}) if isinstance(rationale_doc, dict) else {}
        # Local models often emit "decision": "hold" instead of an object. Normalize
        # rather than crash — and never let the LLM override the numeric gate result.
        if not isinstance(llm_decision, dict):
            llm_decision = {"side": str(llm_decision)} if llm_decision else {}
        decision = {
            "approved": approved,
            "symbol": symbol,
            "side": llm_decision.get("side", "hold"),
            "entry": llm_decision.get("entry"),
            "stop": llm_decision.get("stop"),
            "target": llm_decision.get("target"),
            "rationale": llm_decision.get("rationale", "no rationale"),
            "rejection_reasons": reasons,
        }
        gate_values = {
            "min_sharpe": self._gates.min_sharpe,
            "max_drawdown": self._gates.max_drawdown,
            "max_train_test_gap": self._gates.max_train_test_gap,
            "min_trades": self._gates.min_trades,
            "actual_sharpe": metrics["sharpe"],
            "actual_max_drawdown": metrics["max_drawdown"],
            "train_sharpe": train_metrics.get("sharpe"),
            "test_sharpe": test_metrics.get("sharpe"),
            "train_test_gap": abs(train_metrics.get("sharpe", 0.0) - test_metrics.get("sharpe", 0.0)),
            "trades": metrics["trades"],
        }
        _emit("done", "analysis complete")
        return {
            "decision": decision,
            "gates": gate_values,
            "metrics": metrics,
            "llm_used": llm_used,
            "symbol": symbol,
        }
