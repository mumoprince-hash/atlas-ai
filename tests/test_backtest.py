from datetime import UTC, datetime, timedelta

import pytest

from atlas.backtest.costs import CostModel
from atlas.backtest.engine import BacktestConfig, BacktestDecision, Backtester
from atlas.backtest.strategy import IntelligenceStrategy
from atlas.models import Candle

START = datetime(2024, 1, 1, tzinfo=UTC)


def flat_candles(count=30, price=100.0, spread=0.5):
    return [
        Candle(
            symbol="TEST/USD",
            timeframe="1d",
            timestamp=START + timedelta(days=index),
            open=price,
            high=price + spread,
            low=price - spread,
            close=price,
            volume=1000,
        )
        for index in range(count)
    ]


def custom_candles(rows):
    return [
        Candle(
            symbol="TEST/USD",
            timeframe="1d",
            timestamp=START + timedelta(days=index),
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=1000,
        )
        for index, (open_, high, low, close) in enumerate(rows)
    ]


def zero_costs():
    return CostModel(fee_bps=0.0, spread_bps=0.0, slippage_bps=0.0)


def test_signals_execute_on_the_next_bar_and_never_see_the_future():
    candles = flat_candles(12)
    seen = []

    def strategy(history, current):
        seen.append(len(history))
        if len(history) == 5:
            return BacktestDecision(target=1, stop_distance=5.0)
        return None

    result = Backtester(
        BacktestConfig(risk_per_trade=0.01), zero_costs()
    ).run(candles, strategy)

    assert seen == list(range(1, 12))
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_time == candles[5].timestamp
    assert trade.entry_price == pytest.approx(candles[5].open)
    assert trade.exit_reason == "end_of_data"
    assert trade.exit_time == candles[-1].timestamp


def test_costs_reduce_net_pnl_and_are_reported():
    candles = flat_candles(20)

    def strategy(history, current):
        if len(history) == 3:
            return BacktestDecision(target=1, stop_distance=5.0)
        return None

    free = Backtester(
        BacktestConfig(risk_per_trade=0.01), zero_costs()
    ).run(candles, strategy)
    costly = Backtester(
        BacktestConfig(risk_per_trade=0.01),
        CostModel(fee_bps=10.0, spread_bps=20.0, slippage_bps=10.0),
    ).run(candles, strategy)

    assert free.trades and costly.trades
    assert costly.trades[0].net_pnl < free.trades[0].net_pnl
    assert costly.metrics.total_fees > 0
    assert costly.trades[0].fees > 0


def test_stop_loss_exits_at_the_stop_price():
    candles = custom_candles(
        [
            (100, 100.5, 99.5, 100),
            (100, 100.5, 99.5, 100),
            (100, 100.5, 99.5, 100),
            (100, 101.0, 99.5, 100),
            (100, 100.5, 98.0, 99),
            (99, 99.5, 98.5, 99),
        ]
    )

    def strategy(history, current):
        if len(history) == 3:
            return BacktestDecision(target=1, stop_distance=1.0)
        return None

    result = Backtester(
        BacktestConfig(risk_per_trade=0.01), zero_costs()
    ).run(candles, strategy)

    trade = result.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(99.0)
    assert trade.net_pnl < 0


def test_take_profit_exits_at_the_target():
    candles = custom_candles(
        [
            (100, 100.5, 99.5, 100),
            (100, 100.5, 99.5, 100),
            (100, 100.5, 99.5, 100),
            (100, 101.0, 99.5, 100),
            (100, 103.0, 99.5, 102.5),
            (102, 102.5, 101.5, 102),
        ]
    )

    def strategy(history, current):
        if len(history) == 3:
            return BacktestDecision(
                target=1, stop_distance=1.0, take_profit_distance=2.0
            )
        return None

    result = Backtester(
        BacktestConfig(risk_per_trade=0.01), zero_costs()
    ).run(candles, strategy)

    trade = result.trades[0]
    assert trade.exit_reason == "take_profit"
    assert trade.exit_price == pytest.approx(102.0)
    assert trade.net_pnl > 0


def test_stop_is_assumed_first_when_a_bar_hits_both_levels():
    candles = custom_candles(
        [
            (100, 100.5, 99.5, 100),
            (100, 100.5, 99.5, 100),
            (100, 100.5, 99.5, 100),
            (100, 101.0, 99.5, 100),
            (100, 103.0, 98.0, 100),
            (100, 100.5, 99.5, 100),
        ]
    )

    def strategy(history, current):
        if len(history) == 3:
            return BacktestDecision(
                target=1, stop_distance=1.0, take_profit_distance=2.0
            )
        return None

    result = Backtester(
        BacktestConfig(risk_per_trade=0.01), zero_costs()
    ).run(candles, strategy)

    trade = result.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(99.0)


def test_reversal_closes_the_old_side_and_opens_the_new_one():
    candles = flat_candles(20)

    def strategy(history, current):
        if len(history) == 3:
            return BacktestDecision(target=1, stop_distance=10.0)
        if len(history) == 8:
            return BacktestDecision(target=-1, stop_distance=10.0)
        return None

    result = Backtester(
        BacktestConfig(risk_per_trade=0.01), zero_costs()
    ).run(candles, strategy)

    assert len(result.trades) == 2
    first, second = result.trades
    assert first.side == "buy"
    assert first.exit_reason == "signal"
    assert first.exit_time == candles[8].timestamp
    assert second.side == "sell"
    assert second.exit_reason == "end_of_data"


def test_max_hold_exits_on_the_configured_bar():
    candles = flat_candles(30)

    def strategy(history, current):
        if len(history) == 3:
            return BacktestDecision(target=1, stop_distance=10.0)
        return None

    result = Backtester(
        BacktestConfig(risk_per_trade=0.01, max_hold_bars=5), zero_costs()
    ).run(candles, strategy)

    trade = result.trades[0]
    assert trade.exit_reason == "max_hold"
    assert trade.bars_held == 5


def test_engine_rejects_unordered_candles():
    candles = flat_candles(5)
    candles[2] = Candle(
        symbol="TEST/USD",
        timeframe="1d",
        timestamp=candles[0].timestamp,
        open=100,
        high=101,
        low=99,
        close=100,
    )

    with pytest.raises(ValueError):
        Backtester().run(candles, lambda history, current: None)


def test_a_directional_decision_requires_a_stop():
    with pytest.raises(ValueError):
        BacktestDecision(target=1, stop_distance=0.0)


def test_intelligence_strategy_runs_end_to_end_without_lookahead():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    closes = [100.0 + 0.25 * index + 2.0 * ((index % 5) - 2) for index in range(140)]
    candles = []
    for index, close in enumerate(closes):
        previous = closes[index - 1] if index else close
        candles.append(
            Candle(
                symbol="TEST/USD",
                timeframe="1d",
                timestamp=start + timedelta(days=index),
                open=previous,
                high=max(previous, close) + 0.5,
                low=min(previous, close) - 0.5,
                close=close,
                volume=1000,
            )
        )
    strategy = IntelligenceStrategy()
    result = Backtester().run(candles, strategy)

    assert result.bars == len(candles)
    assert result.prediction_count > 0
    assert result.ending_equity > 0
    assert result.calibration.samples <= result.prediction_count
