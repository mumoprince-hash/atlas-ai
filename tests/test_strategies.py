"""Tests for ATLAS strategy families."""

import datetime as dt
import random
from datetime import UTC, timedelta

from atlas.intelligence.base import Prediction
from atlas.models import Candle
from atlas.strategies.breakout import BreakoutStrategy
from atlas.strategies.mean_reversion import MeanReversionStrategy
from atlas.strategies.momentum import MomentumStrategy
from atlas.strategies.regime_switching import RegimeSwitchingStrategy
from atlas.strategies.trend import TrendStrategy
from atlas.strategies.volatility import VolatilityAwareStrategy
from atlas.wfvalid.strategy_interface import StrategyInterface


def test_trend_interface():
    """Test TrendStrategy implements StrategyInterface."""
    assert issubclass(TrendStrategy, StrategyInterface)
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(50)
    ]
    s = TrendStrategy(fast_period=10, slow_period=30, min_bars=30)
    decision = s.decide(candles)
    assert decision is None or isinstance(decision, Prediction)
    print("  TrendStrategy: interface compliance OK")


def test_mean_regression_interface():
    """Test MeanReversionStrategy implements StrategyInterface."""
    assert issubclass(MeanReversionStrategy, StrategyInterface)
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(80)
    ]
    s = MeanReversionStrategy(bb_period=20, rsi_period=14, min_bars=50)
    decision = s.decide(candles)
    assert decision is None or isinstance(decision, Prediction)
    print("  MeanReversionStrategy: interface compliance OK")


def test_momentum_interface():
    """Test MomentumStrategy implements StrategyInterface."""
    assert issubclass(MomentumStrategy, StrategyInterface)
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(80)
    ]
    s = MomentumStrategy(fast_period=10, slow_period=30, min_bars=50)
    decision = s.decide(candles)
    assert decision is None or isinstance(decision, Prediction)
    print("  MomentumStrategy: interface compliance OK")


def test_breakout_interface():
    """Test BreakoutStrategy implements StrategyInterface."""
    assert issubclass(BreakoutStrategy, StrategyInterface)
    # Create data with a breakout: 20 flat bars + 1 breakout bar
    candles = []
    for i in range(20):
        candles.append(Candle(symbol="TEST/USD", timeframe="1d",
                              timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                              open=100.0, high=100.0, low=100.0, close=100.0, volume=1000))
    candles.append(Candle(symbol="TEST/USD", timeframe="1d",
                          timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=20),
                          open=101.6, high=102.1, low=100.5, close=101.6, volume=1000))
    s = BreakoutStrategy(channel_period=20, breakout_bars=1, min_bars=21)
    decision = s.decide(candles)
    assert decision is None or isinstance(decision, Prediction)
    print("  BreakoutStrategy: interface compliance OK")


def test_volatility_interface():
    """Test VolatilityAwareStrategy implements StrategyInterface."""
    from atlas.strategies.trend import TrendStrategy
    assert issubclass(VolatilityAwareStrategy, StrategyInterface)
    wrapped = TrendStrategy(fast_period=10, slow_period=30, min_bars=30)
    volatility = VolatilityAwareStrategy(wrapped_strategy=wrapped, atr_period=14,
                                          vol_threshold_high=0.03, vol_threshold_low=0.01,
                                          size_factor_high=0.5, size_factor_low=1.5,
                                          stop_multiplier=2.0, min_bars=30)
    # Test with too few candles
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(20)
    ]
    decision = volatility.decide(candles)
    assert decision is None or isinstance(decision, Prediction)
    print("  VolatilityAwareStrategy: interface compliance OK")


def test_regime_switching_interface():
    """Test RegimeSwitchingStrategy implements StrategyInterface."""
    from atlas.intelligence.regime import Regime
    assert issubclass(RegimeSwitchingStrategy, StrategyInterface)
    
    # Create strategies dict
    from atlas.strategies.trend import TrendStrategy
    
    strategies = {
        Regime.TREND_UP: TrendStrategy(fast_period=10, slow_period=30, min_bars=30),
        Regime.TREND_DOWN: TrendStrategy(fast_period=10, slow_period=30, min_bars=30),
    }
    default = TrendStrategy(fast_period=10, slow_period=30, min_bars=30)
    
    switcher = RegimeSwitchingStrategy(strategies=strategies, default_strategy=default, min_bars=30)
    assert issubclass(type(switcher), StrategyInterface)
    print("  RegimeSwitchingStrategy: interface compliance OK")


def test_safe_prediction():
    """Test safe_prediction factory function."""
    from atlas.wfvalid.strategy_interface import safe_prediction
    pred = safe_prediction(symbol="TEST/USD", timeframe="1d", direction=1,
                           probability=0.6, confidence=0.5,
                           rationale="test rationale", engine="test_strategy")
    assert isinstance(pred, Prediction)
    assert pred.symbol == "TEST/USD"
    assert pred.direction == 1
    assert pred.probability == 0.6
    assert pred.engine == "test_strategy"
    print("  safe_prediction: correct Prediction object")


def test_trend_insufficient_data():
    """Test TrendStrategy returns None with insufficient data."""
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(20)
    ]
    s = TrendStrategy(fast_period=10, slow_period=30, min_bars=50)
    decision = s.decide(candles)
    assert decision is None
    print("  TrendStrategy: None with insufficient data")


def test_mean_reversion_insufficient_data():
    """Test MeanReversionStrategy returns None with insufficient data."""
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(20)
    ]
    s = MeanReversionStrategy(bb_period=20, bb_deviations=2.0, rsi_period=14,
                               rsi_oversold=30.0, rsi_overbought=70.0, min_bars=50)
    decision = s.decide(candles)
    assert decision is None
    print("  MeanReversionStrategy: None with insufficient data")


def test_momentum_insufficient_data():
    """Test MomentumStrategy returns None with insufficient data."""
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(20)
    ]
    s = MomentumStrategy(fast_period=10, slow_period=30, min_bars=50)
    decision = s.decide(candles)
    assert decision is None
    print("  MomentumStrategy: None with insufficient data")


def test_breakout_insufficient_data():
    """Test BreakoutStrategy returns None with insufficient data."""
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=100.0, low=100.0, close=100.0, volume=1000)
        for i in range(10)
    ]
    s = BreakoutStrategy(channel_period=20, breakout_bars=1, min_bars=21)
    decision = s.decide(candles)
    assert decision is None
    print("  BreakoutStrategy: None with insufficient data")


def test_volatility_with_no_wrapped_decision():
    """Test VolatilityAwareStrategy returns None when wrapped strategy returns None."""
    from atlas.strategies.trend import TrendStrategy
    wrapped = TrendStrategy(fast_period=10, slow_period=30, min_bars=50)
    volatility = VolatilityAwareStrategy(wrapped_strategy=wrapped, atr_period=14,
                                          vol_threshold_high=0.03, vol_threshold_low=0.01,
                                          size_factor_high=0.5, size_factor_low=1.5,
                                          stop_multiplier=2.0, min_bars=50)
    
    # Not enough data for wrapped strategy
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(20)
    ]
    decision = volatility.decide(candles)
    assert decision is None
    print("  VolatilityAwareStrategy: None when wrapped strategy returns None")


def test_regime_switching_insufficient_data():
    """Test RegimeSwitchingStrategy returns None with insufficient data."""
    from atlas.intelligence.regime import Regime
    from atlas.strategies.trend import TrendStrategy
    
    strategies = {
        Regime.TREND_UP: TrendStrategy(fast_period=10, slow_period=30, min_bars=30),
        Regime.TREND_DOWN: TrendStrategy(fast_period=10, slow_period=30, min_bars=30),
    }
    default = TrendStrategy(fast_period=10, slow_period=30, min_bars=30)
    
    switcher = RegimeSwitchingStrategy(strategies=strategies, default_strategy=default, min_bars=50)
    
    candles = [
        Candle(symbol="TEST/USD", timeframe="1d",
               timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
               open=100.0, high=101.0, low=99.0, close=100.0, volume=1000)
        for i in range(20)
    ]
    decision = switcher.decide(candles)
    assert decision is None
    print("  RegimeSwitchingStrategy: None with insufficient data")


def test_all_strategies_produce_valid_predictions():
    """Test that all strategies produce valid Prediction | None outputs."""
    candles_uptrend = []
    for i in range(80):
        candles_uptrend.append(Candle(
            symbol="TEST/USD", timeframe="1d",
            timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
            open=100.0 + i * 0.15, high=101.0 + i * 0.15,
            low=99.0 + i * 0.15, close=100.0 + i * 0.15 + 0.5, volume=1000
        ))
    
    candles_range = []
    random.seed(42)
    for i in range(80):
        price = 100.0 + random.uniform(-1.0, 1.0)
        candles_range.append(Candle(
            symbol="TEST/USD", timeframe="1d",
            timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
            open=price, high=price+1.0, low=price-1.0, close=price, volume=1000
        ))
    
    # Trend
    s_trend = TrendStrategy(fast_period=10, slow_period=30, min_bars=50)
    d1 = s_trend.decide(candles_uptrend)
    assert d1 is None or (isinstance(d1, Prediction) and d1.direction in (-1, 0, 1))
    
    # Mean reversion
    s_mr = MeanReversionStrategy(bb_period=20, bb_deviations=2.0, rsi_period=14,
                                    rsi_oversold=30.0, rsi_overbought=70.0, min_bars=50)
    d2 = s_mr.decide(candles_range)
    assert d2 is None or (isinstance(d2, Prediction) and d2.direction in (-1, 0, 1))
    
    # Momentum
    s_mom = MomentumStrategy(fast_period=10, slow_period=30, min_bars=50)
    d3 = s_mom.decide(candles_uptrend)
    assert d3 is None or (isinstance(d3, Prediction) and d3.direction in (-1, 0, 1))
    
    # Breakout
    candles_breakout = []
    for i in range(20):
        candles_breakout.append(Candle(symbol="TEST/USD", timeframe="1d",
                                      timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                                      open=100.0, high=100.0, low=100.0, close=100.0, volume=1000))
    candles_breakout.append(Candle(symbol="TEST/USD", timeframe="1d",
                                  timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=20),
                                  open=101.6, high=102.1, low=100.5, close=101.6, volume=1000))
    s_break = BreakoutStrategy(channel_period=20, breakout_bars=1, min_bars=21)
    d4 = s_break.decide(candles_breakout)
    assert d4 is None or (isinstance(d4, Prediction) and d4.direction in (-1, 0, 1))
    
    # Volatility (wrapped)
    from atlas.strategies.volatility import VolatilityAwareStrategy
    vol = VolatilityAwareStrategy(wrapped_strategy=s_trend, atr_period=14,
                                   vol_threshold_high=0.03, vol_threshold_low=0.01,
                                   size_factor_high=0.5, size_factor_low=1.5,
                                   stop_multiplier=2.0, min_bars=50)
    d5 = vol.decide(candles_uptrend)
    assert d5 is None or (isinstance(d5, Prediction) and d5.direction in (-1, 0, 1))
    
    # Regime switching
    from atlas.intelligence.regime import Regime
    from atlas.strategies.regime_switching import RegimeSwitchingStrategy
    strategies = {
        Regime.TREND_UP: s_trend,
        Regime.TREND_DOWN: s_trend,
    }
    default = s_trend
    switcher = RegimeSwitchingStrategy(strategies=strategies, default_strategy=default, min_bars=50)
    d6 = switcher.decide(candles_uptrend)
    assert d6 is None or (isinstance(d6, Prediction) and d6.direction in (-1, 0, 1))
    
    print("  All strategies: valid Prediction | None outputs")


if __name__ == "__main__":
    test_trend_interface()
    test_mean_regression_interface()
    test_momentum_interface()
    test_breakout_interface()
    test_volatility_interface()
    test_regime_switching_interface()
    test_safe_prediction()
    test_trend_insufficient_data()
    test_mean_reversion_insufficient_data()
    test_momentum_insufficient_data()
    test_breakout_insufficient_data()
    test_volatility_with_no_wrapped_decision()
    test_regime_switching_insufficient_data()
    test_all_strategies_produce_valid_predictions()
    print("\nAll strategy family tests passed!")