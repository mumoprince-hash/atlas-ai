import math
from datetime import UTC, datetime, timedelta

import pytest

from atlas.backtest.metrics import calibration_curve, compute_metrics
from atlas.backtest.results import EquityPoint, Trade

START = datetime(2024, 1, 1, tzinfo=UTC)


def equity_point(day, equity, exposure, drawdown):
    return EquityPoint(
        timestamp=START + timedelta(days=day),
        equity=equity,
        exposure=exposure,
        drawdown=drawdown,
    )


def trade(net_pnl, fees=0.1, bars_held=2):
    return Trade(
        symbol="TEST/USD",
        side="buy",
        quantity=1.0,
        entry_time=START,
        entry_price=100.0,
        exit_time=START + timedelta(days=bars_held),
        exit_price=100.0 + net_pnl,
        gross_pnl=net_pnl + fees,
        fees=fees,
        net_pnl=net_pnl,
        bars_held=bars_held,
        exit_reason="test",
        confidence=0.5,
        probability=0.6,
    )


def test_metrics_report_return_drawdown_profit_factor_and_expectancy():
    curve = [
        equity_point(0, 100.0, 0, 0.0),
        equity_point(1, 110.0, 1, 0.0),
        equity_point(2, 105.0, 1, 105.0 / 110.0 - 1.0),
        equity_point(3, 120.0, 0, 0.0),
    ]
    metrics = compute_metrics(
        curve, [trade(10.0), trade(-5.0)], timeframe="1d", starting_equity=100.0
    )

    assert metrics.ending_equity == pytest.approx(120.0)
    assert metrics.net_return == pytest.approx(0.20)
    assert metrics.max_drawdown == pytest.approx(1.0 - 105.0 / 110.0)
    assert metrics.profit_factor == pytest.approx(2.0)
    assert metrics.trades == 2
    assert metrics.wins == 1
    assert metrics.losses == 1
    assert metrics.win_rate == pytest.approx(0.5)
    assert metrics.average_win == pytest.approx(10.0)
    assert metrics.average_loss == pytest.approx(-5.0)
    assert metrics.expectancy == pytest.approx(2.5)
    assert metrics.exposure == pytest.approx(0.5)
    assert math.isfinite(metrics.sharpe)
    assert math.isfinite(metrics.sortino)


def test_profit_factor_is_zero_without_wins_and_infinite_without_losses():
    curve = [equity_point(0, 100.0, 0, 0.0), equity_point(1, 90.0, 0, -0.1)]
    losing = compute_metrics(
        curve, [trade(-10.0)], timeframe="1d", starting_equity=100.0
    )
    assert losing.profit_factor == 0.0

    winning = compute_metrics(
        curve, [trade(10.0)], timeframe="1d", starting_equity=100.0
    )
    assert winning.profit_factor == math.inf


def test_empty_trades_produce_neutral_statistics():
    curve = [equity_point(0, 100.0, 0, 0.0)]
    metrics = compute_metrics(curve, [], timeframe="1d", starting_equity=100.0)
    assert metrics.trades == 0
    assert metrics.win_rate == 0.0
    assert metrics.expectancy == 0.0
    assert metrics.sharpe == 0.0
    assert metrics.sortino == 0.0


def test_calibration_curve_bins_probabilities_and_scores_brier():
    report = calibration_curve([0.1, 0.9, 0.8], [0.0, 1.0, 1.0], bins=5)
    assert report.samples == 3
    assert report.brier_score == pytest.approx(0.02)

    first = report.bins[0]
    assert first.count == 1
    assert first.predicted_mean == pytest.approx(0.1)
    assert first.observed_rate == pytest.approx(0.0)

    top = report.bins[-1]
    assert top.count == 2
    assert top.predicted_mean == pytest.approx(0.85)
    assert top.observed_rate == pytest.approx(1.0)


def test_calibration_with_no_samples_is_empty():
    report = calibration_curve([], [])
    assert report.samples == 0
    assert report.brier_score is None
    assert report.bins == ()


def test_calibration_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calibration_curve([0.5], [])
