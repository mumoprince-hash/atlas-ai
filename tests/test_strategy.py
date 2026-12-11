from datetime import UTC, datetime, timedelta

import pytest

from atlas.models import Candle
from atlas.strategy import ema, ema_crossover_signal


def test_ema_returns_same_length():
    assert len(ema([1, 2, 3, 4], 2)) == 4


def test_ema_rejects_bad_period():
    with pytest.raises(ValueError):
        ema([1, 2], 0)


def test_signal_waits_for_enough_data():
    now = datetime.now(UTC)
    candles = [
        Candle("X", "1h", now + timedelta(hours=i), p, p + 1, p - 1, p, 10)
        for i, p in enumerate([1, 2, 3, 4])
    ]
    assert ema_crossover_signal(candles, 2, 5) is None
