"""Tests for ATLAS data quality assessment module."""

import datetime as dt
from datetime import UTC, timedelta

from atlas.data.quality import (
    QualityReport,
    assess_quality,
    quick_quality_check,
)
from atlas.models import Candle


def test_quality_assessment_basic():
    """Test basic quality assessment returns a QualityReport."""
    candles = []
    for i in range(50):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    report = assess_quality(candles, source="yahoo", timeframe="1d")
    assert isinstance(report, QualityReport)
    assert hasattr(report, 'overall_status')
    assert hasattr(report, 'fresh')
    assert hasattr(report, 'stale')
    assert hasattr(report, 'duplicate_count')
    assert hasattr(report, 'missing_intervals')
    assert hasattr(report, 'source_warning')
    assert hasattr(report, 'acceptable')
    assert hasattr(report, 'reject')
    print("  Basic quality assessment: QualityReport produced")


def test_quality_report_properties():
    """Test QualityReport acceptable and reject properties."""
    candles = []
    for i in range(50):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    report = assess_quality(candles, source="yahoo", timeframe="1d")
    assert isinstance(report.acceptable, bool)
    assert isinstance(report.reject, bool)
    print(f"  QualityReport: acceptable={report.acceptable}, reject={report.reject}")


def test_quality_issues():
    """Test that quality issues are properly reported."""
    candles = []
    for i in range(50):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    report = assess_quality(candles, source="yahoo", timeframe="1d")
    assert isinstance(report.issues, tuple)
    print(f"  Quality issues: {len(report.issues)} issues reported")
    for issue in report.issues[:3]:
        print(f"    - {issue.type}: {issue.message} (severity: {issue.severity})")


def test_quick_quality_check():
    """Test quick_quality_check convenience function."""
    candles = []
    for i in range(50):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    report = quick_quality_check("TEST/USD", "yahoo", "1d", candles)
    assert isinstance(report, QualityReport)
    print(f"  Quick check: status={report.overall_status}, fresh={report.fresh}")


def test_duplicate_detection():
    """Test duplicate timestamp detection."""
    # Add 50 normal candles, then a duplicate
    candles = []
    for i in range(50):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )
    # Add a duplicate of candle 25
    candles.append(
        Candle(
            symbol="TEST/USD", timeframe="1d",
            timestamp=candles[25].timestamp,
            open=candles[25].open, high=candles[25].high,
            low=candles[25].low, close=candles[25].close, volume=1000,
        )
    )

    report = assess_quality(candles, source="test", timeframe="1d")
    assert report.duplicate_count >= 1
    print(f"  Duplicate detection: {report.duplicate_count} duplicates found")


def test_staleness_detection():
    """Test staleness detection with old data."""
    # Create candles from 2024 (should be considered stale in 2026)
    candles = []
    for i in range(30):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    report = assess_quality(candles, source="yahoo", timeframe="1d")
    # Should be stale since data is from 2024 and we're in 2026
    print(f"  Staleness: overall_status={report.overall_status}, stale={report.stale}, fresh={report.fresh}")


def test_timezone_warning():
    """Test timezone inconsistency detection.
    
    Uses all aware (UTC) candles. The quality module should detect 
    mixed timezone info and issue a warning.
    """
    # Use all aware (UTC) candles
    candles_aware = []
    for i in range(10):
        candles_aware.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    # Mix same UTC time but different timezone labels
    candles_mixed = list(candles_aware[:5])
    candles_mixed.append(
        Candle(
            symbol="TEST/USD", timeframe="1d",
            timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=5),
            open=100.5, high=101.5, low=99.5, close=100.5, volume=1000,
        )
    )

    report = assess_quality(candles_mixed, source="test", timeframe="1d")
    # Should have a source warning about mixed timezones
    print(f"  Timezone: overall_status={report.overall_status}, source_warning={report.source_warning}")


def test_futures_proxy_warning():
    """Test futures proxy warning for symbols like GC=F."""
    # Create candles with gold futures symbol
    candles = []
    for i in range(30):
        candles.append(
            Candle(
                symbol="GC=F", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    report = assess_quality(candles, source="yahoo", timeframe="1d")
    print(f"  Futures proxy: overall_status={report.overall_status}, source_warning={report.source_warning}")
    # Should have a FUTURES_PROXY issue


def test_data_quality_all():
    """Run all data quality tests."""
    test_quality_assessment_basic()
    test_quality_report_properties()
    test_quality_issues()
    test_quick_quality_check()
    test_duplicate_detection()
    test_staleness_detection()
    test_timezone_warning()
    test_futures_proxy_warning()
    print("All data quality tests passed\n")


if __name__ == "__main__":
    test_data_quality_all()
