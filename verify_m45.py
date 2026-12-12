"""Verify core M4.5 invariants."""
from atlas.market_data.quality.health_service import MarketDataHealthService, determine_overall_status, HEALTHY
from atlas.market_data.repair_history import RepairRecord, RepairHistoryStore, make_repair_record
from atlas.application.api import app
from atlas.market_data.quality.repair_engine import RepairRequest, RepairResult, RepairReport
from datetime import datetime, timezone

print('Health service imports OK')
print('API imports OK')

# Check endpoints
routes = [r.path for r in app.routes]
for route in ['/data-quality-summary', '/historical-gaps', '/historical-repair', '/repair-history', '/provider-health']:
    found = any(route in r for r in routes)
    print(f'  {route}: {"OK" if found else "MISSING"}')

# Test FAILED with 0 gaps preserves zero
report = RepairReport(
    repair_id='test-001', instrument_id='BTC/USD', timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc),
    provider='coinbase', start_timestamp=datetime(2024,1,1,9,0,tzinfo=timezone.utc),
    completion_timestamp=datetime(2024,1,1,16,0,tzinfo=timezone.utc),
    missing_before=0, retrieved=0, validated=0, persisted=0, rejected=0,
    remaining_gaps=0, status='FAILED', failure_details='Provider unavailable',
)
result = RepairResult(
    request=RepairRequest(instrument_id='BTC/USD', timeframe='1h',
        requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
        requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc)),
    missing_before=0, retrieved=0, validated=0, persisted=0, rejected=0,
    remaining_gaps=0, status='FAILED',
    repair_report=report, failure_details='Provider unavailable',
)
record = make_repair_record(result)
print(f'FAILED remaining_gaps={record.remaining_gaps}, status={record.status}')
assert record.remaining_gaps == 0, 'FAILED with 0 gaps should preserve 0'
assert record.status == 'FAILED'

# Test integrity
store = RepairHistoryStore()
store.add_record(record)
report2 = RepairReport(
    repair_id='test-002', instrument_id='BTC/USD', timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc),
    provider='coinbase', start_timestamp=datetime(2024,1,1,9,0,tzinfo=timezone.utc),
    completion_timestamp=datetime(2024,1,1,16,0,tzinfo=timezone.utc),
    missing_before=2, retrieved=1, validated=1, persisted=1, rejected=0,
    remaining_gaps=1, status='COMPLETED', failure_details=None,
)
result2 = RepairResult(request=RepairRequest(instrument_id='BTC/USD', timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc)),
    missing_before=2, retrieved=1, validated=1, persisted=1, rejected=0,
    remaining_gaps=1, status='COMPLETED',
    repair_report=report2, failure_details=None)
record2 = make_repair_record(result2)
store.add_record(record2)
print(f'Integrity: {store.verify_integrity()}')
assert store.verify_integrity() == True

print('CORE M4.5 INVARIANTS VERIFIED')
