"""Test repair history integrity - FAILED with 0 gaps preserves zero."""
from atlas.market_data.repair_history import (
    RepairRecord, RepairHistoryStore, make_repair_record
)
from atlas.market_data.quality.repair_engine import RepairRequest, RepairResult, RepairReport
from datetime import datetime, timezone

print('Test 1: FAILED record with 0 remaining gaps preserves zero')

request = RepairRequest(
    instrument_id='BTC/USD',
    timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc),
)

report = RepairReport(
    repair_id='test-001',
    instrument_id='BTC/USD',
    timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc),
    provider='coinbase',
    start_timestamp=datetime(2024,1,1,9,0,tzinfo=timezone.utc),
    completion_timestamp=datetime(2024,1,1,16,0,tzinfo=timezone.utc),
    missing_before=0,
    retrieved=0,
    validated=0,
    persisted=0,
    rejected=0,
    remaining_gaps=0,
    status='FAILED',
    failure_details='Provider unavailable',
)

result = RepairResult(
    request=request,
    missing_before=0,
    retrieved=0,
    validated=0,
    persisted=0,
    rejected=0,
    remaining_gaps=0,
    status='FAILED',
    repair_report=report,
    failure_details='Provider unavailable',
)

record = make_repair_record(result)
assert record.remaining_gaps == 0, f'FAILED with 0 gaps should preserve 0, got {record.remaining_gaps}'
assert record.status == 'FAILED', f'Status should be FAILED, got {record.status}'
print('  PASS: FAILED with 0 gaps preserves zero')

print('Test 2: COMPLETED record with 1 remaining gap preserves one')

report2 = RepairReport(
    repair_id='test-002',
    instrument_id='BTC/USD',
    timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc),
    provider='coinbase',
    start_timestamp=datetime(2024,1,1,9,0,tzinfo=timezone.utc),
    completion_timestamp=datetime(2024,1,1,16,0,tzinfo=timezone.utc),
    missing_before=2,
    retrieved=1,
    validated=1,
    persisted=1,
    rejected=0,
    remaining_gaps=1,
    status='COMPLETED',
    failure_details=None,
)

result2 = RepairResult(
    request=request,
    missing_before=2,
    retrieved=1,
    validated=1,
    persisted=1,
    rejected=0,
    remaining_gaps=1,
    status='COMPLETED',
    repair_report=report2,
    failure_details=None,
)

record2 = make_repair_record(result2)
assert record2.remaining_gaps == 1, f'COMPLETED with 1 gap should preserve 1, got {record2.remaining_gaps}'
assert record2.status == 'COMPLETED', f'Status should be COMPLETED, got {record2.status}'
print('  PASS: COMPLETED with 1 gap preserves one')

print('Test 3: Integrity verification')

store = RepairHistoryStore()
store.add_record(record)
store.add_record(record2)
integrity = store.verify_integrity()
assert integrity == True, f'Integrity should pass, got {integrity}'
print('  PASS: Integrity verification passes')

print('Test 4: FAILED with actual gaps preserves the count')

report3 = RepairReport(
    repair_id='test-003',
    instrument_id='BTC/USD',
    timeframe='1h',
    requested_start=datetime(2024,1,1,10,0,tzinfo=timezone.utc),
    requested_end=datetime(2024,1,1,15,0,tzinfo=timezone.utc),
    provider='coinbase',
    start_timestamp=datetime(2024,1,1,9,0,tzinfo=timezone.utc),
    completion_timestamp=datetime(2024,1,1,16,0,tzinfo=timezone.utc),
    missing_before=3,
    retrieved=1,
    validated=1,
    persisted=1,
    rejected=0,
    remaining_gaps=2,
    status='FAILED',
    failure_details='Provider timeout',
)

result3 = RepairResult(
    request=request,
    missing_before=3,
    retrieved=1,
    validated=1,
    persisted=1,
    rejected=0,
    remaining_gaps=2,
    status='FAILED',
    repair_report=report3,
    failure_details='Provider timeout',
)

record3 = make_repair_record(result3)
assert record3.remaining_gaps == 2, f'FAILED with 2 gaps should preserve 2, got {record3.remaining_gaps}'
assert record3.status == 'FAILED', f'Status should be FAILED, got {record3.status}'
print('  PASS: FAILED with 2 gaps preserves the count')

print('Test 5: Integrity with FAILED and gaps')

store2 = RepairHistoryStore()
store2.add_record(record3)
integrity2 = store2.verify_integrity()
assert integrity2 == True, f'Integrity should pass with FAILED+gaps, got {integrity2}'
print('  PASS: Integrity verification passes with FAILED+gaps')

print()
print('All repair history integrity tests passed!')
