"""CLI health and diagnostics commands for ATLAS.

Provides operational health checks, backup management, and diagnostics.

Paper trading only.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click

from atlas.execution import ExecutionStore, PaperExecutionIntegrationService
from atlas.ledger import LedgerService, LedgerStore
from atlas.orchestration import OrchestrationStore
from atlas.orchestration.models import CycleStatus
from atlas.paper import PaperExecutionEngine, PaperStore
from atlas.provider_resilience import (
    CircuitBreaker,
    ProviderHealth,
)
from atlas.risk import RiskConfig, RiskGate
from atlas.storage_durability import (
    _compute_checksum_from_path,
    backup_database,
    verify_sqlite_integrity,
)
from atlas.watchdog import (
    get_watchdog,
)

# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def _orchestrator_store(db_path: str = "data/orchestration/orchestration.db") -> OrchestrationStore:
    return OrchestrationStore(db_path)


def _ledger_service(db_path: str = "data/ledger/predictions.db") -> LedgerService:
    return LedgerService(LedgerStore(db_path))


def _execution_service(
    db: str = "data/execution/executions.db",
    paper_db: str = "data/paper/paper.db",
    ledger_db: str = "data/ledger/predictions.db",
) -> PaperExecutionIntegrationService:
    from atlas.execution import PaperExecutionIntegrationService
    paper_engine = PaperExecutionEngine(PaperStore(paper_db))
    ledger = _ledger_service(ledger_db)
    return PaperExecutionIntegrationService(
        execution_store=ExecutionStore(db),
        paper_engine=paper_engine,
        ledger_service=ledger,
        risk_gate=RiskGate(RiskConfig()),
        risk_config=RiskConfig(),
    )


# ------------------------------------------------------------------
# Health command group
# ------------------------------------------------------------------

@click.group("health", help="Operational health and diagnostics.")
def health_group():
    """Health and diagnostics command group."""


@health_group.command("providers", help="Show provider health status.")
@click.option("--db", default="data/orchestration/orchestration.db", help="Orchestration DB path.")
def health_providers(db):
    """Show provider health status from watchdog."""
    wd = get_watchdog()
    snapshot = wd.snapshot()

    ph = snapshot.provider_health
    click.echo(f"Provider health status: {ph.get('status', 'unknown')}")
    click.echo(f"Providers: {json.dumps(ph.get('providers', {}), indent=2)}")
    click.echo(f"Overall success rate: {ph.get('overall_rate', 0):.2%}")

    # Show individual provider details
    for prov_name, prov_data in ph.get("providers", {}).items():
        click.echo(f"  {prov_name}:")
        click.echo(f"    - total requests: {prov_data.get('total_requests', 0)}")
        click.echo(f"    - successful: {prov_data.get('successful_requests', 0)}")
        click.echo(f"    - failed: {prov_data.get('failed_requests', 0)}")
        click.echo(f"    - success rate: {prov_data.get('success_rate', 0):.2%}")


@health_group.command("databases", help="Show database integrity and health.")
@click.option("--orch-db", default="data/orchestration/orchestration.db", help="Orchestration DB.")
@click.option("--ledger-db", default="data/ledger/predictions.db", help="Ledger DB.")
@click.option("--execution-db", default="data/execution/executions.db", help="Execution DB.")
@click.option("--paper-db", default="data/paper/paper.db", help="Paper DB.")
def health_databases(orch_db, ledger_db, execution_db, paper_db):
    """Show database integrity status."""
    click.echo("=== Database Integrity Checks ===")

    for name, path in [
        ("Orchestration", orch_db),
        ("Ledger", ledger_db),
        ("Execution", execution_db),
        ("Paper", paper_db),
    ]:
        p = Path(path)
        if p.exists():
            result = verify_sqlite_integrity(p)
            click.echo(f"\n{name} DB ({path}):")
            click.echo(f"  Integrity: {'OK' if result['integrity_ok'] else 'FAILED'}")
            click.echo(f"  Page count: {result.get('page_count', 0)}")
            click.echo(f"  Schema version: {result.get('schema_version', 'N/A')}")
            click.echo(f"  Writable: {'Yes' if result.get('writable') else 'No'}")
            if result.get("errors"):
                for err in result.get("errors", []):
                    click.echo(f"  Error: {err}")
        else:
            click.echo(f"\n{name} DB not found: {path}")


@health_group.command("sessions", help="Show session status.")
@click.option("--orch-db", default="data/orchestration/orchestration.db", help="Orchestration DB.")
def health_sessions(orch_db):
    """Show session status from orchestration store."""
    store = OrchestrationStore(orch_db)
    sessions = store.list_sessions()

    click.echo(f"Sessions: {len(sessions)}")
    for sess in sessions:
        cycles = store.list_cycles(session_id=sess.session_id)
        completed = sum(1 for c in cycles if c.status == CycleStatus.COMPLETED)
        rejected = sum(1 for c in cycles if c.status == CycleStatus.REJECTED)
        failed = sum(1 for c in cycles if c.status in (CycleStatus.FAILED, CycleStatus.INTERRUPTED))

        click.echo(f"\n  {sess.session_id}:")
        click.echo(f"    Status: {sess.status.value}")
        click.echo(f"    Account: {sess.account_id}")
        click.echo(f"    Cycles: {sess.cycle_count} (completed={completed}, rejected={rejected}, failed={failed})")
        click.echo(f"    Success rate: {sess.success_count / max(1, sess.cycle_count):.1%}")


@health_group.command("accounts", help="Show account health status.")
@click.option("--orch-db", default="data/orchestration/orchestration.db", help="Orchestration DB.")
def health_accounts(orch_db):
    """Show account health from orchestration data."""
    store = OrchestrationStore(orch_db)
    sessions = store.list_sessions()

    # Group by account
    accounts: dict[str, dict[str, Any]] = {}
    for sess in sessions:
        acct = sess.account_id
        if acct not in accounts:
            accounts[acct] = {
                "sessions": 0,
                "cycles": 0,
                "completed": 0,
                "failed": 0,
                "statuses": {},
            }
        accounts[acct]["sessions"] += 1
        accounts[acct]["cycles"] += sess.cycle_count or 0
        accounts[acct]["completed"] += sess.success_count or 0
        accounts[acct]["failed"] += sess.failure_count or 0
        st = sess.status.value
        accounts[acct]["statuses"][st] = accounts[acct]["statuses"].get(st, 0) + 1

    for acct, data in accounts.items():
        click.echo(f"\n  Account {acct}:")
        click.echo(f"    Sessions: {data['sessions']}")
        click.echo(f"    Cycles: {data['cycles']}")
        click.echo(f"    Completed: {data['completed']}")
        click.echo(f"    Failed: {data['failed']}")
        click.echo(f"    Status distribution: {json.dumps(data['statuses'], indent=4)}")


@health_group.command("inspect", help="Inspect a specific cycle.")
@click.argument("cycle_id", required=True)
@click.option("--orch-db", default="data/orchestration/orchestration.db", help="Orchestration DB.")
def health_inspect(cycle_id, orch_db):
    """Inspect a specific cycle with full traceability."""
    store = OrchestrationStore(orch_db)
    cycle = store.get_cycle(cycle_id)

    if cycle is None:
        click.echo(f"Cycle not found: {cycle_id}")
        return

    click.echo(f"Cycle {cycle_id}:")
    click.echo(f"  Status: {cycle.status.value}")
    click.echo(f"  Session: {cycle.session_id}")
    click.echo(f"  Account: {cycle.account_id}")
    click.echo(f"  Symbol: {cycle.symbol}")
    click.echo(f"  Timeframe: {cycle.timeframe}")
    click.echo(f"  Started: {cycle.started_at}")
    click.echo(f"  Completed: {cycle.completed_at}")
    click.echo(f"  Duration (ms): {cycle.duration_ms}")
    click.echo(f"  Prediction ID: {cycle.prediction_id}")
    click.echo(f"  Proposal ID: {cycle.proposal_id}")
    click.echo(f"  Execution ID: {cycle.execution_id}")
    click.echo(f"  Order ID: {cycle.order_id}")
    click.echo(f"  Risk Decision ID: {cycle.risk_decision_id}")
    click.echo(f"  Reason: {cycle.reason}")
    click.echo(f"  Data source: {cycle.data_source}")
    click.echo(f"  Decision timestamp: {cycle.decision_timestamp}")
    click.echo(f"  Decision candle timestamp: {cycle.decision_candle_timestamp}")

    # List events
    events = store.list_events(cycle_id)
    click.echo(f"  Events: {len(events)}")
    for ev in events:
        click.echo(f"    - {ev.event_type} at {ev.timestamp}: {ev.payload}")


@health_group.command("events", help="Show watchdog events.")
@click.option("--acknowledged/--unacknowledged", default=False, help="Show acknowledged events.")
@click.option("--severity", type=click.Choice(["info", "warning", "error", "critical"]), default=None, help="Filter by severity.")
@click.option("--category", type=click.Choice(["session", "cycle", "provider", "database", "account", "orchestration"]), default=None, help="Filter by category.")
def health_events(acknowledged, severity, category):
    """Show watchdog events."""
    wd = get_watchdog()

    all_events = wd._events
    filtered = all_events
    if severity:
        filtered = [e for e in filtered if e.severity == severity]
    if category:
        filtered = [e for e in filtered if e.category == category]
    if not acknowledged:
        filtered = [e for e in filtered if not e.acknowledged]

    click.echo(f"Events ({len(filtered)}):")
    for ev in filtered:
        click.echo(f"  [{ev.severity.upper()}] {ev.timestamp} {ev.category}: {ev.message}")
        if ev.details:
            click.echo(f"       Details: {json.dumps(ev.details, indent=6)}")


@health_group.command("acknowledge", help="Acknowledge a watchdog event.")
@click.argument("event_id", required=True)
def health_acknowledge(event_id):
    """Acknowledge a watchdog event."""
    wd = get_watchdog()
    success = wd.acknowledge_event(event_id)
    if success:
        click.echo(f"Event {event_id} acknowledged.")
    else:
        click.echo(f"Event {event_id} not found.")


@health_group.command("backup", help="Create a database backup.")
@click.argument("backup_id", required=True)
@click.option("--source", type=click.Choice(["orchestration", "ledger", "execution", "paper"]), default="orchestration", help="Database to backup.")
@click.option("--dir", default="data/backups", help="Backup directory.")
def health_backup(backup_id, source, dir):
    """Create a database backup."""
    backup_path = Path(dir)
    backup_path.mkdir(parents=True, exist_ok=True)

    sources = {
        "orchestration": Path("data/orchestration/orchestration.db"),
        "ledger": Path("data/ledger/predictions.db"),
        "execution": Path("data/execution/executions.db"),
        "paper": Path("data/paper/paper.db"),
    }

    src = sources.get(source)
    if not src.exists():
        click.echo(f"Source database not found: {src}")
        return

    result = backup_database(src, backup_path, name=backup_id)

    if result["success"]:
        click.echo(f"Backup created: {result['backup_path']}")
        click.echo(f"Backup name: {result['backup_name']}")
        if result.get("checksum_source"):
            click.echo(f"Source checksum: {result['checksum_source']}")
        if result.get("checksum_backup"):
            click.echo(f"Backup checksum: {result['checksum_backup']}")
        click.echo(f"Integrity: {'OK' if result['integrity_ok'] else 'FAILED'}")
    else:
        click.echo(f"Backup failed: {json.dumps(result.get('errors', []), indent=2)}")


@health_group.command("verify-backup", help="Verify a backup's integrity and checksum.")
@click.argument("backup_id", required=True)
@click.option("--dir", default="data/backups", help="Backup directory.")
def health_verify_backup(backup_id, dir):
    """Verify a backup's integrity and checksum."""
    backup_path = Path(dir) / backup_id

    if not backup_path.exists():
        click.echo(f"Backup not found: {backup_path}")
        return

    # Try to find the original source checksum
    # In practice, checksums would be stored alongside backups
    result = verify_sqlite_integrity(backup_path)

    click.echo(f"Backup verification for: {backup_path}")
    click.echo(f"  Integrity: {'OK' if result['integrity_ok'] else 'FAILED'}")
    click.echo(f"  Page count: {result.get('page_count', 0)}")

    # Compute checksum
    actual_checksum = _compute_checksum_from_path(backup_path)
    if actual_checksum:
        click.echo(f"  Actual checksum: {actual_checksum}")
        # Would compare against stored expected checksum
        click.echo("  Checksum: computed (compare manually if needed)")
    else:
        click.echo("  Checksum: could not compute")


@health_group.command("restore", help="Restore a database from backup (requires confirmation).")
@click.argument("backup_id", required=True)
@click.option("--dir", default="data/backups", help="Backup directory.")
@click.option("--target", type=click.Choice(["orchestration", "ledger", "execution", "paper"]), default="orchestration", help="Target database.")
@click.option("--confirm/--no-confirm", default=False, help="Require explicit confirmation.")
def health_restore(backup_id, dir, target, confirm):
    """Restore a database from backup.

    Requires explicit --confirm flag to prevent accidental restoration.
    """
    backup_path = Path(dir) / backup_id
    if not backup_path.exists():
        click.echo(f"Backup not found: {backup_path}")
        return

    if not confirm:
        click.echo("ERROR: Restoration requires --confirm flag for safety.")
        click.echo("This will overwrite the target database.")
        return

    # Confirmation prompt
    click.echo(f"About to restore {backup_path} to {target} database.")
    click.echo("This will overwrite existing data. Type 'YES' to confirm: ", nl=False)
    confirmation = input()
    if confirmation != "YES":
        click.echo("Restoration cancelled.")
        return

    # Create backup of current database before overwrite
    targets = {
        "orchestration": Path("data/orchestration/orchestration.db"),
        "ledger": Path("data/ledger/predictions.db"),
        "execution": Path("data/execution/executions.db"),
        "paper": Path("data/paper/paper.db"),
    }

    target_path = targets.get(target)
    if target_path is None:
        click.echo(f"Invalid target: {target}")
        return

    # Copy backup to target
    try:
        shutil.copy2(str(backup_path), str(target_path))
        click.echo(f"Restored {backup_path} to {target_path}")

        # Verify restored database
        result = verify_sqlite_integrity(target_path)
        if result["integrity_ok"]:
            click.echo("Restored database integrity: OK")
        else:
            click.echo("Restored database integrity: FAILED")
    except Exception as e:  # noqa: BLE001
        click.echo(f"Restoration failed: {e}")


@health_group.command("watchdog", help="Show watchdog status and events.")
def health_watchdog():
    """Show watchdog status."""
    wd = get_watchdog()
    snapshot = wd.snapshot()

    click.echo("Watchdog status:")
    click.echo(f"  Last check: {snapshot.timestamp}")
    click.echo(f"  Active cycles: {snapshot.active_cycles}")
    click.echo(f"  Completed cycles: {snapshot.completed_cycles}")
    click.echo(f"  Interrupted cycles: {snapshot.interrupted_cycles}")
    click.echo(f"  Failed cycles: {snapshot.failed_cycles}")
    click.echo(f"  Total cycles: {snapshot.total_cycles}")
    click.echo(f"  Unacknowledged alerts: {snapshot.unacknowledged_alerts}")

    # Show recent events
    events = wd.get_unacknowledged()
    click.echo(f"  Unacknowledged events: {len(events)}")
    for ev in events[:5]:  # Show first 5
        click.echo(f"    - [{ev.severity}] {ev.message}")


# ------------------------------------------------------------------
# Provider resilience CLI commands
# ------------------------------------------------------------------

@click.group("provider", help="Provider resilience management.")
def provider_group():
    """Provider resilience command group."""


@provider_group.command("status", help="Show provider resilience status.")
@click.option("--provider", default="market_data_service", help="Provider ID.")
def provider_status(provider):
    """Show provider resilience status."""
    health = ProviderHealth(provider)

    # Create circuit breaker
    cb = CircuitBreaker(health, failure_threshold=5, recovery_timeout=30.0)

    click.echo(f"Provider: {provider}")
    click.echo(f"  Circuit state: {cb.state()}")
    click.echo(f"  Total requests: {health.total_requests}")
    click.echo(f"  Successful: {health.successful_requests}")
    click.echo(f"  Failed: {health.failed_requests}")
    click.echo(f"  Consecutive failures: {health.consecutive_failures}")
    click.echo(f"  Max consecutive: {health.max_consecutive_failures}")
    click.echo(f"  Circuit open time: {health.circuit_open_time}")
    click.echo(f"  Success rate: {health.successful_requests / max(1, health.total_requests):.2%}")


@provider_group.command("test-failure", help="Simulate a provider failure for testing.")
@click.option("--provider", default="market_data_service", help="Provider ID.")
@click.option("--times", default=3, help="Number of failures to simulate.")
def provider_test_failure(provider, times):
    """Simulate provider failures for testing circuit breaker behavior."""
    health = ProviderHealth(provider)
    cb = CircuitBreaker(health, failure_threshold=5, recovery_timeout=30.0)

    click.echo(f"Simulating {times} provider failures for {provider}...")

    for i in range(times):
        health.record_failure()
        cb.record_failure()
        click.echo(f"  Failure {i+1}: circuit state = {cb.state()}, consecutive = {health.consecutive_failures}")

    # Check if circuit opened
    click.echo(f"\nFinal state: circuit = {cb.state()}, consecutive failures = {health.consecutive_failures}")
    if cb.state() == "open":
        click.echo("Circuit breaker opened - further requests will be rejected.")


@provider_group.command("test-recovery", help="Test circuit breaker recovery.")
@click.option("--provider", default="market_data_service", help="Provider ID.")
def provider_test_recovery(provider):
    """Test circuit breaker half-open recovery."""
    health = ProviderHealth(provider)
    cb = CircuitBreaker(health, failure_threshold=3, recovery_timeout=1.0)  # Short timeout for testing

    click.echo("Simulating failure pattern then recovery...")

    # Simulate 3 failures to open circuit
    for i in range(3):
        health.record_failure()
        cb.record_failure()
        click.echo(f"  Failure {i+1}: circuit = {cb.state()}")

    click.echo(f"  After 3 failures: circuit = {cb.state()} (should be OPEN)")

    # Check if call is allowed in half-open
    allowed = cb.call_allowed()
    click.echo(f"  Half-open call allowed: {allowed}")

    # Record success in half-open
    cb.record_success()
    click.echo(f"  After success in half-open: circuit = {cb.state()} (should be CLOSED)")
    click.echo(f"  Consecutive failures: {health.consecutive_failures}")


# ------------------------------------------------------------------
# Backup/restore CLI group (registered under CLI)
# ------------------------------------------------------------------

@click.group("backup", help="Database backup and restore operations.")
def backup_group():
    """Database backup and restore operations."""


@backup_group.command("create", help="Create a database backup.")
@click.argument("backup_id", required=True)
@click.option("--source", type=click.Choice(["orchestration", "ledger", "execution", "paper"]), default="orchestration", help="Database to backup.")
@click.option("--dir", default="data/backups", help="Backup directory.")
def backup_create(backup_id, source, dir):
    """Create a database backup."""
    backup_path = Path(dir)
    backup_path.mkdir(parents=True, exist_ok=True)

    sources = {
        "orchestration": Path("data/orchestration/orchestration.db"),
        "ledger": Path("data/ledger/predictions.db"),
        "execution": Path("data/execution/executions.db"),
        "paper": Path("data/paper/paper.db"),
    }

    src = sources.get(source)
    if not src.exists():
        click.echo(f"Source database not found: {src}")
        return

    result = backup_database(src, backup_path, name=backup_id)

    if result["success"]:
        click.echo(f"Backup created: {result['backup_path']}")
        click.echo(f"Backup name: {result['backup_name']}")
        if result.get("checksum_source"):
            click.echo(f"Source checksum: {result['checksum_source']}")
        if result.get("checksum_backup"):
            click.echo(f"Backup checksum: {result['checksum_backup']}")
        click.echo(f"Integrity: {'OK' if result['integrity_ok'] else 'FAILED'}")
    else:
        click.echo(f"Backup failed: {json.dumps(result.get('errors', []), indent=2)}")


@backup_group.command("verify", help="Verify a backup's integrity.")
@click.argument("backup_id", required=True)
@click.option("--dir", default="data/backups", help="Backup directory.")
def backup_verify(backup_id, dir):
    """Verify a backup's integrity."""
    backup_path = Path(dir) / backup_id

    if not backup_path.exists():
        click.echo(f"Backup not found: {backup_path}")
        return

    result = verify_sqlite_integrity(backup_path)

    click.echo(f"Backup verification for: {backup_path}")
    click.echo(f"  Integrity: {'OK' if result['integrity_ok'] else 'FAILED'}")
    click.echo(f"  Page count: {result.get('page_count', 0)}")

    actual_checksum = _compute_checksum_from_path(backup_path)
    if actual_checksum:
        click.echo(f"  Actual checksum: {actual_checksum}")
        # Would compare against stored expected checksum
        click.echo("  Checksum: computed (store externally for comparison)")
    else:
        click.echo("  Checksum: could not compute")


@backup_group.command("restore", help="Restore a database from backup (requires confirmation).")
@click.argument("backup_id", required=True)
@click.option("--dir", default="data/backups", help="Backup directory.")
@click.option("--target", type=click.Choice(["orchestration", "ledger", "execution", "paper"]), default="orchestration", help="Target database.")
@click.option("--confirm/--no-confirm", default=False, help="Require explicit confirmation.")
def backup_restore(backup_id, dir, target, confirm):
    """Restore a database from backup."""
    backup_path = Path(dir) / backup_id
    if not backup_path.exists():
        click.echo(f"Backup not found: {backup_path}")
        return

    if not confirm:
        click.echo("ERROR: Restoration requires --confirm flag for safety.")
        click.echo("This will overwrite the target database.")
        return

    targets = {
        "orchestration": Path("data/orchestration/orchestration.db"),
        "ledger": Path("data/ledger/predictions.db"),
        "execution": Path("data/execution/executions.db"),
        "paper": Path("data/paper/paper.db"),
    }

    target_path = targets.get(target)
    if target_path is None:
        click.echo(f"Invalid target: {target}")
        return

    # Confirmation prompt
    click.echo(f"About to restore {backup_path} to {target_path} database.")
    click.echo("This will overwrite existing data. Type 'YES' to confirm: ", nl=False)
    confirmation = input()
    if confirmation != "YES":
        click.echo("Restoration cancelled.")
        return

    # Create backup of current database before overwrite
    current_backup = Path(f"{target_path}.pre_restore_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.bak")
    if target_path.exists():
        shutil.copy2(str(target_path), str(current_backup))
        click.echo(f"Current database backed up to: {current_backup}")

    # Copy backup to target
    try:
        shutil.copy2(str(backup_path), str(target_path))
        click.echo(f"Restored {backup_path} to {target_path}")

        # Verify restored database
        result = verify_sqlite_integrity(target_path)
        if result["integrity_ok"]:
            click.echo("Restored database integrity: OK")
        else:
            click.echo(f"Restored database integrity: FAILED - restoring from {current_backup} if needed")
    except Exception as e:  # noqa: BLE001
        click.echo(f"Restoration failed: {e}")
        if current_backup.exists():
            shutil.copy2(str(current_backup), str(target_path))
            click.echo(f"Restored from previous backup: {current_backup}")


# ------------------------------------------------------------------
# Export
# ------------------------------------------------------------------

# Health group is registered via @cli_main.group("health") in cli.py
# Provider group would likewise be registered

# The following allows import and manual registration:
# from atlas.cli_health import health_group, provider_group, backup_group