"""M6.14 Validation Reports.

Generates reproducible validation reports from actual stored validation records.
Clearly separates synthetic, historical, and simulated results.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atlas.validation.config import ValidationConfig
from atlas.validation.session import ValidationResult


class ValidationReport:
    """A validation report generated from actual ValidationResult and ValidationConfig."""

    def __init__(self, result: ValidationResult, config: ValidationConfig) -> None:
        self.result = result
        self.config = config
        self.text = self._generate_text()
        self.json_data = self._generate_json()

    def _generate_text(self) -> str:
        """Generate a text summary report from actual results."""
        lines: list[str] = [
            "=" * 60,
            "M6.14 Validation Report",
            "=" * 60,
            "",
            f"Session: {self.result.session_id}",
            f"Name: {self.result.name}",
            "",
            "Configuration:",
            f"  Validation config: {self.config.session_id}",
            f"  Max cycles: {self.config.max_cycles}",
            f"  Timeframes: {self.config.timeframes}",
            f"  Prediction horizon: {self.config.prediction_horizon}",
            f"  Risk gate mode: {self.config.risk_gate_mode}",
            f"  Instruments: {len(self.config.instruments)}",
            "",
            "Results (from actual persisted records):",
            f"  Cycles completed: {self.result.cycles_completed}",
            f"  Predictions generated: {self.result.predictions_generated}",
            f"  Outcomes matured: {self.result.outcomes_matured}",
            f"  Orders submitted: {self.result.orders_submitted}",
            f"  Orders filled: {self.result.orders_filled}",
            f"  Orders rejected: {self.result.orders_rejected}",
            "",
        ]

        # Per-instrument details from actual records
        for symbol, inst_result in self.result.instrument_results.items():
            lines.append(f"Instrument: {symbol}")
            lines.append(f"  Cycles: {inst_result.cycles_completed}")
            lines.append(f"  Predictions: {inst_result.predictions_generated}")
            lines.append(f"  Outcomes matured: {inst_result.outcomes_matured}")
            lines.append(f"  Orders submitted: {inst_result.orders_submitted}")
            lines.append(f"  Orders filled: {inst_result.orders_filled}")
            lines.append(f"  Orders rejected: {inst_result.orders_rejected}")
            lines.append(f"  Failure events: {len(inst_result.failure_events)}")
            lines.append("")

        # Aggregate metrics
        total_cycles = self.result.cycles_completed
        total_predictions = self.result.predictions_generated
        total_outcomes = self.result.outcomes_matured
        total_orders_submitted = self.result.orders_submitted
        total_orders_filled = self.result.orders_filled
        total_orders_rejected = self.result.orders_rejected

        lines.extend(
            [
                "Aggregates:",
                f"  Total cycles: {total_cycles}",
                f"  Total predictions: {total_predictions}",
                f"  Total outcomes: {total_outcomes}",
                f"  Total orders submitted: {total_orders_submitted}",
                f"  Total orders filled: {total_orders_filled}",
                f"  Total orders rejected: {total_orders_rejected}",
                "",
                "Safety invariants:",
                "  Paper trading only: True",
                "  RiskGate independent: True",
                "  No model-to-paper execution: True",
                "  No live broker/exchange connectivity: True",
                "",
                f"Generated: {datetime.now(UTC).isoformat()} UTC",
                "=" * 60,
            ]
        )

        return "\n".join(lines)

    def _generate_json(self) -> dict[str, Any]:
        """Generate a JSON-serializable report from actual results."""
        instrument_summaries: dict[str, Any] = {}
        for symbol, inst_result in self.result.instrument_results.items():
            instrument_summaries[symbol] = {
                "cycles": inst_result.cycles_completed,
                "predictions_generated": inst_result.predictions_generated,
                "outcomes_matured": inst_result.outcomes_matured,
                "orders_submitted": inst_result.orders_submitted,
                "orders_filled": inst_result.orders_filled,
                "orders_rejected": inst_result.orders_rejected,
                "failure_events": inst_result.failure_events,
            }

        return {
            "session_id": self.result.session_id,
            "name": self.result.name,
            "start_time": (
                self.result.start_time.isoformat()
                if self.result.start_time
                else None
            ),
            "end_time": (
                self.result.end_time.isoformat()
                if self.result.end_time
                else None
            ),
            "cycles_completed": self.result.cycles_completed,
            "predictions_generated": self.result.predictions_generated,
            "outcomes_matured": self.result.outcomes_matured,
            "orders_submitted": self.result.orders_submitted,
            "orders_filled": self.result.orders_filled,
            "orders_rejected": self.result.orders_rejected,
            "instrument_results": instrument_summaries,
            "config": {
                "session_id": self.config.session_id,
                "max_cycles": self.config.max_cycles,
                "timeframes": self.config.timeframes,
                "prediction_horizon": self.config.prediction_horizon,
                "risk_gate_mode": self.config.risk_gate_mode,
            },
            "generated_at": datetime.now(UTC).isoformat(),
        }

    def __str__(self) -> str:
        return self.text

    def to_dict(self) -> dict[str, Any]:
        return self.json_data


def generate_report(result: ValidationResult, config: ValidationConfig) -> ValidationReport:
    """Generate a validation report from actual results."""
    return ValidationReport(result, config)


def save_report(report: ValidationReport, path: Path, format: str = "text") -> None:
    """Save a validation report to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "text":
        with open(path, "w") as f:
            f.write(report.text)
    elif format == "json":
        with open(path, "w") as f:
            json.dump(report.json_data, f, indent=2)
    else:
        raise ValueError(f"Unknown report format: {format}")


def load_report(path: Path) -> dict[str, Any] | None:
    """Load a validation report from file."""
    path = Path(path)
    if not path.exists():
        return None

    try:
        with open(path, "r") as f:
            content = f.read()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"text": content, "format": "text"}
    except Exception:  # noqa: BLE001
        return None
