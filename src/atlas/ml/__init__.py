"""Machine learning training infrastructure for ATLAS AI.

Provides the framework for training, evaluating, and managing machine
learning models with strict leakage prevention, chronological splitting,
and full provenance tracking.
"""

from __future__ import annotations

from . import (
    artifacts,
    config,
    interfaces,
    provenance,
    registry,
    splitting,
    walkforward,
)

__all__ = [
    "artifacts",
    "config",
    "interfaces",
    "provenance",
    "registry",
    "splitting",
    "walkforward",
]