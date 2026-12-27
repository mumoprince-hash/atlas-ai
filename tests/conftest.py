"""Pytest isolation fixtures.

Every test run must stay hermetic: it must never write into the developer's
real ``data/`` directory (especially ``data/paper/paper.db``). Historical
behavior was for tests that import ``atlas.application.api`` (which builds the
singleton ``AppState`` at import time) to create accounts in the live paper
database, inflating real equity.

We redirect ``ATLAS_DATA_DIR`` to a per-run temporary directory *before* any
atlas module is imported, so the singleton ``AppState`` is constructed against
throwaway SQLite files. Tests that already inject their own ``tmp_path``
stores are unaffected.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# A single temp data root for the whole pytest session. Setting this at
# import time (module scope) guarantees it is in place before any test module
# triggers ``import atlas.application.api``.
_TMP_DATA = Path(tempfile.mkdtemp(prefix="atlas-pytest-data-"))
os.environ["ATLAS_DATA_DIR"] = str(_TMP_DATA)

# Autopilot must never start itself during tests.
os.environ.setdefault("ATLAS_AUTOPILOT_ENABLED", "0")


@pytest.fixture(scope="session")
def atlas_data_dir() -> Path:
    """The isolated data directory used for this test session."""
    return _TMP_DATA
