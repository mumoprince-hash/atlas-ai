"""Runtime configuration, loaded from ``.env`` plus the process environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def read_dotenv(path: str | Path) -> dict[str, str]:
    """Parse a minimal ``KEY=VALUE`` .env file without third-party packages."""
    location = Path(path)
    values: dict[str, str] = {}
    if not location.exists():
        return values
    for raw_line in location.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    mode: str = "paper"
    starting_equity: float = 100.0
    data_dir: Path = Path("data")
    live_data: bool = False
    http_timeout: float = 20.0
    http_retries: int = 2
    log_level: str = "INFO"
    supabase_url: str = ""
    supabase_anon_key: str = ""

    @classmethod
    def load(
        cls,
        *,
        dotenv_path: str | Path = ".env",
        environ: dict[str, str] | None = None,
    ) -> Settings:
        merged = read_dotenv(dotenv_path)
        merged.update(environ if environ is not None else os.environ)
        return cls(
            mode=merged.get("ATLAS_MODE", "paper"),
            starting_equity=float(merged.get("ATLAS_STARTING_EQUITY", "100")),
            data_dir=Path(merged.get("ATLAS_DATA_DIR", "data")),
            live_data=_as_bool(merged.get("ATLAS_LIVE_DATA"), False),
            http_timeout=float(merged.get("ATLAS_HTTP_TIMEOUT", "20")),
            http_retries=int(merged.get("ATLAS_HTTP_RETRIES", "2")),
            log_level=merged.get("ATLAS_LOG_LEVEL", "INFO"),
            supabase_url=merged.get("SUPABASE_URL", ""),
            supabase_anon_key=merged.get("SUPABASE_ANON_KEY", ""),
        )
