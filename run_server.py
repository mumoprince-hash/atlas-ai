"""Local ATLAS API launcher.

Uses WindowsSelectorEventLoopPolicy on Windows to avoid the IOCP proactor
``WinError 64`` accept-loop failure when a browser aborts a WebSocket/HTTP
connection (which otherwise silently kills uvicorn's accept loop).
"""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import uvicorn


def main() -> None:
    uvicorn.run(
        "atlas.application.api:app",
        host=os.environ.get("ATLAS_HOST", "127.0.0.1"),
        port=int(os.environ.get("ATLAS_PORT", "8000")),
        log_level="info",
    )


if __name__ == "__main__":
    main()
