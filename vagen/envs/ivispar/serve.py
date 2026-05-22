"""
iVISPAR environment server.

Usage:
    python -m vagen.envs.ivispar.serve \
        --port 8004 \
        --webgl_dir /path/to/iVISPAR/iVISPAR \
        --config_dir /path/to/iVISPAR/Data/Configs/ICML
"""

from __future__ import annotations

import asyncio
import logging
import os

import fire
import uvicorn

from vagen.envs_remote.service import GymService
from .handler import IvisparHandler

LOGGER = logging.getLogger(__name__)


def main(
    port: int = 8004,
    host: str = "0.0.0.0",
    webgl_dir: str = "",
    config_dir: str = "",
    http_port: int = 8080,
    ws_port: int = 1984,
    chrome_path: str = "google-chrome",
    max_sessions: int = 128,
    max_inflight: int = 64,
    thread_pool_size: int = 64,
    session_timeout: float = 3600.0,
):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Auto-detect iVISPAR WebGL dir
    if not webgl_dir:
        candidates = [
            os.environ.get("IVISPAR_DIR", ""),
            os.path.expanduser("~/workspace/Yaning/iVISPAR/iVISPAR"),
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "iVISPAR", "iVISPAR"),
        ]
        for c in candidates:
            if c and os.path.isdir(c) and os.path.exists(os.path.join(c, "index.html")):
                webgl_dir = os.path.abspath(c)
                break
        if not webgl_dir:
            raise FileNotFoundError(
                "Cannot find iVISPAR WebGL directory. "
                "Set --webgl_dir or IVISPAR_DIR env var."
            )

    LOGGER.info(
        f"iVISPAR Server | webgl_dir={webgl_dir} | "
        f"http_port={http_port} ws_port={ws_port} | "
        f"max_sessions={max_sessions}"
    )

    handler = IvisparHandler(
        session_timeout=session_timeout,
        max_sessions=max_sessions,
        webgl_dir=webgl_dir,
        http_port=http_port,
        ws_port=ws_port,
        chrome_path=chrome_path,
        config_dir=config_dir,
    )

    service = GymService(
        handler=handler,
        max_inflight=max_inflight,
    )
    # Startup (Chrome-pool warmup) and shutdown (kill the pool) are driven by
    # the service's lifespan via handler.astart() / handler.aclose(). The old
    # @app.on_event hooks were silently ignored — FastAPI disables on_event
    # once an explicit `lifespan` is set, which is why the pool never warmed.
    app = service.build()

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    fire.Fire(main)
