"""
Handler for iVISPAR environment.

Manages a pool of Chrome + Unity WebGL instances. Each session gets its own
Chrome process with a dedicated WebSocket connection to Unity.
"""

from __future__ import annotations

import asyncio
import base64
import http.server
import json
import logging
import os
import signal
import subprocess
import threading
import uuid
from typing import Any, Dict, List, Optional

import websockets

from vagen.envs_remote.handler import BaseGymHandler
from .ivispar_env import IvisparEnv

LOGGER = logging.getLogger(__name__)

IVISPAR_DIR = os.environ.get(
    "IVISPAR_DIR",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "iVISPAR", "iVISPAR"),
)


class _GzipHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler for Unity WebGL assets with gzip support."""

    def __init__(self, *a, webgl_dir: str = "", **kw):
        self._webgl_dir = webgl_dir
        super().__init__(*a, directory=webgl_dir, **kw)

    def end_headers(self):
        p = self.translate_path(self.path)
        if p.endswith(".gz"):
            self.send_header("Content-Encoding", "gzip")
            if ".js.gz" in p:
                self.send_header("Content-Type", "application/javascript")
            elif ".wasm.gz" in p:
                self.send_header("Content-Type", "application/wasm")
            elif ".data.gz" in p:
                self.send_header("Content-Type", "application/octet-stream")
        super().end_headers()

    def log_message(self, *a):
        pass  # suppress HTTP access logs


class IvisparHandler(BaseGymHandler):
    """
    Handler that manages Chrome + Unity WebGL instances.

    Architecture:
    - One shared HTTP server serves WebGL assets
    - One shared WebSocket relay routes messages
    - Each session gets its own Chrome process + WS connection pair
    """

    def __init__(
        self,
        session_timeout: float = 3600.0,
        max_sessions: int = 0,
        webgl_dir: str = "",
        http_port: int = 8080,
        ws_port: int = 1984,
        chrome_path: str = "google-chrome",
        config_dir: str = "",
    ):
        super().__init__(session_timeout=session_timeout, max_sessions=max_sessions)
        self._webgl_dir = webgl_dir or IVISPAR_DIR
        self._http_port = http_port
        self._ws_port = ws_port
        self._chrome_path = chrome_path
        self._config_dir = config_dir

        # Shared infra
        self._ws_clients: Dict[str, websockets.WebSocketServerProtocol] = {}
        self._ws_server = None
        self._http_server = None
        self._infra_started = False
        self._infra_lock = asyncio.Lock()
        self._create_lock = asyncio.Lock()

        # Track WS client roles to avoid agent-agent pairing
        self._agent_ids: set = set()

        # Per-session: session_id -> {chrome_proc, agent_ws, unity_id, agent_id}
        self._session_state: Dict[str, Dict] = {}

        # Config pool
        self._config_pool: List[Dict] = []
        if config_dir:
            self._load_configs(config_dir)

    def _load_configs(self, config_dir: str):
        """Load pre-generated puzzle configs from JSON files."""
        import glob
        for f in sorted(glob.glob(os.path.join(config_dir, "*.json"))):
            try:
                with open(f) as fp:
                    self._config_pool.append(json.load(fp))
            except Exception as e:
                LOGGER.warning(f"Failed to load config {f}: {e}")
        LOGGER.info(f"Loaded {len(self._config_pool)} puzzle configs from {config_dir}")

    # ── Shared infrastructure ────────────────────────────────────────

    async def _ensure_infra(self):
        """Start HTTP + WS servers if not already running."""
        async with self._infra_lock:
            if self._infra_started:
                return
            await self._start_infra()

    async def _start_infra(self):
        # Reap any Chrome processes left behind by a prior crashed run pointing
        # at our HTTP port. Without this, leaks accumulate across server restarts.
        self._reap_stale_chromes()

        # HTTP server for WebGL assets
        handler_cls = type(
            "_Handler",
            (_GzipHandler,),
            {"__init__": lambda self, *a, **kw: _GzipHandler.__init__(
                self, *a, webgl_dir=self._webgl_dir_ref, **kw
            )},
        )
        handler_cls._webgl_dir_ref = self._webgl_dir
        # Simpler approach: use partial
        webgl_dir = self._webgl_dir

        class Handler(_GzipHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, webgl_dir=webgl_dir, **kw)

        self._http_server = http.server.HTTPServer(("", self._http_port), Handler)
        http_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        http_thread.start()
        LOGGER.info(f"HTTP server on :{self._http_port} (WebGL dir: {self._webgl_dir})")

        # WebSocket relay
        self._ws_server = await websockets.serve(
            self._ws_handle_client, "localhost", self._ws_port,
            max_size=10_000_000, ping_interval=10, ping_timeout=360,
        )
        LOGGER.info(f"WebSocket relay on :{self._ws_port}")

        self._infra_started = True

    def _reap_stale_chromes(self) -> None:
        """Kill any leftover Chrome process trees still pointing at our HTTP port.

        Chrome subprocesses (renderer/GPU/zygote/utility) do not carry the URL
        in their argv — only the parent Chrome does. Each parent was launched
        with `preexec_fn=os.setsid`, so it heads its own process group along
        with all of its children. We `pgrep` for the parents and then
        `os.killpg` the whole group to take the entire tree down at once.
        """
        try:
            out = subprocess.check_output(
                ["pgrep", "-f", f"chrome.*localhost:{self._http_port}"],
                text=True,
            )
        except subprocess.CalledProcessError:
            return  # No matches
        except FileNotFoundError:
            LOGGER.warning("pgrep not available; skipping stale-Chrome reap")
            return

        parent_pids = [int(line) for line in out.splitlines() if line.strip().isdigit()]
        if not parent_pids:
            return
        LOGGER.warning(
            f"Reaping {len(parent_pids)} stale Chrome process trees from prior run: {parent_pids}"
        )
        for pid in parent_pids:
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                continue
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    async def shutdown(self) -> None:
        """Kill all tracked Chrome process groups; called from FastAPI shutdown event."""
        sessions = list(self._session_state.values())
        if sessions:
            LOGGER.info(f"Shutdown: tearing down {len(sessions)} active Chrome sessions")
        for state in sessions:
            try:
                await asyncio.to_thread(self._kill_chrome_tree, state["chrome_proc"])
            except Exception as e:
                LOGGER.warning(f"Error killing Chrome during shutdown: {e}")
        self._session_state.clear()
        self._agent_ids.clear()

    async def _ws_handle_client(self, websocket, path=None):
        """WebSocket relay: route messages between clients."""
        client_id = str(uuid.uuid4())
        self._ws_clients[client_id] = websocket
        LOGGER.debug(f"WS client connected: {client_id[:8]}...")

        handshake = {
            "command": "Handshake",
            "from": "0000-0000-0000-0000",
            "to": client_id,
            "messages": ["iVISPAR VAGEN server"],
            "payload": base64.b64encode(b"").decode(),
        }
        await websocket.send(json.dumps(handshake))

        try:
            async for message in websocket:
                data = json.loads(message)
                to_id = data.get("to")
                if to_id in self._ws_clients:
                    await self._ws_clients[to_id].send(json.dumps(data))
                else:
                    err = {
                        "command": "Error",
                        "from": "0000-0000-0000-0000",
                        "to": data.get("from"),
                        "messages": [f"Target {to_id} not connected"],
                        "payload": "",
                    }
                    await websocket.send(json.dumps(err))
        except websockets.ConnectionClosed:
            pass
        finally:
            self._ws_clients.pop(client_id, None)
            LOGGER.debug(f"WS client disconnected: {client_id[:8]}...")

    # ── Chrome management ────────────────────────────────────────────

    def _launch_chrome(self) -> subprocess.Popen:
        """Launch a headless-ish Chrome pointing at the WebGL app.

        Each Chrome is started in its own session/process group via `os.setsid`
        so we can later kill the whole tree (renderers, GPU process, zygotes,
        etc.) with a single `os.killpg`. Without this, child Chrome processes
        survive when the iVISPAR server dies abnormally.
        """
        cmd = [
            self._chrome_path,
            "--no-sandbox",
            "--enable-gpu",
            "--use-gl=angle",
            "--use-angle=gl",
            "--window-size=1200,900",
            "--disable-extensions",
            "--disable-popup-blocking",
            f"http://localhost:{self._http_port}/index.html",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid,
        )
        LOGGER.info(f"Chrome launched (PID {proc.pid}, pgid {proc.pid})")
        return proc

    @staticmethod
    def _kill_chrome_tree(proc: subprocess.Popen, *, timeout: float = 5.0) -> None:
        """SIGTERM the Chrome process group, fall back to SIGKILL after timeout."""
        if proc.poll() is not None:
            return  # Already exited
        pid = proc.pid
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            LOGGER.warning(f"Chrome PID {pid} did not exit on SIGTERM; sending SIGKILL")
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            LOGGER.error(f"Chrome PID {pid} survived SIGKILL — leaking")

    async def _connect_agent_ws(self) -> tuple:
        """Connect a new agent WebSocket and wait for Unity to appear."""
        uri = f"ws://localhost:{self._ws_port}"
        ws = await websockets.connect(uri, max_size=10_000_000,
                                       ping_interval=10, ping_timeout=360)
        resp = json.loads(await ws.recv())
        agent_id = resp["to"]
        # Mark this client as an agent so other sessions won't pair with it
        self._agent_ids.add(agent_id)

        # Wait for Unity (Chrome) to connect — exclude agents and already-paired Unity IDs
        unity_id = None
        for _ in range(120):  # 60s timeout (120 * 0.5s)
            used = self._used_unity_ids()
            for cid in list(self._ws_clients.keys()):
                if cid not in self._agent_ids and cid not in used:
                    unity_id = cid
                    break
            if unity_id:
                break
            await asyncio.sleep(0.5)

        if not unity_id:
            await ws.close()
            raise RuntimeError("Unity WebGL failed to connect within timeout")

        # Register partner
        reg = {
            "command": "Handshake",
            "from": agent_id,
            "to": unity_id,
            "messages": ["register"],
            "payload": base64.b64encode(b"").decode(),
        }
        await ws.send(json.dumps(reg))
        ack = json.loads(await ws.recv())
        if ack.get("command") != "ACK":
            await ws.close()
            raise RuntimeError(f"Partner registration failed: {ack}")

        LOGGER.info(f"Agent {agent_id[:8]} paired with Unity {unity_id[:8]}")
        return ws, agent_id, unity_id

    def _used_unity_ids(self) -> set:
        """Get set of Unity IDs already assigned to sessions."""
        return {s["unity_id"] for s in self._session_state.values()}

    # ── BaseGymHandler interface ─────────────────────────────────────

    async def create_env(self, env_config: Dict[str, Any]) -> IvisparEnv:
        """Create an iVISPAR env with its own Chrome + WS pair."""
        await self._ensure_infra()

        # Serialize Chrome+Unity pairing — Unity loads in ~3s, so parallelism
        # in pairing buys little but creates ID collision races.
        async with self._create_lock:
            chrome = self._launch_chrome()
            try:
                ws, agent_id, unity_id = await self._connect_agent_ws()
            except Exception:
                chrome.terminate()
                raise

        # Store state for cleanup
        session_key = f"{agent_id}_{unity_id}"
        self._session_state[session_key] = {
            "chrome_proc": chrome,
            "agent_ws": ws,
            "agent_id": agent_id,
            "unity_id": unity_id,
        }

        env = IvisparEnv(
            env_config=env_config,
            ws_send=ws.send,
            ws_recv=ws.recv,
            unity_id=unity_id,
            agent_id=agent_id,
            config_pool=self._config_pool if self._config_pool else None,
            on_close=self._on_session_close,
        )
        env._session_key = session_key
        return env

    async def _on_session_close(self, env: IvisparEnv):
        """Clean up Chrome process when session closes."""
        key = getattr(env, "_session_key", None)
        if key and key in self._session_state:
            state = self._session_state.pop(key)
            self._agent_ids.discard(state.get("agent_id"))

            # Send reset to Unity (best-effort, may already be torn down)
            try:
                reset_msg = {
                    "command": "Reset",
                    "from": state["agent_id"],
                    "to": state["unity_id"],
                    "messages": ["reset to main menu"],
                    "payload": base64.b64encode(b"").decode(),
                }
                await state["agent_ws"].send(json.dumps(reset_msg))
                await state["agent_ws"].close()
            except Exception as e:
                LOGGER.debug(f"WS close error during cleanup of {key[:16]}: {e}")

            # Kill the Chrome process group (preexec_fn=os.setsid in
            # _launch_chrome put each Chrome in its own pgid). Run in a thread
            # since wait() is blocking and we don't want to hold up the event loop.
            await asyncio.to_thread(self._kill_chrome_tree, state["chrome_proc"])
            LOGGER.info(f"Session {key[:16]}... cleaned up (Chrome pgid {state['chrome_proc'].pid})")

    def get_session_stats(self) -> Dict[str, Any]:
        stats = super().get_session_stats()
        stats["active_chrome_processes"] = len(self._session_state)
        stats["ws_clients"] = len(self._ws_clients)
        stats["config_pool_size"] = len(self._config_pool)
        return stats
