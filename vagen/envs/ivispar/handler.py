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
import time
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
    Handler that manages a *pool* of Chrome + Unity WebGL instances.

    Architecture:
    - One shared HTTP server serves WebGL assets
    - One shared WebSocket relay routes messages
    - A fixed pool of warm Chrome+Unity instances is pre-launched at startup.
      Each /connect leases an idle pool slot (no Chrome boot); each /close
      resets that slot's Unity to the main menu and returns it to the pool.
      This removes the 30-90s per-session WebGL boot from the hot path.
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
        # Brief lock guarding only the atomic "claim an unpaired Unity id" scan.
        # It is NOT held while waiting (up to 300s) for Unity WebGL to load, so
        # concurrent sessions spin up their Chrome+Unity pairs in parallel
        # instead of one slow load stalling the whole queue.
        self._claim_lock = asyncio.Lock()

        # Track WS client roles to avoid agent-agent pairing
        self._agent_ids: set = set()

        # Unity ids claimed by an in-flight create_env() that has not yet been
        # recorded in _session_state. Union'd with _used_unity_ids() during the
        # claim scan so two concurrent sessions never grab the same Unity.
        self._pending_unity_ids: set = set()

        # Every Unity id ever claimed — grows monotonically. A Unity belongs to
        # exactly one Chrome for its whole life; the relay assigns a fresh uuid4
        # per WebSocket connection, so an id is never legitimately reused. Once
        # a session closes, its Unity drops out of _session_state, but its
        # Chrome is being torn down and its WS may still linger in _ws_clients
        # for a moment — without this set, a new session would re-claim that
        # dying Unity and then hang waiting on a dead Chrome.
        self._consumed_unity_ids: set = set()

        # Caps how many Chrome+Unity WebGL boots run concurrently. Booting all
        # N at once makes N WASM JIT-compiles contend for CPU/GPU, so each boot
        # runs ~N× slower and the slowest can exceed the 300s connect timeout.
        # A small limit keeps contention bounded while still overlapping I/O.
        # Only matters during pool warmup / slot replacement.
        self._launch_limit = int(os.environ.get("IVISPAR_MAX_CONCURRENT_LAUNCH", "3"))
        self._launch_sem = asyncio.Semaphore(self._launch_limit)

        # ── Chrome instance pool ─────────────────────────────────────
        # A "slot" is {chrome_proc, agent_ws, agent_id, unity_id} — a warm,
        # idle Chrome+Unity ready to be leased. Pre-warmed at startup so
        # /connect never pays the WebGL boot cost.
        self._pool_size = int(os.environ.get("IVISPAR_POOL_SIZE", "16"))
        self._idle_slots: asyncio.Queue = asyncio.Queue()
        self._all_slots: List[Dict[str, Any]] = []   # every live slot, for shutdown
        self._pool_ready = asyncio.Event()           # set once warmup finishes
        self._warm_task: Optional[asyncio.Task] = None
        # Warmup memory guard: stop launching Chromes when MemAvailable drops
        # below a floor, so the pool self-caps instead of OOM-killing the whole
        # machine. The floor RISES with pool size — `_min_free_mb` base plus
        # ~150MB reserved per already-warm slot — because an active Chrome uses
        # ~150MB more than an idle one; this guarantees the warmed pool can't
        # OOM even when every slot goes active at once.
        self._min_free_mb = int(os.environ.get("IVISPAR_MIN_FREE_MB", "3500"))
        self._active_reserve_mb = int(os.environ.get("IVISPAR_ACTIVE_RESERVE_MB", "150"))

        # Legacy per-session map — kept (empty) only because _used_unity_ids()
        # references it; with pooling, Unity claiming happens at warmup and is
        # gated by _consumed_unity_ids, so this stays empty in normal use.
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

    async def astart(self) -> None:
        """Server-startup hook (called from the service lifespan).

        Brings up the HTTP + WS infra and kicks off Chrome-pool warmup, so
        the pool is filling before any /connect arrives. Without this the
        pool would only warm lazily on the first /connect — and a client
        that waits for `pool_ready` first would then deadlock.
        """
        await self._ensure_infra()

    async def aclose(self) -> None:
        """Server-shutdown hook: close sessions, then kill the Chrome pool."""
        try:
            await super().aclose()
        finally:
            await self.shutdown()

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

        # Warm the Chrome pool in the background. The relay is up now, so Unity
        # instances can connect. Serving starts immediately; /sessions reports
        # `pool_ready` once warmup finishes so clients can wait for it.
        self._warm_task = asyncio.create_task(self._warm_pool())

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
        """Kill every pooled Chrome process group; called from FastAPI shutdown."""
        if self._warm_task is not None and not self._warm_task.done():
            self._warm_task.cancel()
        slots = list(self._all_slots)
        if slots:
            LOGGER.info(f"Shutdown: tearing down {len(slots)} pooled Chrome instances")
        for slot in slots:
            try:
                await asyncio.to_thread(self._kill_chrome_tree, slot["chrome_proc"])
            except Exception as e:
                LOGGER.warning(f"Error killing Chrome during shutdown: {e}")
        self._all_slots.clear()
        self._session_state.clear()
        self._agent_ids.clear()
        self._pending_unity_ids.clear()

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
        """Launch a true-headless Chrome pointing at the WebGL app.

        Each Chrome is started in its own session/process group via `os.setsid`
        so we can later kill the whole tree (renderers, GPU process, zygotes,
        etc.) with a single `os.killpg`. Without this, child Chrome processes
        survive when the iVISPAR server dies abnormally.

        CRITICAL: `--headless=new` plus the anti-throttling flags. Without
        `--headless`, every session opens a real desktop window; with N>1
        sessions all but one window is *occluded*, and Chrome throttles
        occluded windows — `setTimeout`/`setInterval` clamped to ~1 Hz and
        `requestAnimationFrame` (which drives the Unity WebGL game loop)
        paused. That starved the Unity game loop so each move took ~60 s
        instead of <1 s. Headless = no window = nothing to occlude/throttle;
        the explicit flags are belt-and-suspenders.
        """
        # Lean + tunable so a large warm pool fits in RAM. Text mode needs no
        # real pixels, so a small window is fine; software GL (swiftshader)
        # scales past the GPU's live-context limit for big pools.
        window = os.environ.get("IVISPAR_CHROME_WINDOW", "640,480")
        gl = os.environ.get("IVISPAR_CHROME_GL", "angle")  # angle | swiftshader
        single = os.environ.get("IVISPAR_CHROME_SINGLE_PROCESS", "0") == "1"
        cmd = [
            self._chrome_path,
            "--headless=new",                            # no window -> no occlusion throttling
            "--no-sandbox",
            "--disable-background-timer-throttling",     # keep setTimeout/setInterval at full rate
            "--disable-renderer-backgrounding",          # don't deprioritise "background" renderers
            "--disable-backgrounding-occluded-windows",  # don't throttle occluded windows
            "--disable-dev-shm-usage",                   # use /tmp, not the small /dev/shm
            "--mute-audio",
            "--enable-gpu",
            f"--use-gl={gl}",
            "--use-angle=gl",
            f"--window-size={window}",
            "--renderer-process-limit=1",                # one renderer per Chrome — leaner
            "--js-flags=--max-old-space-size=256",       # cap the JS heap
            "--disable-extensions",
            "--disable-popup-blocking",
        ]
        if single:
            # Collapse Chrome's ~6 helper processes (browser/gpu/zygote/
            # renderer/utility) into one — roughly halves per-Chrome RAM, so a
            # 64-slot pool fits. Officially "dev only" and WebGL can be flaky,
            # hence opt-in + verified at small scale first.
            cmd.append("--single-process")
        cmd.append(f"http://localhost:{self._http_port}/index.html")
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
        """Kill the whole Chrome process group (parent + renderer/gpu/zygote/utility).

        Chrome is launched with ``preexec_fn=os.setsid``, so the parent is a
        session+group leader and its pgid equals its pid; every Chrome child
        process is created inside that same group.

        The previous implementation returned as soon as the *parent* exited,
        leaving renderer children alive (they ignore SIGTERM mid-shutdown).
        It also returned early if the parent was already dead, orphaning the
        children entirely. Both leaked dozens of processes under load.

        Fix: always end with an unconditional ``SIGKILL`` to the whole group,
        whether or not the parent is still alive. pgid is taken as ``proc.pid``
        directly (guaranteed by os.setsid) so it works even for a dead parent.
        """
        pid = proc.pid
        pgid = pid  # os.setsid in _launch_chrome makes pgid == pid

        # Graceful first: SIGTERM the whole group, give the parent a moment.
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            LOGGER.warning(f"Chrome PID {pid} did not exit on SIGTERM; sending SIGKILL")

        # Always sweep the group with SIGKILL — the parent exiting does NOT
        # mean the renderer/gpu children died.
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            LOGGER.error(f"Chrome PID {pid} parent survived SIGKILL — leaking")

    async def _connect_agent_ws(self) -> tuple:
        """Connect a new agent WebSocket and claim an unpaired Unity.

        Two critical sections, both guarded by `_claim_lock`:

        1. Agent-WS setup (connect + read the relay handshake + record the id
           in `_agent_ids`). This MUST be atomic w.r.t. the claim scan: the
           moment the agent WS connects, the relay puts it in `_ws_clients`,
           and until it lands in `_agent_ids` a concurrent session's claim
           scan would mistake this agent for an unpaired Unity and "pair"
           agent-with-agent. Connecting to the local relay is ~ms, so holding
           the lock here costs almost nothing.
        2. The Unity-id claim scan itself.

        The lock is NOT held across the (up-to-300s) wait for Unity to load,
        so many sessions still bring up their Chrome+Unity pairs in parallel.
        """
        uri = f"ws://localhost:{self._ws_port}"
        # --- critical section 1: connect + identify the agent atomically ---
        async with self._claim_lock:
            ws = await websockets.connect(uri, max_size=10_000_000,
                                           ping_interval=10, ping_timeout=360)
            resp = json.loads(await ws.recv())
            agent_id = resp["to"]
            # Mark this client as an agent BEFORE releasing the lock so no
            # other session's claim scan can ever see it as an unpaired Unity.
            self._agent_ids.add(agent_id)

        # Wait for our Chrome's Unity (WebGL) to connect to the relay, then
        # claim it atomically. At higher difficulty (4x4 grid, many geoms)
        # Unity WebGL JIT-compile and asset load can exceed 60s, so we poll up
        # to 300s. Each poll holds `_claim_lock` only for the scan, so other
        # sessions claim their own Unity in parallel.
        unity_id = None
        try:
            for _ in range(600):  # 300s timeout (600 * 0.5s)
                async with self._claim_lock:
                    used = (self._used_unity_ids() | self._pending_unity_ids
                            | self._consumed_unity_ids)
                    for cid in list(self._ws_clients.keys()):
                        if cid not in self._agent_ids and cid not in used:
                            unity_id = cid
                            self._pending_unity_ids.add(cid)
                            self._consumed_unity_ids.add(cid)  # never re-claim
                            break
                if unity_id:
                    break
                await asyncio.sleep(0.5)

            if not unity_id:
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
                raise RuntimeError(f"Partner registration failed: {ack}")
        except Exception:
            # Release everything this attempt reserved before bubbling up.
            self._agent_ids.discard(agent_id)
            if unity_id:
                self._pending_unity_ids.discard(unity_id)
            try:
                await ws.close()
            except Exception:
                pass
            raise

        LOGGER.info(f"Agent {agent_id[:8]} paired with Unity {unity_id[:8]}")
        return ws, agent_id, unity_id

    def _used_unity_ids(self) -> set:
        """Get set of Unity IDs already assigned to sessions."""
        return {s["unity_id"] for s in self._session_state.values()}

    # ── Chrome instance pool ─────────────────────────────────────────

    async def _make_slot(self) -> Dict[str, Any]:
        """Launch one Chrome, pair it with an agent WS, return a warm slot."""
        async with self._launch_sem:
            chrome = self._launch_chrome()
            try:
                ws, agent_id, unity_id = await self._connect_agent_ws()
            except BaseException:
                # Kill the orphan Chrome on any failure (incl. CancelledError).
                await asyncio.to_thread(self._kill_chrome_tree, chrome)
                raise
            self._pending_unity_ids.discard(unity_id)
            return {
                "chrome_proc": chrome,
                "agent_ws": ws,
                "agent_id": agent_id,
                "unity_id": unity_id,
            }

    @staticmethod
    def _mem_available_mb() -> int:
        """Free-ish RAM in MB (Linux MemAvailable). Huge fallback if unknown."""
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) // 1024
        except Exception:
            pass
        return 1 << 30  # unknown -> don't block warmup

    async def _warm_pool(self) -> None:
        """Pre-launch the Chrome pool, in memory-guarded waves.

        Launches in waves of `_launch_limit`, checking MemAvailable before each
        wave. If free RAM drops below `_min_free_mb` the pool stops growing —
        it self-caps at what the box can safely hold instead of OOM-killing the
        whole machine (which is what happened when warmup blindly launched 64).
        """
        n = self._pool_size
        LOGGER.info(f"Warming Chrome pool: up to {n} instances "
                    f"({self._launch_limit}/wave, memory floor {self._min_free_mb}MB)...")
        t0 = time.time()
        made = 0
        capped = False
        while made < n:
            free = self._mem_available_mb()
            # Floor rises with pool size: reserve active-state headroom for
            # every slot already warmed, so the pool can't OOM when all slots
            # go active at once.
            floor = self._min_free_mb + made * self._active_reserve_mb
            if free < floor:
                LOGGER.warning(
                    f"Pool capped at {made}/{n} — memory floor reached "
                    f"(MemAvailable {free}MB < {floor}MB)"
                )
                capped = True
                break
            wave = min(self._launch_limit, n - made)
            results = await asyncio.gather(
                *[self._make_slot() for _ in range(wave)],
                return_exceptions=True,
            )
            for r in results:
                if isinstance(r, dict):
                    self._all_slots.append(r)
                    self._idle_slots.put_nowait(r)
                    made += 1
                else:
                    LOGGER.error(f"Pool slot warmup failed: {r!r}")
        self._pool_ready.set()
        tag = " (capped by memory)" if capped else ""
        LOGGER.info(f"Chrome pool ready: {made}/{n} slots warm in "
                    f"{time.time()-t0:.1f}s{tag}; MemAvailable {self._mem_available_mb()}MB")

    @staticmethod
    def _slot_alive(slot: Dict[str, Any]) -> bool:
        proc = slot.get("chrome_proc")
        ws = slot.get("agent_ws")
        if proc is None or proc.poll() is not None:
            return False
        if ws is None or getattr(ws, "closed", False):
            return False
        return True

    def _discard_slot(self, slot: Dict[str, Any]) -> None:
        """Tear down a dead/bad slot (Chrome tree + agent WS), best-effort."""
        try:
            self._all_slots.remove(slot)
        except ValueError:
            pass
        ws = slot.get("agent_ws")
        if ws is not None:
            try:
                asyncio.create_task(ws.close())
            except Exception:
                pass
        proc = slot.get("chrome_proc")
        if proc is not None:
            asyncio.create_task(asyncio.to_thread(self._kill_chrome_tree, proc))

    async def _replace_slot(self) -> None:
        """Warm one fresh slot to replace a discarded one."""
        try:
            slot = await self._make_slot()
            self._all_slots.append(slot)
            self._idle_slots.put_nowait(slot)
            LOGGER.info("Pool: replacement slot warmed")
        except Exception as e:
            LOGGER.error(f"Pool: replacement slot failed: {e!r}")

    async def _acquire_slot(self) -> Dict[str, Any]:
        """Lease an idle, healthy slot from the pool (waits if none free)."""
        while True:
            slot = await self._idle_slots.get()
            if self._slot_alive(slot):
                return slot
            LOGGER.warning(
                f"Pool: slot {str(slot.get('unity_id',''))[:8]} dead on acquire; "
                f"discarding + replacing"
            )
            self._discard_slot(slot)
            asyncio.create_task(self._replace_slot())

    async def _release_slot(self, slot: Dict[str, Any]) -> None:
        """Reset a slot's Unity to the main menu and return it to the pool."""
        if not self._slot_alive(slot):
            LOGGER.warning("Pool: released slot is dead; replacing")
            self._discard_slot(slot)
            asyncio.create_task(self._replace_slot())
            return
        ws = slot["agent_ws"]
        try:
            reset_msg = {
                "command": "Reset",
                "from": slot["agent_id"],
                "to": slot["unity_id"],
                "messages": ["reset to main menu"],
                "payload": base64.b64encode(b"").decode(),
            }
            await ws.send(json.dumps(reset_msg))
            # Drain whatever Unity sends back (Reset ack, any late step
            # response) so the next session reusing this slot starts with a
            # clean WS buffer. Stops early once 0.2s passes with no message.
            deadline = time.time() + 3.0
            while time.time() < deadline:
                try:
                    await asyncio.wait_for(ws.recv(), timeout=0.2)
                except (asyncio.TimeoutError, Exception):
                    break
            self._idle_slots.put_nowait(slot)
        except Exception as e:
            LOGGER.warning(f"Pool: slot reset failed ({e!r}); replacing")
            self._discard_slot(slot)
            asyncio.create_task(self._replace_slot())

    # ── BaseGymHandler interface ─────────────────────────────────────

    async def create_env(self, env_config: Dict[str, Any]) -> IvisparEnv:
        """Lease a warm Chrome+Unity slot from the pool and bind an env to it.

        No Chrome is launched here — the pool was pre-warmed at startup.
        `_acquire_slot` waits if every slot is currently in use, which gives
        natural backpressure (concurrency is capped at the pool size).
        """
        await self._ensure_infra()
        slot = await self._acquire_slot()
        ws = slot["agent_ws"]
        env = IvisparEnv(
            env_config=env_config,
            ws_send=ws.send,
            ws_recv=ws.recv,
            unity_id=slot["unity_id"],
            agent_id=slot["agent_id"],
            config_pool=self._config_pool if self._config_pool else None,
            on_close=self._on_session_close,
        )
        env._slot = slot
        return env

    async def _on_session_close(self, env: IvisparEnv):
        """Return the env's Chrome slot to the pool (reset to menu, not killed)."""
        slot = getattr(env, "_slot", None)
        if slot is not None:
            await self._release_slot(slot)

    def get_session_stats(self) -> Dict[str, Any]:
        stats = super().get_session_stats()
        stats["pool_size"] = self._pool_size
        stats["pool_total"] = len(self._all_slots)
        stats["pool_idle"] = self._idle_slots.qsize()
        stats["pool_ready"] = self._pool_ready.is_set()
        stats["ws_clients"] = len(self._ws_clients)
        stats["config_pool_size"] = len(self._config_pool)
        return stats
