"""
Benchmark: async multi-client stress test for the iVISPAR remote service.

Each client opens a session, runs a fixed number of dump-action steps, and
closes. Cloned from `vagen/envs/navigation/benchmark.py`. The goal is to
exercise concurrent Chrome+Unity sessions and detect process leaks.

Usage:
    python -m vagen.envs.ivispar.benchmark \
        --base_url http://localhost:8004 \
        --num_clients 32 \
        --num_steps 3 \
        --num_rounds 1

The script also reports the Chrome process count before and 15 s after the
benchmark — non-zero delta indicates the env handler is leaking subprocesses.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import time
from dataclasses import dataclass, field
from typing import List

import fire

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("benchmark")


# ---------------------------------------------------------------------------
# Dump action — fixed string in free_think format. The env will treat this as
# a (probably invalid) move and short-circuit; we only care about exercising
# the session lifecycle, not the game logic.
# ---------------------------------------------------------------------------
DUMP_ACTION = (
    "<think>Stress-test placeholder.</think>"
    "<answer>move red sphere up</answer>"
)


def chrome_count(http_port: int = 8080) -> int:
    """Count Chrome processes (and their children) pointing at the iVISPAR
    WebGL HTTP server. We match `chrome` (any path) followed eventually by
    the URL — this catches the parent launched by the handler AND its zygote
    / renderer / GPU children, all of which inherit the URL in their argv via
    `--shared-files`-style descriptors. We also match Chrome subprocesses by
    `crashpad-handler-pid=<parent>` to count helpers spawned after launch.
    """
    matched_pids: set[int] = set()

    # Pass 1: parents — Chrome processes whose argv contains our HTTP URL.
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", f"chrome.*localhost:{http_port}"],
            text=True,
        )
        matched_pids.update(int(p) for p in out.splitlines() if p.strip().isdigit())
    except subprocess.CalledProcessError:
        pass

    # Pass 2: children — Chrome helpers whose argv references one of the
    # parent PIDs via `--crashpad-handler-pid=<pid>`. We can't easily
    # recursively walk the tree without psutil, but the crashpad pid is a
    # reliable proxy for "this process is a Chrome subprocess of one of
    # our launched parents".
    if matched_pids:
        try:
            out = subprocess.check_output(
                ["ps", "-eo", "pid,args", "--no-headers"], text=True,
            )
            for line in out.splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    continue
                pid_s, args = parts
                if "/chrome/chrome" not in args and "google-chrome" not in args:
                    continue
                # Match the crashpad-handler-pid hint
                for parent_pid in matched_pids:
                    if f"crashpad-handler-pid={parent_pid}" in args:
                        try:
                            matched_pids.add(int(pid_s))
                        except ValueError:
                            pass
                        break
        except subprocess.CalledProcessError:
            pass

    return len(matched_pids)


# ---------------------------------------------------------------------------
# Per-client episode runner
# ---------------------------------------------------------------------------

@dataclass
class ClientResult:
    client_id: int
    seed: int
    steps_completed: int = 0
    reset_time: float = 0.0
    step_times: List[float] = field(default_factory=list)
    close_time: float = 0.0
    total_time: float = 0.0
    error: str = ""


async def run_single_client(
    client_id: int,
    base_url: str,
    num_steps: int,
    seed: int,
    timeout: float,
    env_config_overrides: dict,
) -> ClientResult:
    """Run one client: connect → reset → N dump-action steps → close."""
    from vagen.envs_remote import GymImageEnvClient

    result = ClientResult(client_id=client_id, seed=seed)
    t0 = time.perf_counter()

    env_config = {
        "base_urls": [base_url],
        "timeout": timeout,
        "retries": 3,
        "backoff": 1.0,
        "prompt_format": "free_think",
        "max_actions_per_step": 1,
        "action_sep": ",",
        "format_reward": 0.1,
        "success_reward": 10.0,
        "grid_size": 3,
        "num_geoms_min": 1,
        "num_geoms_max": 1,
        "max_solve_distance": 1,
        **env_config_overrides,
    }

    env = GymImageEnvClient(env_config)
    try:
        t_reset = time.perf_counter()
        await env.reset(seed)
        result.reset_time = time.perf_counter() - t_reset

        for _ in range(num_steps):
            t_step = time.perf_counter()
            obs, reward, done, info = await env.step(DUMP_ACTION)
            result.step_times.append(time.perf_counter() - t_step)
            result.steps_completed += 1
            if done:
                break

        t_close = time.perf_counter()
        await env.close()
        result.close_time = time.perf_counter() - t_close

    except Exception as e:
        result.error = str(e)
        LOGGER.error(f"[Client {client_id}] Error: {e}")
        try:
            await env.close()
        except Exception:
            pass

    result.total_time = time.perf_counter() - t0
    return result


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

async def _run_benchmark(
    base_url: str = "http://localhost:8004",
    http_port: int = 8080,
    num_rounds: int = 1,
    num_clients: int = 8,
    num_steps: int = 3,
    timeout: float = 60.0,
    leak_check_wait: float = 15.0,
    env_config_overrides: dict | None = None,
):
    overrides = env_config_overrides or {}
    all_round_stats = []

    LOGGER.info(
        f"Benchmark: {num_rounds} rounds × {num_clients} clients × {num_steps} steps"
    )
    LOGGER.info(f"Server: {base_url}")
    LOGGER.info(f"render_mode: {overrides.get('render_mode', 'vision')}")

    chrome_before = chrome_count(http_port)
    LOGGER.info(f"Chrome processes before benchmark: {chrome_before}")

    import httpx
    async with httpx.AsyncClient(timeout=10) as hc:
        try:
            resp = await hc.get(f"{base_url}/health")
            LOGGER.info(f"Health check: {resp.json()}")
        except Exception as e:
            LOGGER.error(f"Health check failed: {e}. Is the server running?")
            return

        # Wait for the Chrome pool to finish warming so warmup time isn't
        # charged to the first round's Reset measurements. Poll /sessions
        # until pool_ready and enough idle slots exist for this benchmark.
        warm_deadline = time.perf_counter() + 1800.0  # 30 min cap
        while time.perf_counter() < warm_deadline:
            try:
                st = (await hc.get(f"{base_url}/sessions")).json()
            except Exception:
                await asyncio.sleep(2.0)
                continue
            if "pool_ready" not in st:
                LOGGER.info("Server has no Chrome pool (older handler) — skipping pool wait")
                break
            ready, idle, total = (st.get("pool_ready"), st.get("pool_idle", 0),
                                  st.get("pool_total", 0))
            if ready and idle >= num_clients:
                LOGGER.info(f"Chrome pool ready: {idle} idle / {total} total slots")
                break
            LOGGER.info(f"Waiting for Chrome pool: ready={ready} "
                        f"idle={idle}/{total} (need {num_clients})...")
            await asyncio.sleep(5.0)

    benchmark_start = time.perf_counter()

    for round_idx in range(num_rounds):
        LOGGER.info(f"--- Round {round_idx + 1}/{num_rounds} ---")
        round_start = time.perf_counter()

        tasks = [
            run_single_client(
                client_id=i,
                base_url=base_url,
                num_steps=num_steps,
                seed=round_idx * num_clients + i,
                timeout=timeout,
                env_config_overrides=overrides,
            )
            for i in range(num_clients)
        ]
        results: List[ClientResult] = await asyncio.gather(*tasks)

        round_time = time.perf_counter() - round_start

        errors = [r for r in results if r.error]
        successful = [r for r in results if not r.error]
        reset_times = [r.reset_time for r in successful]
        all_step_times = [t for r in successful for t in r.step_times]
        close_times = [r.close_time for r in successful]
        total_steps = sum(r.steps_completed for r in successful)

        stats = {
            "round": round_idx + 1,
            "round_time": round_time,
            "num_successful": len(successful),
            "num_errors": len(errors),
            "total_steps": total_steps,
            "throughput_steps_per_sec": total_steps / round_time if round_time > 0 else 0,
            "avg_reset_time": sum(reset_times) / len(reset_times) if reset_times else 0,
            "avg_step_time": sum(all_step_times) / len(all_step_times) if all_step_times else 0,
            "max_step_time": max(all_step_times) if all_step_times else 0,
            "avg_close_time": sum(close_times) / len(close_times) if close_times else 0,
        }
        all_round_stats.append(stats)

        LOGGER.info(f"  Round time:   {stats['round_time']:.2f}s")
        LOGGER.info(
            f"  Successful:   {stats['num_successful']}/{num_clients}, "
            f"Errors: {stats['num_errors']}"
        )
        LOGGER.info(
            f"  Steps:        {stats['total_steps']} total, "
            f"{stats['throughput_steps_per_sec']:.1f} steps/s"
        )
        LOGGER.info(
            f"  Reset (avg):  {stats['avg_reset_time']:.3f}s, "
            f"Step (avg/max): {stats['avg_step_time']:.3f}s / {stats['max_step_time']:.3f}s, "
            f"Close (avg): {stats['avg_close_time']:.3f}s"
        )

        if errors:
            for r in errors[:3]:
                LOGGER.warning(f"  Error client {r.client_id}: {r.error}")

    benchmark_total = time.perf_counter() - benchmark_start

    LOGGER.info("=" * 60)
    LOGGER.info("BENCHMARK SUMMARY")
    LOGGER.info("=" * 60)
    LOGGER.info(f"  Total time:       {benchmark_total:.2f}s")

    avg_round = sum(s["round_time"] for s in all_round_stats) / len(all_round_stats)
    avg_throughput = sum(s["throughput_steps_per_sec"] for s in all_round_stats) / len(all_round_stats)
    total_errors = sum(s["num_errors"] for s in all_round_stats)
    total_steps_all = sum(s["total_steps"] for s in all_round_stats)

    LOGGER.info(f"  Avg round time:   {avg_round:.2f}s")
    LOGGER.info(f"  Avg throughput:   {avg_throughput:.1f} steps/s")
    LOGGER.info(f"  Total steps:      {total_steps_all}")
    LOGGER.info(f"  Total errors:     {total_errors}")

    # Leak check
    LOGGER.info("-" * 60)
    LOGGER.info(f"Waiting {leak_check_wait}s for Chrome cleanup...")
    await asyncio.sleep(leak_check_wait)
    chrome_after = chrome_count(http_port)
    delta = chrome_after - chrome_before
    LOGGER.info(f"Chrome processes after benchmark: {chrome_after}")
    LOGGER.info(
        f"Chrome leak delta: {delta:+d}  "
        f"({'CLEAN' if delta == 0 else 'LEAK DETECTED'})"
    )
    LOGGER.info("=" * 60)


def main(
    base_url: str = "http://localhost:8004",
    http_port: int = 8080,
    num_rounds: int = 1,
    num_clients: int = 8,
    num_steps: int = 3,
    timeout: float = 60.0,
    leak_check_wait: float = 15.0,
    render_mode: str = "vision",
    grid_size: int = 3,
    num_geoms_min: int = 1,
    num_geoms_max: int = 1,
    max_solve_distance: int = 1,
):
    """
    Run async multi-client benchmark against the iVISPAR service.

    Args:
        base_url: iVISPAR FastAPI server URL.
        http_port: Port the iVISPAR HTTP server uses for the WebGL build
            (used only to identify Chrome processes for leak detection).
        num_rounds: Number of benchmark rounds.
        num_clients: Number of concurrent clients per round.
        num_steps: Number of steps each client takes.
        timeout: HTTP request timeout in seconds.
        leak_check_wait: Seconds to wait after benchmark for Chrome cleanup.
        render_mode: Observation modality — vision / schematic / text.
        grid_size: iVISPAR grid edge length (3 or 4).
        num_geoms_min/num_geoms_max: per-episode geom-count range.
        max_solve_distance: per-object Manhattan cap from start to goal.
    """
    asyncio.run(
        _run_benchmark(
            base_url=base_url,
            http_port=http_port,
            num_rounds=num_rounds,
            num_clients=num_clients,
            num_steps=num_steps,
            timeout=timeout,
            leak_check_wait=leak_check_wait,
            env_config_overrides={
                "render_mode": render_mode,
                "grid_size": grid_size,
                "num_geoms_min": num_geoms_min,
                "num_geoms_max": num_geoms_max,
                "max_solve_distance": max_solve_distance,
            },
        )
    )


if __name__ == "__main__":
    fire.Fire(main)
