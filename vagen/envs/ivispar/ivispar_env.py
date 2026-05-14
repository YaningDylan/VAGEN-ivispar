"""
iVISPAR environment for VAGEN.

Each instance communicates with a Unity WebGL app via WebSocket.
The handler manages Chrome processes and WebSocket relay.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from vagen.envs.gym_image_env import GymImageEnv
from .ivispar_config import IvisparEnvConfig
from .prompt import (
    system_prompt as ivispar_system_prompt,
    format_prompt,
    init_observation_template,
    action_template,
)

LOGGER = logging.getLogger(__name__)

# Valid action components
COLORS = {"red", "green", "blue", "yellow", "orange", "purple"}
SHAPES = {"sphere", "cube", "pyramid", "cylinder", "cone", "prism"}
DIRECTIONS = {"up", "down", "left", "right"}


def _parse_action(text: str) -> Optional[str]:
    """Extract a valid 'move <color> <shape> <direction>' from text."""
    text = text.lower().strip()
    m = re.search(
        r'move\s+(\w+)\s+(\w+)\s+(\w+)', text
    )
    if m:
        color, shape, direction = m.group(1), m.group(2), m.group(3)
        if color in COLORS and shape in SHAPES and direction in DIRECTIONS:
            return f"move {color} {shape} {direction}"
    return None


def _parse_response(response: str, prompt_format: str, action_sep: str,
                    max_actions: int) -> Dict:
    """Parse LLM response and extract actions."""
    from vagen.envs.sokoban.utils.utils import parse_response
    parsed = parse_response(
        response=response,
        prompt_format=prompt_format,
        action_sep=action_sep,
        max_actions=max_actions,
    )

    # Re-parse actions as iVISPAR move commands
    valid_actions = []
    if parsed.get("action_content"):
        raw = parsed["action_content"]
        for part in raw.split(action_sep):
            action = _parse_action(part)
            if action:
                valid_actions.append(action)
                if len(valid_actions) >= max_actions:
                    break

    # Fallback: try parsing from raw response
    if not valid_actions:
        for part in response.split(action_sep):
            action = _parse_action(part)
            if action:
                valid_actions.append(action)
                if len(valid_actions) >= max_actions:
                    break

    parsed["actions"] = valid_actions
    return parsed


class IvisparEnv(GymImageEnv):
    """Async iVISPAR environment using WebSocket to Unity WebGL."""

    def __init__(
        self,
        env_config: Dict[str, Any],
        ws_send=None,
        ws_recv=None,
        unity_id: str = "",
        agent_id: str = "",
        config_pool: Optional[List[Dict]] = None,
        on_close=None,
    ):
        super().__init__(env_config)
        self.config = IvisparEnvConfig(**{
            k: v for k, v in env_config.items()
            if k in IvisparEnvConfig.__dataclass_fields__
        })

        # WebSocket callables (injected by handler)
        self._ws_send = ws_send
        self._ws_recv = ws_recv
        self._unity_id = unity_id
        self._agent_id = agent_id

        # Pre-generated puzzle configs (injected by handler)
        self._config_pool = config_pool or []

        # Cleanup callback (e.g. handler.s _on_session_close) — invoked exactly
        # once when env.close() is called. The framework calls env.close()
        # both on explicit client close and on idle timeout, so this is the
        # robust place to release Chrome/WS resources.
        self._on_close = on_close
        self._closed = False

        # Episode state
        self.total_reward: float = 0.0
        self.reward: float = 0.0
        self.valid_actions: List[str] = []
        self.current_config: Optional[Dict] = None
        self.board_state: Optional[List] = None
        self.is_solved: bool = False
        self.rng = random.Random()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._on_close is not None:
            try:
                await self._on_close(self)
            except Exception as e:
                LOGGER.warning(f"on_close callback raised: {e}")

    async def system_prompt(self) -> Dict[str, Any]:
        prompt_text = ivispar_system_prompt(
            prompt_format=self.config.prompt_format,
            grid_size=self.config.grid_size,
            render_mode=self.config.render_mode,
        )
        fmt_text = format_prompt(
            prompt_format=self.config.prompt_format,
            max_actions_per_step=self.config.max_actions_per_step,
            action_sep=self.config.action_sep,
            add_example=True,
        )
        return {"obs_str": prompt_text + "\n" + fmt_text}

    async def reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self.rng.seed(seed)
        self.total_reward = 0.0
        self.reward = 0.0
        self.valid_actions = []
        self.is_solved = False

        # Pick a config from pool or generate one
        if self._config_pool:
            idx = self.rng.randint(0, len(self._config_pool) - 1)
            self.current_config = self._config_pool[idx]
        else:
            self.current_config = self._generate_simple_config(seed)

        # Ensure rendering is on
        self.current_config["use_rendering"] = True
        self.current_config["screenshot_alpha"] = self.config.screenshot_alpha

        # Send Setup to Unity
        setup_msg = {
            "command": "Setup",
            "from": self._agent_id,
            "to": self._unity_id,
            "messages": [json.dumps(self.current_config)],
            "payload": base64.b64encode(b"").decode(),
        }
        await self._ws_send(json.dumps(setup_msg))
        # First Screenshot is the post-Setup state (objects at goal_coordinate)
        await self._ws_recv()

        # Send "start" to trigger InitTargets() — moves objects from goal to start
        start_msg = {
            "command": "GameInteraction",
            "from": self._agent_id,
            "to": self._unity_id,
            "messages": ["start"],
            "payload": base64.b64encode(b"").decode(),
        }
        await self._ws_send(json.dumps(start_msg))
        resp = json.loads(await self._ws_recv())

        # Parse the post-start response (objects now at start_coordinate)
        obs, info = self._process_response(resp, step_idx=0, is_reset=True)
        return obs, info

    async def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        parsed = _parse_response(
            response=action_str,
            prompt_format=self.config.prompt_format,
            action_sep=self.config.action_sep,
            max_actions=self.config.max_actions_per_step,
        )

        self.reward = 0.0
        self.valid_actions = []
        info: Dict[str, Any] = {}
        info.update(parsed)

        metrics = {
            "turn_metrics": {
                "action_is_valid": len(parsed["actions"]) > 0,
                "action_is_effective": False,
            },
            "traj_metrics": {"success": False},
        }

        if not parsed["actions"]:
            self.reward += self.config.format_penalty
            info["metrics"] = metrics
            info["success"] = False
            self.total_reward += self.reward
            obs = {"obs_str": "Invalid action. Please use: move <color> <shape> <direction>"}
            return obs, self.reward, False, info

        # Format reward
        if parsed.get("format_correct", True):
            self.reward += self.config.format_reward

        # Execute actions one by one
        last_resp = None
        for action in parsed["actions"]:
            msg = {
                "command": "GameInteraction",
                "from": self._agent_id,
                "to": self._unity_id,
                "messages": [action],
                "payload": base64.b64encode(b"").decode(),
            }
            await self._ws_send(json.dumps(msg))
            last_resp = json.loads(await self._ws_recv())

        self.valid_actions = parsed["actions"]

        # Process response
        obs, step_info = self._process_response(last_resp, step_idx=-1, is_reset=False)

        done = step_info.get("game_done", False)
        if done:
            self.is_solved = True
            self.reward += self.config.success_reward
            metrics["traj_metrics"]["success"] = True

        metrics["turn_metrics"]["action_is_effective"] = True
        info["metrics"] = metrics
        info["success"] = done
        self.total_reward += self.reward

        return obs, self.reward, done, info

    def _process_response(self, resp: Dict, step_idx: int,
                          is_reset: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Parse a Unity WebSocket response into (obs, info).

        Pure parsing of the protocol-level fields (`messages`, `payload`); the
        actual observation rendering is delegated to `_render_async`, which
        handles the per-`render_mode` branching in one place — mirroring
        Sokoban's pattern (vagen/envs/sokoban/sokoban_env.py:204).
        """
        info: Dict[str, Any] = {}
        board_data: List[Dict] = []

        if resp.get("messages"):
            try:
                msg_data = json.loads(resp["messages"][0])
                self.board_state = msg_data.get("board_state", [])
                info["game_done"] = msg_data.get("game_done", False)
                board_data = msg_data.get("board_data", [])
                info["board_data"] = board_data
            except (json.JSONDecodeError, IndexError):
                pass

        obs = self._render_async(resp, board_data, init_obs=is_reset)
        return obs, info

    def _render_async(self, resp: Dict, board_data: List[Dict], *,
                      init_obs: bool) -> Dict[str, Any]:
        """Render the current state per `self.config.render_mode`.

        Modelled directly on Sokoban's `_render_async` so the iVISPAR env
        follows the standard VAGEN convention: a single function owns all
        per-modality branching, and `multi_modal_input` is included only when
        an image was produced.
        """
        mode = self.config.render_mode
        placeholder = self.config.image_placeholder
        multi_modal_input: Optional[Dict[str, List[Image.Image]]] = None
        img_str: str = placeholder

        if mode == "vision":
            payload = resp.get("payload", "")
            if payload and len(payload) > 100:
                try:
                    raw = base64.b64decode(payload)
                    img = Image.frombytes('RGBA', (1200, 900), raw, 'raw')
                    img = img.transpose(Image.FLIP_TOP_BOTTOM).convert('RGB')
                    # Resize to reduce VLM token cost (multi-turn context blows up otherwise)
                    img = img.resize((600, 450), Image.LANCZOS)
                    multi_modal_input = {placeholder: [img]}
                except Exception as e:
                    LOGGER.warning(f"Failed to decode vision image: {e}")

        elif mode == "schematic":
            try:
                from .render_2d import render_schematic
                img = render_schematic(board_data, grid_size=self.config.grid_size)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                img = img.resize((600, 450), Image.LANCZOS)
                multi_modal_input = {placeholder: [img]}
            except Exception as e:
                LOGGER.warning(f"Failed to render 2D schematic: {e}")

        elif mode == "text":
            img_str = self._format_board_as_text(board_data)

        else:
            raise ValueError(f"Unknown render_mode: {mode}")

        fmt_text = format_prompt(
            prompt_format=self.config.prompt_format,
            max_actions_per_step=self.config.max_actions_per_step,
            action_sep=self.config.action_sep,
            add_example=False,
        )

        if init_obs:
            obs_str = init_observation_template(img_str) + "\n" + fmt_text
        else:
            valid_action_str = ", ".join(self.valid_actions) if self.valid_actions else ""
            obs_str = action_template(
                valid_action=valid_action_str,
                observation=img_str,
                reward=self.reward,
                done=self.is_solved,
            ) + "\n" + fmt_text

        obs: Dict[str, Any] = {"obs_str": obs_str}
        if multi_modal_input is not None:
            obs["multi_modal_input"] = multi_modal_input
        return obs

    @staticmethod
    def _format_board_as_text(board_data: List[Dict]) -> str:
        """Render board state as plain text for text mode."""
        if not board_data:
            return "(empty board)"
        lines = []
        for obj in board_data:
            color = obj.get("color", "?")
            body = obj.get("body", "?")
            cur = obj.get("current_coordinate", [None, None])
            goal = obj.get("goal_coordinate", [None, None])
            status = "AT GOAL" if cur == goal else "needs to move"
            lines.append(
                f"- {color} {body}: at ({cur[0]},{cur[1]}), goal ({goal[0]},{goal[1]}) [{status}]"
            )
        return "\n".join(lines)

    def _generate_simple_config(self, seed: int) -> Dict:
        """Generate a simple puzzle config for testing.

        Each object's goal is placed within `max_dist` Manhattan distance from
        its start (default 1 = adjacent), so the LLM has a tractable problem.
        """
        rng = random.Random(seed)
        gs = self.config.grid_size
        max_dist = getattr(self.config, "max_solve_distance", 2)

        # Sort to make shape/color order deterministic across Python runs.
        # Exclude 'cylinder' since its 2D marker (hexagon) confuses VLMs.
        colors = sorted(COLORS)
        shapes = sorted(s for s in SHAPES if s != "cylinder")
        rng.shuffle(colors)
        rng.shuffle(shapes)
        n_geoms = rng.randint(self.config.num_geoms_min, self.config.num_geoms_max)
        n_geoms = min(n_geoms, gs * gs // 2, len(colors))

        used_starts = set()
        used_goals = set()
        landmarks = []
        for i in range(n_geoms):
            # Pick a start position not already used
            for _ in range(50):
                start = (rng.randint(0, gs - 1), rng.randint(0, gs - 1))
                if start not in used_starts and start not in used_goals:
                    break
            used_starts.add(start)

            # Pick a goal within max_dist Manhattan distance, not occupied
            for _ in range(50):
                dx = rng.randint(-max_dist, max_dist)
                dy = rng.randint(-max_dist, max_dist)
                if dx == 0 and dy == 0:
                    continue
                if abs(dx) + abs(dy) > max_dist:
                    continue
                gx, gy = start[0] + dx, start[1] + dy
                if 0 <= gx < gs and 0 <= gy < gs:
                    goal = (gx, gy)
                    if goal not in used_starts and goal not in used_goals:
                        break
            else:
                goal = start  # fallback (shouldn't happen on small boards)
            used_goals.add(goal)

            landmarks.append({
                "geom_nr": i + 1,
                "body": shapes[i % len(shapes)],
                "color": colors[i % len(colors)],
                "start_coordinate": list(start),
                "goal_coordinate": list(goal),
            })

        return {
            "config_instance_id": f"gen_seed_{seed}",
            "experiment_type": "SlidingGeomPuzzle",
            "grid_size": gs,
            "landmarks": landmarks,
            "use_rendering": True,
            "screenshot_alpha": 1.0,
            "auto_done_check": True,  # Unity auto-detects when puzzle is solved
        }
