"""Configuration for iVISPAR environment."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class IvisparEnvConfig:
    # Puzzle settings
    env_id: str = "SlidingGeomPuzzle"  # SlidingGeomPuzzle or SlidingTilePuzzle
    grid_size: int = 4
    num_geoms_min: int = 3
    num_geoms_max: int = 5
    complexity_c1_min: int = 3
    complexity_c1_max: int = 10
    complexity_c2_min: int = 0
    complexity_c2_max: int = 0
    max_solve_distance: int = 2  # Manhattan distance from start to goal (lower = easier)

    # Rendering
    render_mode: str = "vision"  # "vision" (3D) | "schematic" (2D) | "text"
    screenshot_alpha: float = 1.0

    # Prompt / action format
    prompt_format: str = "free_think"
    max_actions_per_step: int = 1
    action_sep: str = ","
    image_placeholder: str = "<image>"

    # Reward
    format_reward: float = 0.1
    format_penalty: float = 0.0
    success_reward: float = 10.0

    # Grid label display
    grid_label: str = "both"  # "both", "cell", "edge", "none"

    def get_score_config(self):
        return {
            "grid_size": self.grid_size,
            "complexity_c1_min": self.complexity_c1_min,
            "complexity_c1_max": self.complexity_c1_max,
        }
