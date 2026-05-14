"""Prompt templates for iVISPAR environment."""


def system_prompt(prompt_format: str = "free_think", grid_size: int = 4,
                  render_mode: str = "vision") -> str:
    cols = [chr(ord('A') + i) for i in range(grid_size)]
    rows = list(range(1, grid_size + 1))
    col_str = ", ".join(cols)
    row_str = ", ".join(str(r) for r in rows)

    obs_desc = {
        "vision": "You will see a 3D rendering of the puzzle from a perspective camera.",
        "schematic": (
            "You will see a 2D top-down schematic of the board.\n"
            "  - SOLID FILLED markers = the CURRENT position of each object.\n"
            "  - HOLLOW OUTLINED markers = the GOAL position of the SAME object "
            "(NOT a separate object). The hollow outline shares the same color and "
            "shape as its solid counterpart.\n"
            "  - Empty cells show chess-style coordinates (e.g., A1, B2).\n"
            "Shape legend (matplotlib markers used for each body):\n"
            "  - sphere → circle (●)\n"
            "  - cube → square (■)\n"
            "  - pyramid → upward triangle (▲)\n"
            "  - cone → downward triangle (▼)\n"
            "  - cylinder → hexagon (⬢) — when you see a hexagon, the action "
            "vocabulary calls it 'cylinder', not 'hexagon'\n"
            "  - prism → diamond (◆)\n"
            "Always use the body name (sphere/cube/pyramid/cone/cylinder/prism) "
            "in your action, never the marker name."
        ),
        "text": "You will see a text description listing each object's color, shape, current coordinate, and goal coordinate.",
    }.get(render_mode, "")

    base = (
        f"You are playing a sliding puzzle game on a {grid_size}x{grid_size} grid. "
        f"Columns are labeled {col_str} (left to right) and rows are labeled {row_str} (bottom to top).\n\n"
        f"{obs_desc}\n\n"
        "The grid contains colored geometric shapes (sphere, cube, pyramid, cylinder, cone, prism). "
        "Your goal is to move each shape from its current position to its goal position.\n\n"
        "Available actions:\n"
        "  move <color> <shape> <direction>\n"
        "  where direction is: up, down, left, right\n\n"
        "Rules:\n"
        "- You can only move one object at a time\n"
        "- Objects cannot move through other objects\n"
        "- Objects cannot move off the grid\n"
        "- An invalid move will have no effect\n\n"
        "The game is solved when all objects are at their goal positions."
    )
    return base


def format_prompt(prompt_format: str, max_actions_per_step: int = 1,
                  action_sep: str = ",", add_example: bool = False) -> str:
    if prompt_format == "free_think":
        fmt = (
            "You must respond in the following format:\n"
            "<think>your reasoning</think>\n"
            "<answer>your action(s)</answer>\n"
        )
    elif prompt_format == "wm":
        fmt = (
            "You must respond in the following format:\n"
            "<observation>describe what you see</observation>\n"
            "<think>your reasoning</think>\n"
            "<answer>your action(s)</answer>\n"
            "<prediction>predict the board state after your action</prediction>\n"
        )
    else:
        fmt = (
            "You must respond in the following format:\n"
            "<answer>your action(s)</answer>\n"
        )

    if max_actions_per_step > 1:
        fmt += f"\nYou can provide up to {max_actions_per_step} actions separated by '{action_sep}'."

    if add_example:
        fmt += (
            "\n\nAction format: 'move <color> <body> <direction>'. "
            "Use the actual color and body name shown in the current puzzle."
        )
    return fmt


def init_observation_template(img_placeholder: str) -> str:
    return (
        f"[Initial Observation]\n"
        f"Here is the current state of the puzzle: {img_placeholder}\n"
        f"Move the objects to match the goal configuration."
    )


def action_template(valid_action: str, observation: str,
                    reward: float, done: bool) -> str:
    parts = []
    if valid_action:
        parts.append(f"[Action Executed]: {valid_action}")
    else:
        parts.append("[Action]: Invalid or unrecognized action. No change.")
    parts.append(f"[Observation]: {observation}")
    parts.append(f"[Reward]: {reward:.2f}")
    if done:
        parts.append("[Status]: Puzzle solved!")
    return "\n".join(parts)
