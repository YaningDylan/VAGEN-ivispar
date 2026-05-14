# iVISPAR (Interactive Visual-Spatial Reasoning)

iVISPAR is a 3D sliding-geom puzzle environment. Colored shapes start on a
grid; the agent must move each one to its goal position. The simulator runs
in Unity WebGL via headless Chrome; VAGEN talks to it through a thin
WebSocket bridge wrapped in a FastAPI server (`vagen.envs.ivispar.serve`).

## Modalities

`IvisparEnv` follows the same single-class + `render_mode` switch convention
as Sokoban — change one config field and the same env emits a different
observation format:

| `render_mode` | What the agent sees | When to use |
|---|---|---|
| `vision` | 1200x900 → 600x450 RGB screenshot of the Unity 3D scene | default; closest to the original iVISPAR paper |
| `schematic` | 2D top-down matplotlib schematic — solid filled marker = current position, hollow outlined marker (same color) = goal position, empty cells show chess-style coords (A1, B2, ...) | clearer for symbolic reasoning, no perspective ambiguity |
| `text` | plain-text JSON-style listing of each object's color, body, current_coordinate, goal_coordinate | strongest signal for small VLMs; useful as a baseline / curriculum starting point |

The *only* thing that changes between the three is the rendering branch in
`IvisparEnv._render_async` (`vagen/envs/ivispar/ivispar_env.py`); everything
else (game logic, action parsing, server) is shared.

## Installation

Install dependencies:

```bash
pip install websockets fire matplotlib seaborn
```

Ensure Google Chrome is installed and `google-chrome` is on PATH.

The Unity WebGL build is expected at `~/workspace/Yaning/iVISPAR/iVISPAR/`
(or set `--webgl_dir` / `IVISPAR_DIR`).

## Evaluation

Start the iVISPAR server, then run eval. Each modality has its own config
YAML; the helper `eval_all_modes.sh` runs all three back-to-back against a
single sglang server.

```bash
# Terminal 1: start the iVISPAR env server
python -m vagen.envs.ivispar.serve --port 8004

# Terminal 2: run all three modes (vision / schematic / text)
bash examples/evaluate/ivispar/sglang/eval_all_modes.sh

# ...or run a single mode (point at one of the per-mode configs):
python -m vagen.evaluate.run_eval --config examples/evaluate/ivispar/config_vision.yaml
```

## Training

The same shell script trains the agent under any modality — set `MODE` to
pick which YAML pair to use:

```bash
# Terminal 1: start server
python -m vagen.envs.ivispar.serve --port 8004

# Terminal 2: train (default MODE=vision)
bash examples/train/ivispar/train_ppo_qwen25vl3b.sh

# or for the other two modalities:
MODE=schematic bash examples/train/ivispar/train_ppo_qwen25vl3b.sh
MODE=text      bash examples/train/ivispar/train_ppo_qwen25vl3b.sh
```

Each mode has its own train/val YAML at
`examples/train/ivispar/{train,val}_ivispar_{vision,schematic,text}.yaml`,
and the script picks the matching pair automatically.
