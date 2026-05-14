#!/usr/bin/env bash
set -euo pipefail

# Run eval for all 3 render_modes (vision, schematic, text) using one sglang server.
# Before running, start the iVISPAR server in another terminal:
#   python -m vagen.envs.ivispar.serve --port 8004

fileroot="${fileroot:-"$HOME/projects/vagen"}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-"$SCRIPT_DIR/../config.yaml"}"
PORT="${PORT:-30000}"
LOG_DIR="${LOG_DIR:-"$SCRIPT_DIR/logs"}"
mkdir -p "$LOG_DIR"

MODEL_NAME="${MODEL_NAME:-"qwen_25_vl_3b"}"
MODEL_PATH="${QWEN25_VL_3B_PATH:-"Qwen/Qwen2.5-VL-3B-Instruct"}"
DP_SIZE="${QWEN25_VL_3B_DP:-1}"
TP_SIZE="${QWEN25_VL_3B_TP:-1}"
MEM_FRACTION="${QWEN25_VL_3B_MEM:-0.75}"

SERVER_LOG="${LOG_DIR}/${MODEL_NAME}_server.log"
SGLANG_PYTHON="${SGLANG_PYTHON:-$HOME/miniconda3/envs/sglang/bin/python}"

# Reduce CUDA memory fragmentation across runs
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ---------- Launch sglang once ----------
echo "[INFO] Launching sglang server..."
"${SGLANG_PYTHON}" -m sglang.launch_server \
  --host 0.0.0.0 \
  --log-level warning \
  --port "${PORT}" \
  --model-path "${MODEL_PATH}" \
  --dp-size "${DP_SIZE}" \
  --tp "${TP_SIZE}" \
  --trust-remote-code \
  --mem-fraction-static "${MEM_FRACTION}" \
  --disable-cuda-graph \
  --max-running-requests 1 \
  --context-length 16384 \
  --chunked-prefill-size 2048 \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

cleanup() {
  echo "[INFO] Cleanup: stopping sglang (PID=${SERVER_PID})..."
  kill "${SERVER_PID}" >/dev/null 2>&1 || true
  wait "${SERVER_PID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

source "${SCRIPT_DIR}/wait_for_server.sh"
wait_for_server

# ---------- Run eval for each mode ----------
for MODE in vision schematic text; do
  DUMP_DIR="$fileroot/rollouts/eval_ivispar_${MODEL_NAME}_${MODE}"
  EVAL_LOG="${LOG_DIR}/${MODEL_NAME}_${MODE}_eval.log"
  mkdir -p "$DUMP_DIR"

  echo ""
  echo "============================================================"
  echo "[INFO] Eval render_mode=${MODE}"
  echo "============================================================"

  MODE_CONFIG="$SCRIPT_DIR/../config_${MODE}.yaml"
  python -m vagen.evaluate.run_eval --config "${MODE_CONFIG}" \
    run.backend=sglang \
    backends.sglang.base_url="http://127.0.0.1:${PORT}/v1" \
    backends.sglang.model="${MODEL_PATH}" \
    experiment.dump_dir="${DUMP_DIR}" \
    fileroot="${fileroot}" \
    "$@" \
    2>&1 | tee "${EVAL_LOG}"
done

echo ""
echo "============================================================"
echo "[INFO] All 3 modes complete. Comparing summaries..."
echo "============================================================"
for MODE in vision schematic text; do
  SUMMARY="$fileroot/rollouts/eval_ivispar_${MODEL_NAME}_${MODE}/tag_ivispar_${MODE}/summary.json"
  if [[ -f "$SUMMARY" ]]; then
    python3 -c "
import json
with open('$SUMMARY') as f: d = json.load(f)
print(f'  ${MODE:<10} | n=${d[\"n_episodes\"] if False else \"\"}', end='')
print(f'n={d[\"n_episodes\"]} success={d[\"success_rate\"]:.0%} avg_reward={d[\"avg_cumulative_reward\"]:.2f} avg_turns={d[\"avg_turns\"]:.1f} errors={len(d[\"error_rollouts\"])}')
"
  fi
done
