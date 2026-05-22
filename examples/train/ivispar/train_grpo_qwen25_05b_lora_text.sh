#!/bin/bash
# Local debug-sized RL training run on iVISPAR (text mode) with Qwen2.5-0.5B + LoRA + GRPO.
# Goal: confirm the training path runs end-to-end on a single GPU with no Chrome/vision overhead.
#
# Before launching, the iVISPAR FastAPI server must already be running on port 8004:
#   python -m vagen.envs.ivispar.serve --port 8004

set -e
set -x

PROJECT_NAME="${PROJECT_NAME:-vagen_experiments}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-ivispar_text_grpo_qwen25_05b_lora_4x4_g1_msd2}"

BASEDIR=$(pwd)
SCRIPTDIR=$(dirname "$0")
EXPERIMENT_DIR=${BASEDIR}/exps/${PROJECT_NAME}/${EXPERIMENT_NAME}
SAVE_CHECKPOINT_DIR=${EXPERIMENT_DIR}/verl_checkpoints
DATASET_TRAIN=${SCRIPTDIR}/train_ivispar_text.yaml
DATASET_VAL=${SCRIPTDIR}/val_ivispar_text.yaml
agent_loop_config_path=${BASEDIR}/vagen/configs/agent.yaml
REF_MODEL_PATH="${REF_MODEL_PATH:-/home/march/workspace/Yaning/models/Qwen2.5-0.5B-Instruct}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/vagen/bin/python3}"
TOTAL_STEPS="${TOTAL_STEPS:-3}"          # 3 = debug smoke; 50+ for real training
SAVE_FREQ="${SAVE_FREQ:-5}"              # checkpoint cadence (low = OOM-survivable)
TEST_FREQ="${TEST_FREQ:-10}"             # validation cadence
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"  # smaller => fewer Ray AgentLoopWorkers => less RAM
ROLLOUT_N="${ROLLOUT_N:-4}"                # GRPO group size
mkdir -p ${EXPERIMENT_DIR}

# ---------- Pre-flight checks ----------
if [[ "${SKIP_IVISPAR_PREFLIGHT:-0}" != "1" ]]; then
  if ! curl -sf -o /dev/null http://localhost:8004/health 2>&1; then
    echo "[WARN] iVISPAR server not responding at http://localhost:8004/health"
    echo "[WARN] Start it before the first rollout: python -m vagen.envs.ivispar.serve --port 8004"
    echo "[WARN] (set SKIP_IVISPAR_PREFLIGHT=1 to silence this and assume it'll come up later)"
  fi
fi
if [[ ! -d "${REF_MODEL_PATH}" ]]; then
  echo "[ERROR] Model not found at ${REF_MODEL_PATH}"
  echo "[ERROR] Set REF_MODEL_PATH or download the model first."
  exit 1
fi

# ---------- Train ----------
# Pin to GPU 0 explicitly so Ray's resource auto-detection sees the device.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Push Ray's OOM killer threshold up from default 0.85 to 0.92.
# Previous run died at step 42 because RAM crept 23 -> 29 GB; this gives ~2.4 GB
# more headroom on a 32 GB machine before Ray nukes the worker.
export RAY_memory_usage_threshold="${RAY_MEM_THRESHOLD:-0.92}"

# Use CUDA 12.8 from the `sglang` conda env so flashinfer's JIT compile knows
# about Blackwell (sm_120). The system nvcc at /usr/bin is too old (CUDA 12.0).
SGLANG_CUDA_HOME="${SGLANG_CUDA_HOME:-$HOME/miniconda3/envs/sglang}"
if [[ -x "${SGLANG_CUDA_HOME}/bin/nvcc" ]]; then
  export CUDA_HOME="${SGLANG_CUDA_HOME}"
  export PATH="${SGLANG_CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${SGLANG_CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m vagen.main_ppo \
    --config-path=${BASEDIR}/vagen/configs \
    --config-name='vagen_multiturn' \
    +ray_kwargs.ray_init.num_gpus=1 \
    data.train_files=${DATASET_TRAIN} \
    data.val_files=${DATASET_VAL} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.001 \
    actor_rollout_ref.model.path=${REF_MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.optim.lr=3e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model','optimizer','extra'] \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.max_model_len=4096 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$agent_loop_config_path \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.val_before_train=${VAL_BEFORE_TRAIN} \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.default_local_dir=${SAVE_CHECKPOINT_DIR} \
    trainer.validation_data_dir=${EXPERIMENT_DIR}/validation \
    trainer.rollout_data_dir=${EXPERIMENT_DIR}/rollout_data \
    trainer.log_val_generations=4 \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.total_training_steps=${TOTAL_STEPS} 2>&1 | \
    tee ${EXPERIMENT_DIR}/${PROJECT_NAME}_${EXPERIMENT_NAME}.log
