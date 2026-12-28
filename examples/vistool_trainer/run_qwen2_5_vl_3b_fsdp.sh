#!/usr/bin/env bash
# VisTool-RL | Qwen2.5-VL-3B | Multi-turn Visual Tool RL (DAPO / GAPO / MR.DAPO) | FSDP2 training
#
# Env-var toggles:
#   ALGO_MODE: g1_single_dapo | g2_vistool_dapo | g3_vistool_gapo | g4_vistool_mr_dapo (default)
#   INFER_BACKEND: vllm (default) | sglang
#   FREEZE_VISION_TOWER: True (default) | False

set -xeuo pipefail

########################### user-adjustable ###########################
INFER_BACKEND=${INFER_BACKEND:-vllm}
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
ALGO_MODE=${ALGO_MODE:-g4_vistool_mr_dapo}
FREEZE_VISION_TOWER=${FREEZE_VISION_TOWER:-True}

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}
DATA_DIR=${DATA_DIR:-$HOME/data/chartqa_vcot_multiturn_w_tool}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}

train_batch_size=${TRAIN_BATCH_SIZE:-128}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-32}
max_prompt_length=${MAX_PROMPT_LENGTH:-2048}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
max_assistant_turns=${MAX_ASSISTANT_TURNS:-2}
max_parallel_calls=${MAX_PARALLEL_CALLS:-1}
overlong_buffer_len=${OVERLONG_BUFFER_LEN:-512}

actor_lr=${ACTOR_LR:-1e-6}
rollout_tp=${ROLLOUT_TP:-1}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.55}
rollout_n=${ROLLOUT_N:-5}

total_epochs=${TOTAL_EPOCHS:-5}
save_freq=${SAVE_FREQ:-20}
test_freq=${TEST_FREQ:-5}

project_name=${PROJECT_NAME:-verl_vistool_chartqa}
experiment_name=${EXPERIMENT_NAME:-qwen2_5_vl_3b_${ALGO_MODE}_${INFER_BACKEND}_fsdp}
########################### end user-adjustable ###########################

REPO_ROOT=$(cd -- "$(dirname "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd)
TOOL_CONFIG_PATH=${TOOL_CONFIG_PATH:-"$REPO_ROOT/examples/vistool_trainer/configs/chart_vision_tools.yaml"}
CHAT_TEMPLATE_PATH=${CHAT_TEMPLATE_PATH:-"$REPO_ROOT/examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"}

# Qwen2.5-VL's stock chat_template ignores the `tools` block, so the model never sees tool schemas.
# Hydra parses override values as YAML-like strings: wrap this multi-line Jinja template in single
# quotes and escape embedded single quotes with a backslash (json.dumps would keep \n literally).
CHAT_TEMPLATE_OVERRIDE=$(python3 -c 'import pathlib, sys; s = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"); q = chr(39); sys.stdout.write(q + s.replace(q, chr(92) + q) + q)' "$CHAT_TEMPLATE_PATH")
HAS_CUSTOM_CHAT_TEMPLATE_OVERRIDE=0
for arg in "$@"; do
    case "$arg" in
        actor_rollout_ref.model.custom_chat_template=*|+actor_rollout_ref.model.custom_chat_template=*)
            HAS_CUSTOM_CHAT_TEMPLATE_OVERRIDE=1
            ;;
    esac
done

# Map ALGO_MODE ablation toggle to advantage estimator & multi-turn settings.
case "${ALGO_MODE}" in
    g1_single_dapo)
        ADV_ESTIMATOR="grpo"
        MULTI_TURN_ENABLE="False"
        DEFAULT_AGENT_LOOP="single_turn_agent"
        ;;
    g2_vistool_dapo)
        ADV_ESTIMATOR="grpo"
        MULTI_TURN_ENABLE="True"
        DEFAULT_AGENT_LOOP="tool_agent"
        ;;
    g3_vistool_gapo)
        ADV_ESTIMATOR="gapo"
        MULTI_TURN_ENABLE="True"
        DEFAULT_AGENT_LOOP="tool_agent"
        ;;
    g4_vistool_mr_dapo)
        ADV_ESTIMATOR="mr_dapo"
        MULTI_TURN_ENABLE="True"
        DEFAULT_AGENT_LOOP="tool_agent"
        ;;
    *)
        echo "Unsupported ALGO_MODE=${ALGO_MODE}." >&2
        exit 1
        ;;
esac

DATA=(
    algorithm.adv_estimator=${ADV_ESTIMATOR}
    algorithm.use_kl_in_reward=False
    algorithm.filter_groups.enable=True
    algorithm.filter_groups.metric=acc
    algorithm.filter_groups.max_num_gen_batches=10
    data.train_files="$DATA_DIR/train.parquet"
    data.val_files="$DATA_DIR/val.parquet"
    data.image_key=images
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.truncation='error'
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)
if [ "${HAS_CUSTOM_CHAT_TEMPLATE_OVERRIDE}" -eq 0 ]; then
    MODEL+=("actor_rollout_ref.model.custom_chat_template=${CHAT_TEMPLATE_OVERRIDE}")
fi

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.freeze_vision_tower=${FREEZE_VISION_TOWER}
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.28
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
    actor_rollout_ref.rollout.agent.default_agent_loop=${DEFAULT_AGENT_LOOP}
    actor_rollout_ref.rollout.multi_turn.enable=${MULTI_TURN_ENABLE}
    actor_rollout_ref.rollout.multi_turn.format=hermes
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${max_assistant_turns}
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=${max_parallel_calls}
)

if [ "${MULTI_TURN_ENABLE}" = "True" ]; then
    ROLLOUT+=(
        actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG_PATH"
    )
fi

REWARD=(
    reward.reward_manager.name=dapo
    +reward.reward_kwargs.max_resp_len=${max_response_length}
    +reward.reward_kwargs.overlong_buffer_cfg.enable=True
    +reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}
    +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
    +reward.reward_kwargs.overlong_buffer_cfg.log=True
)

TRAINER=(
    trainer.balance_batch=True
    trainer.logger='["console","wandb"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.total_epochs=${total_epochs}
)

########################### launch ###########################
LAUNCH=(python3)
RAY=(ray_kwargs.ray_init.runtime_env.py_executable=null)
if [ "${VERL_USE_UV:-1}" != 0 ] && [ "${DEVICE:-gpu}" = gpu ] && { [ "${INFER_BACKEND}" = vllm ] || [ "${INFER_BACKEND}" = sglang ]; }; then
    LAUNCH=(uv run --frozen --all-packages --extra "${INFER_BACKEND}" --extra fsdp python3)
    RAY=(ray_kwargs.ray_init.runtime_env.py_executable="uv -v run --frozen --all-packages --extra ${INFER_BACKEND} --extra fsdp")
fi

"${LAUNCH[@]}" -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "${RAY[@]}" \
    "$@"
