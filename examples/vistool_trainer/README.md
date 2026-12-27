# VisTool-RL: Multimodal Visual-Tool RL on verl V1

> 中文完整说明（改动 → 数据集 → 完整流程 → TODO）见 [README.zh-CN.md](./README.zh-CN.md)。

End-to-end "Think with Images" reinforcement learning on ChartQA built natively on verl V1 (`ToolAgentLoop` + `ContinuousTokenBuilder` + `FSDP2` + `vLLM AsyncLLM` + `DAPORewardManager`).

## Architecture Overview

| Module | File | Responsibility |
|---|---|---|
| Vision Tower Freeze & Adv Metadata | `verl/workers/engine/fsdp/transformer_impl.py`, `verl/trainer/ppo/trainer_utils.py` | Wires `freeze_vision_tower` into FSDP2 module/optimizer construction and forwards `non_tensor_batch` to custom registered estimators. |
| Visual Manipulation Tools | `verl/experimental/agent_loop/tools/chart_vision_tool.py` | `ChartFocusTool` (`smart_resize` affine-aligned highlight/draw/mask) + annotation-free `ImageCropZoomTool` (Qwen2.5-VL `pixel` default / Qwen3-VL `norm_1000`), pixel-diff no-op guard, and counterfactual `perturbation` switch. |
| Anti-Hacking RLVR Scorer | `verl/experimental/reward_loop/reward_score/chartqa_vcot.py` | Binary 5% Relaxed Accuracy + strict cardinality & 1-to-1 bipartite matching (blocks `16||16||16` and `Alice||Alice` reward hacking); forwards tool metadata through `DAPORewardManager`. |
| Multi-Round Advantage Estimators | `verl/trainer/ppo/vistool_algos.py` | Registers `gapo` (difficulty-unbiased group centering) and `mr_dapo` (within-group empirical tool-necessity credit assignment + easy-group conciseness tie-breaker + no-op penalty). Partitions trajectories into disjoint valid-tool `T`, direct `D`, and invalid/no-op `N` groups (only `T` vs `D` feeds tool gain and zero-mean tie-breaking; `N` receives only its standalone penalty), and fails closed if required metadata is missing. |

The V1 trainer unpacks each rollout's `extra_fields.reward_extra_info` into `non_tensor_batch` before advantage computation, so `mr_dapo` actually receives `tool_valid` / `tool_total_calls`. Each training step also logs filtered-batch `train/filtered_{acc,tool_valid_rate,tool_calls_mean,noop_tool_rate,direct_rate,short_response_rate}` and `train/mr_dapo/{mixed_group_rate,nonzero_shaping_rate,abs_shaping_mean}` diagnostics (short responses are `<= 4` tokens, not necessarily empty).

## Canonical Script & Ablation Matrix

| `ALGO_MODE` | Multi-Turn Tools | Advantage | Purpose |
|---|---|---|---|
| `g1_single_dapo` | Off | `grpo` + DAPO (`Clip-Higher`, `token-mean`, `filter_groups`) | Single-turn direct-answer baseline |
| `g2_vistool_dapo` | On | `grpo` + DAPO | Multi-turn visual tool DAPO |
| `g3_vistool_gapo` | On | `gapo` + DAPO | Difficulty-unbiased centering |
| `g4_vistool_mr_dapo` | On | `mr_dapo` + DAPO | Tool-necessity credit assignment + conciseness tie-breaker |

## Model Download (`Qwen2.5-VL`)

Default backbone: [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) (~7.5 GB bf16; also works with `Qwen2.5-VL-7B-Instruct`).

```bash
# Option A: Hugging Face CLI (set HF_ENDPOINT=https://hf-mirror.com in Mainland China)
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct

# Option B: ModelScope
pip install -U modelscope
modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct --local_dir ~/models/Qwen2.5-VL-3B-Instruct
```

Pass `MODEL_PATH=~/models/Qwen2.5-VL-3B-Instruct` to `run_qwen2_5_vl_3b_fsdp.sh`. For `Qwen2-VL` or `Qwen3-VL`, switch `coord_space: norm_1000` in `configs/chart_vision_tools.yaml`.

## Data Preparation

All data comes from [ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data).

| File | Content | Size |
|---|---|---|
| `images/ChartQA.zip` | ChartQA raw PNG images | ~880 MB |
| `train_raw_data/train_chartqa_vcot.zip` | VCoT annotations (`train/val/test.jsonl` with `x_values_bbox` / `y_values_bbox`) | ~3.5 MB |

```bash
mkdir -p ~/data/chartqa && cd ~/data/chartqa

wget -c -O ChartQA.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true"
unzip -q ChartQA.zip

wget -c -O train_chartqa_vcot.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true"
```

Or with the HF CLI:

```bash
hf download ReFocus/ReFocus_Data \
  images/ChartQA.zip train_raw_data/train_chartqa_vcot.zip \
  --repo-type dataset --local-dir ~/data/chartqa
```

## Quickstart

1. Preprocess ChartQA-VCoT annotations to verl V1 Parquet:

```bash
python3 examples/data_preprocess/chartqa_vcot_multiturn_w_tool.py \
    --input-path ~/data/chartqa/train_chartqa_vcot.zip \
    --image-root ~/data/chartqa \
    --local-save-dir ~/data/chartqa_vcot_multiturn_w_tool
```

2. Run training (switch `ALGO_MODE` for ablations; set `perturbation: raw_copy` or `random_box` in `configs/chart_vision_tools.yaml` for counterfactual visual evaluation). The launcher automatically injects `configs/qwen_vl_tool_chat_template.jinja2` into `actor_rollout_ref.model.custom_chat_template` using Hydra-safe single-quote escaping, so Qwen2.5-VL prompts actually contain the `<tools>` schema and `<tool_call>` format instructions:

```bash
ALGO_MODE=g4_vistool_mr_dapo bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
```

3. Run all CPU unit tests locally (no GPU required):

```bash
pytest -v \
    tests/workers/engine/fsdp/test_freeze_vision_tower_on_cpu.py \
    tests/trainer/ppo/test_custom_adv_metadata_on_cpu.py \
    tests/experimental/agent_loop/tools/test_chart_vision_tool_on_cpu.py \
    tests/experimental/reward_loop/test_chartqa_vcot_reward_on_cpu.py \
    tests/experimental/reward_loop/test_dapo_reward_manager_on_cpu.py \
    tests/trainer/ppo/test_vistool_algos_on_cpu.py \
    tests/experimental/agent_loop/tools/test_vistool_chat_template_on_cpu.py
```
