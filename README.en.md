<div align="center">

<h1>VisTool-RL</h1>

<h3>Multi-Turn Visual-Tool Reinforcement Learning for Chart Reasoning on verl V1</h3>

<p>
  <a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct"><img src="https://img.shields.io/badge/Model-Qwen2.5--VL--3B--Instruct-yellow" alt="Model"></a>
  <a href="https://huggingface.co/datasets/ReFocus/ReFocus_Data"><img src="https://img.shields.io/badge/Dataset-ReFocus%2FReFocus__Data-blue" alt="Dataset"></a>
  <a href="https://github.com/verl-project/verl"><img src="https://img.shields.io/badge/Framework-verl%20V1%20(FSDP2%20%2B%20vLLM)-purple" alt="Framework"></a>
  <a href="https://arxiv.org/abs/2501.05452"><img src="https://img.shields.io/badge/Reference-ReFocus%20(ICML%202025)-red" alt="Paper"></a>
  <img src="https://img.shields.io/badge/CPU%20Tests-25%2F25%20Passing-brightgreen" alt="Tests">
</p>

<p>
  <a href="./README.md">中文主页</a> &nbsp;|&nbsp;
  <b>English</b> &nbsp;|&nbsp;
  <a href="./examples/vistool_trainer/README.md">Trainer Docs</a> &nbsp;|&nbsp;
  <a href="./README_verl.md">Upstream verl README</a>
</p>

</div>

---

## Overview

**VisTool-RL** is an end-to-end **"Think with Images"** multi-turn visual-tool reinforcement learning framework built natively on **[verl V1](https://github.com/verl-project/verl)** (`ToolAgentLoop` + `ContinuousTokenBuilder` + `FSDP2` + `vLLM AsyncLLM` + `DAPORewardManager`).

Instead of answering chart questions in a single pass, **Qwen2.5-VL** learns to invoke native visual editing tools (`focus_chart_region` and annotation-free `crop_and_zoom`) to manipulate the input image, inspect the updated visual observation, and answer with an anti-hacking RLVR reward and multi-round tool-necessity advantage estimation (`MR.DAPO` / `GAPO`).

### Key Highlights

- **FSDP2 Vision-Tower Freezing & Metadata Forwarding (PR #1)**: End-to-end `freeze_vision_tower` plumbing (`EngineConfig → Worker → FSDPEngine → Optimizer`) excluding frozen parameters from both backward gradients and AdamW states, plus non-invasive `inspect.signature`-based `non_tensor_batch` forwarding to custom advantage estimators.
- **Affine-Aligned Visual Tools & Counterfactual Placebo Switch (PR #2)**: `focus_chart_region` aligned to `qwen_vl_utils.smart_resize` geometry + annotation-free `crop_and_zoom` (Qwen2.5-VL `pixel` default, Qwen3-VL `norm_1000` compatible), pixel-diff no-op rejection, and `perturbation` (`none` / `raw_copy` / `random_box`) for causal visual verification.
- **Anti-Hacking ChartQA RLVR Scorer (PR #3)**: Strict cardinality check + 1-to-1 Kuhn bipartite matching + binary 5% Relaxed Accuracy (blocking `16||16||16`, `Alice||Alice`, and continuous-similarity reward hacking), with shallow-copied `tool_extra_fields` / `num_turns` forwarding in `DAPORewardManager`.
- **Multi-Round Advantage Estimators `GAPO` & `MR.DAPO` (PR #4)**: Registers difficulty-unbiased `gapo` and within-group counterfactual tool-necessity credit assignment `mr_dapo` (encouraging tool use on hard prompts, zero-mean conciseness tie-breaker on easy prompts, explicit no-op penalty), with a unified 4-group ablation script.

---

## 1. Installation

```bash
git clone https://github.com/eelops/verl.git
cd verl
git checkout feat/vistool-rl

# Option A: uv (recommended, Linux + Python 3.12)
uv sync --frozen --extra vllm --extra fsdp

# Option B: pip
pip install -e ".[vllm,fsdp]"
```

---

## 2. Qwen2.5-VL Model Download

Default backbone: **[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)** (~7.5 GB bf16; also supports `Qwen/Qwen2.5-VL-7B-Instruct`, ~16.6 GB).

### Option A: Hugging Face CLI

```bash
pip install -U "huggingface_hub[cli]"
mkdir -p ~/models

hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir ~/models/Qwen2.5-VL-3B-Instruct
# Legacy CLI fallback: huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct
```

### Option B: HF-Mirror (Mainland China)

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir ~/models/Qwen2.5-VL-3B-Instruct
```

### Option C: ModelScope

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct \
  --local_dir ~/models/Qwen2.5-VL-3B-Instruct
```

> **Coordinate space note**: `Qwen2.5-VL` uses absolute pixel coordinates on the `smart_resize`'d input image (default `coord_space: pixel` in [chart_vision_tools.yaml](examples/vistool_trainer/configs/chart_vision_tools.yaml)). When switching to `Qwen2-VL` or `Qwen3-VL`, set `coord_space: norm_1000`.

---

## 3. Dataset Preparation (ChartQA-VCoT)

All raw images and VCoT annotations come from [ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data):

```bash
mkdir -p ~/data/chartqa && cd ~/data/chartqa

# Raw ChartQA images (~880 MB)
wget -c -O ChartQA.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true"
unzip -q ChartQA.zip

# VCoT annotations (~3.5 MB)
wget -c -O train_chartqa_vcot.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true"
```

Convert to verl V1 Parquet:

```bash
python3 examples/data_preprocess/chartqa_vcot_multiturn_w_tool.py \
    --input-path ~/data/chartqa/train_chartqa_vcot.zip \
    --image-root ~/data/chartqa \
    --local-save-dir ~/data/chartqa_vcot_multiturn_w_tool
```

---

## 4. Training & 4-Group Ablations

```bash
export MODEL_PATH=~/models/Qwen2.5-VL-3B-Instruct
export DATA_DIR=~/data/chartqa_vcot_multiturn_w_tool
export NGPUS_PER_NODE=4

ALGO_MODE=g1_single_dapo     bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
ALGO_MODE=g2_vistool_dapo    bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
ALGO_MODE=g3_vistool_gapo    bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
ALGO_MODE=g4_vistool_mr_dapo bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
```

---

## 5. Counterfactual Evaluation & CPU Unit Tests

Set `perturbation` in [chart_vision_tools.yaml](examples/vistool_trainer/configs/chart_vision_tools.yaml) during evaluation (`none` | `raw_copy` | `random_box`) without retraining to verify causal reliance on edited visual pixels (keep `none` during training).

Run all 25 local CPU unit tests (no GPU required):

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

---

## 6. Results (TODO)

| Configuration | ChartQA Test Acc (%) | Avg Turns | Tool Call Rate (%) | No-op Rate (%) |
|---|---|---|---|---|
| `Qwen2.5-VL-3B-Instruct` (Zero-shot) | TODO | 1.00 | 0.0 | — |
| `g1_single_dapo` | TODO | 1.00 | 0.0 | — |
| `g2_vistool_dapo` | TODO | TODO | TODO | TODO |
| `g3_vistool_gapo` | TODO | TODO | TODO | TODO |
| **`g4_vistool_mr_dapo` (Ours)** | **TODO** | **TODO** | **TODO** | **TODO** |

---

## Citation

```bibtex
@inproceedings{fu2025refocus,
  title     = {ReFocus: Visual Editing as a Chain of Thought for Structured Image Understanding},
  author    = {Fu, Xingyu and Liu, Minqian and Yang, Zhengyuan and Corring, John and Lu, Yijuan
               and Yang, Jianwei and Roth, Dan and Florencio, Dinei and Zhang, Cha},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2501.05452}
}

@article{sheng2024hybridflow,
  title   = {HybridFlow: A Flexible and Efficient RLHF Framework},
  author  = {Sheng, Guangming and Zhang, Chi and Ye, Zilingfeng and Wu, Xibin and Zhang, Wei
             and Zhang, Ru and Peng, Yanghua and Lin, Haibin and Wu, Chuan},
  journal = {arXiv preprint arXiv:2409.19256},
  year    = {2024}
}
```
