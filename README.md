<div align="center">

<h1>VisTool-RL</h1>

<h3>基于 verl V1 的多轮「看图工具」强化学习框架（Think with Images）</h3>

<p>
  <a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct"><img src="https://img.shields.io/badge/Model-Qwen2.5--VL--3B--Instruct-yellow" alt="Model"></a>
  <a href="https://huggingface.co/datasets/ReFocus/ReFocus_Data"><img src="https://img.shields.io/badge/Dataset-ReFocus%2FReFocus__Data-blue" alt="Dataset"></a>
  <a href="https://github.com/verl-project/verl"><img src="https://img.shields.io/badge/Framework-verl%20V1%20(FSDP2%20%2B%20vLLM)-purple" alt="Framework"></a>
  <a href="https://arxiv.org/abs/2501.05452"><img src="https://img.shields.io/badge/Reference-ReFocus%20(ICML%202025)-red" alt="Paper"></a>
  <img src="https://img.shields.io/badge/CPU%20Tests-25%2F25%20Passing-brightgreen" alt="Tests">
</p>

<p>
  <b>中文主页</b> &nbsp;|&nbsp;
  <a href="./README.en.md">English</a> &nbsp;|&nbsp;
  <a href="./examples/vistool_trainer/README.zh-CN.md">详细实现导读</a> &nbsp;|&nbsp;
  <a href="./README_verl.md">上游 verl 文档</a>
</p>

</div>

---

## 简介

**VisTool-RL** 是一个基于 **[verl V1](https://github.com/verl-project/verl)**（`ToolAgentLoop` + `ContinuousTokenBuilder` + `FSDP2` + `vLLM AsyncLLM` + `DAPORewardManager`）构建的端到端多模态视觉工具强化学习（**Think with Images**）项目。

与传统的单轮看图问答不同，VisTool-RL 允许 **Qwen2.5-VL** 在给出最终答案前，先主动调用原生视觉编辑工具对图表做局部高亮（`focus_chart_region`）或无标注裁剪放大（`crop_and_zoom`），再结合修改后的新图像完成多轮推理与读数，并通过 **防刷分 RLVR 阅卷器** 与 **多轮工具必要性信用分配算法（`MR.DAPO` / `GAPO`）** 进行端到端在线强化学习优化。

### 核心特性

- **🔧 FSDP2 视觉塔冻结与多轮元数据透传（PR #1）**：贯通 `EngineConfig → Worker → FSDPEngine → Optimizer` 四级 `freeze_vision_tower` 开关（视觉塔 `requires_grad=False` 且不进 AdamW，省动量显存并避免 `weight_decay` 污染），并通过 `inspect.signature` 零侵入透传 `non_tensor_batch` 给自定义优势函数。
- **🎨 仿射对齐视觉工具与反事实评测开关（PR #2）**：实现 `focus_chart_region`（按 `qwen_vl_utils.smart_resize` 精确换算原图坐标）与无标注 `crop_and_zoom`（默认适配 Qwen2.5-VL 绝对像素坐标，兼容 Qwen3-VL `norm_1000`），内置像素差分拦截无效调用，并提供 `perturbation`（`none` / `raw_copy` / `random_box`）安慰剂对照开关验证模型是否真正依赖新图视觉信息。
- **🛡️ 防刷分 ChartQA RLVR 阅卷器（PR #3）**：采用「严格数量一致 + Kuhn 一对一二分图匹配 + 5% 相对误差二值判分（ChartQA Relaxed Accuracy）」，彻底堵死 `16||16||16`、`Alice||Alice` 与连续相似度假高分漏洞，并在 `DAPORewardManager` 中补齐 `tool_extra_fields` / `num_turns` 浅拷贝透传。
- **📈 面向多轮工具的 `GAPO` 与 `MR.DAPO` 算法（PR #4）**：注册去难度偏置的 `gapo` 与组内反事实对比的 `mr_dapo`（难题鼓励有效调工具、简单题零和鼓励直答防滥用、无效调用显式惩罚），配套一键 4 组消融脚本。

---

## 目录

1. [系统架构与完整数据流](#1-系统架构与完整数据流)
2. [环境安装](#2-环境安装)
3. [Qwen2.5-VL 模型下载](#3-qwen25-vl-模型下载)
4. [数据集准备（下载 + 转换）](#4-数据集准备下载--转换)
5. [训练与四组消融实验](#5-训练与四组消融实验)
6. [评测与反事实安慰剂验证](#6-评测与反事实安慰剂验证)
7. [本地 CPU 单元测试](#7-本地-cpu-单元测试)
8. [实验结果（TODO）](#8-实验结果todo)
9. [四阶段工程改动清单](#9-四阶段工程改动清单)
10. [引用与致谢](#10-引用与致谢)

---

## 1. 系统架构与完整数据流

```text
① DataLoader（Parquet）
   └─ prompt（含可用轴标签）/ images / reward_model.ground_truth / extra_info.tools_kwargs（含 orig_size）
        │
        ▼
② Multi-Turn Rollout（vLLM AsyncLLM + ToolAgentLoop，每题采样 n=5 条轨迹）
   ├─ Turn 1：模型看原图 + 问题 → 输出 <tool_call>{"name":"focus_chart_region", ...}</tool_call>
   ├─ 视觉工具执行：按 orig_size 换算 smart_resize 坐标 → 高亮/裁剪 → 像素差分校验
   │             成功则返回 ToolResponse(image=[新图], text=...) 并记账 vistool_valid_calls += 1
   │             空操作则返回 image=None 并标记 tool_valid=False（不浪费视觉 Token）
   ├─ Turn 2：模型看「原图 + 新图 + 工具反馈」→ 输出 FINAL ANSWER: 16. TERMINATE
   └─ ContinuousTokenBuilder 拼接轨迹与 response_mask：
        response_mask = 1（模型生成的 Turn1 / Turn2 token）
        response_mask = 0（工具返回文本、插入的 <|image_pad|> 占位符、padding）
        │
        ▼
③ Anti-Hacking RLVR Reward（DAPORewardManager → chartqa_vcot.compute_score）
   ├─ 提取最后一个 FINAL ANSWER，按 || 切分多项
   ├─ 严格个数检查 + 一对一二分匹配 + 5% 相对误差二值判分 → acc ∈ {0, 1}
   └─ 浅拷贝合并 tool_extra_fields / num_turns，输出 {score, acc, format_reward, tool_valid, ...}
        │
        ▼
④ Advantage Estimation（gapo / mr_dapo，按 uid 分组）
   ├─ gapo：r_i - mean(组内)，不除组内 std，消除难度偏置
   ├─ mr_dapo：同题内「有效调工具组 T」vs「直答组 D」反事实对比 Δ = mean(T) - mean(D)
   └─ advantages = adv_scalar.unsqueeze(-1) * response_mask（仅对模型决策 token 赋优势）
        │
        ▼
⑤ Policy Update（FSDP2 + DAPO）
   ├─ Clip-Higher（0.2 / 0.28）+ 全局 token-mean + filter_groups（metric=acc）+ 去 RefPolicy
   └─ freeze_vision_tower=True：视觉塔不算梯度、不进 AdamW 优化器状态
```

### `MR.DAPO` 三种组内信用分配场景

将同一道题 `uid` 采出的 $n$ 条轨迹按 `tool_valid` 分为 **有效调工具组 $T$** 与 **直答组 $D$**，计算实证收益 $\Delta = \bar{r}_T - \bar{r}_D$：

| 场景 | 判定条件 | 优势调整 | 解决的问题 |
|---|---|---|---|
| **难题（工具真有效）** | $\Delta > 0$ | 「有效调工具且高于组均值」的轨迹额外加成 **`+0.5 · Δ`** | 治好 **工具坍缩** |
| **简单题（直答即可）** | $\Delta \le 0$ | 直答轨迹 **`+0.15`**，多余的工具轨迹 **`-0.15`**（零均值） | 治好 **工具滥用** |
| **无效调工具** | `tool_total_calls > 0` 且 `tool_valid == 0` | 无论最终蒙对与否，一律惩罚 **`-0.1`** | 治好 **胡编柱子名 / 空操作** |

---

## 2. 环境安装

> 显存参考：单机 4 × A100/H100（80G）可跑 `Qwen2.5-VL-3B-Instruct`（`NGPUS_PER_NODE=4`，FSDP2 + vLLM + 冻结视觉塔）。

```bash
git clone https://github.com/eelops/verl.git
cd verl
git checkout feat/vistool-rl

# 方式 A：uv（推荐，Linux + Python 3.12，详见 docs/start/install.rst）
uv sync --frozen --extra vllm --extra fsdp

# 方式 B：pip（自定义环境）
pip install -e ".[vllm,fsdp]"
```

---

## 3. Qwen2.5-VL 模型下载

默认基座模型为 **[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)**（bf16 权重约 **7.5 GB**）；如果显存充足，也可以无缝切换到 `Qwen/Qwen2.5-VL-7B-Instruct`（约 **16.6 GB**）。

> 说明：如果不提前下载，直接跑训练脚本时也会自动从 Hugging Face 拉取到默认缓存目录；但为了**断点续传、离线复用与国内服务器加速**，强烈建议先下载到本地目录 `~/models/Qwen2.5-VL-3B-Instruct`。

### 方式 A：Hugging Face 官方 CLI（海外节点 / 有代理推荐）

```bash
pip install -U "huggingface_hub[cli]"
mkdir -p ~/models

# 下载 Qwen2.5-VL-3B-Instruct（约 7.5 GB）
hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir ~/models/Qwen2.5-VL-3B-Instruct

# （旧版 huggingface_hub 若没有 hf 命令，改用：）
# huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct
```

### 方式 B：HF-Mirror 国内镜像（国内云 GPU 推荐）

```bash
pip install -U "huggingface_hub[cli]"
mkdir -p ~/models

export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir ~/models/Qwen2.5-VL-3B-Instruct
```

### 方式 C：ModelScope 魔搭社区（国内高速直连，无需代理）

```bash
pip install -U modelscope
mkdir -p ~/models

modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct \
  --local_dir ~/models/Qwen2.5-VL-3B-Instruct
```

### 验证下载完整性与坐标系提示

下载完成后，目录应包含配置、分词器与 safetensors 分片权重：

```text
~/models/Qwen2.5-VL-3B-Instruct/
├── config.json
├── generation_config.json
├── preprocessor_config.json
├── tokenizer.json
├── tokenizer_config.json
├── model.safetensors.index.json
└── model-*.safetensors
```

启动训练时通过 `MODEL_PATH=~/models/Qwen2.5-VL-3B-Instruct` 指向该目录即可。

> **模型版本与 `crop_and_zoom` 坐标系提示**：
> - `Qwen2.5-VL`（3B / 7B）输出的是 `smart_resize` 后输入图的**绝对像素坐标**，已匹配 [chart_vision_tools.yaml](examples/vistool_trainer/configs/chart_vision_tools.yaml) 中的默认配置 `coord_space: pixel`。
> - 若后续切换至 `Qwen2-VL` 或 `Qwen3-VL`，请将该文件中的 `coord_space` 改为 `norm_1000`。

---

## 4. 数据集准备（下载 + 转换）

全部原始图表与 VCoT 标注来自 ReFocus 官方 Hugging Face 数据集 **[ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data)**：

| 文件 | 用途 | 大小 | 下载地址 |
|---|---|---|---|
| `images/ChartQA.zip` | ChartQA 原图 PNG | ~880 MB | `https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true` |
| `train_raw_data/train_chartqa_vcot.zip` | VCoT 标注（`train/val/test.jsonl`，含 `x_values_bbox` / `y_values_bbox`） | ~3.5 MB | `https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true` |

### 4.1 下载原始数据

```bash
mkdir -p ~/data/chartqa && cd ~/data/chartqa

# ① ChartQA 原图（约 880 MB）
wget -c -O ChartQA.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true"
unzip -q ChartQA.zip

# ② VCoT 标注（约 3.5 MB）
wget -c -O train_chartqa_vcot.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true"
```

也可以直接用 `hf download`（国内同样可先设 `export HF_ENDPOINT=https://hf-mirror.com`）：

```bash
hf download ReFocus/ReFocus_Data \
  images/ChartQA.zip train_raw_data/train_chartqa_vcot.zip \
  --repo-type dataset --local-dir ~/data/chartqa
unzip -q ~/data/chartqa/images/ChartQA.zip -d ~/data/chartqa
```

解压后目录结构：

```text
~/data/chartqa/
├── ChartQA.zip
├── train_chartqa_vcot.zip
└── ChartQA/
    └── ChartQA Dataset/
        ├── train/png/*.png
        ├── val/png/*.png
        └── test/png/*.png
```

### 4.2 转换为 verl V1 Parquet

```bash
python3 examples/data_preprocess/chartqa_vcot_multiturn_w_tool.py \
    --input-path ~/data/chartqa/train_chartqa_vcot.zip \
    --image-root ~/data/chartqa \
    --local-save-dir ~/data/chartqa_vcot_multiturn_w_tool
```

输出产物：

```text
~/data/chartqa_vcot_multiturn_w_tool/
├── train.parquet
├── val.parquet
└── test.parquet
```

常用调试参数：`--max-samples 200`（小样本冒烟）、`--dry-run-synthetic`（无原图时合成白图验证链路）、`--splits train val`。详细字段映射与 `orig_size` 仿射换算说明见 [examples/vistool_trainer/README.zh-CN.md](examples/vistool_trainer/README.zh-CN.md#24-原始字段--转换后的字段)。

---

## 5. 训练与四组消融实验

通过环境变量 `ALGO_MODE` 一键切换全部 4 组消融配置（脚本位置：[run_qwen2_5_vl_3b_fsdp.sh](examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh)）：

```bash
# 指定本地下载好的 Qwen 模型与预处理好的数据目录
export MODEL_PATH=~/models/Qwen2.5-VL-3B-Instruct
export DATA_DIR=~/data/chartqa_vcot_multiturn_w_tool
export NGPUS_PER_NODE=4

# G1：单轮直答基线（DAPO）
ALGO_MODE=g1_single_dapo     bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh

# G2：多轮视觉工具 + DAPO
ALGO_MODE=g2_vistool_dapo    bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh

# G3：多轮视觉工具 + GAPO（去除组内 std 难度偏置）
ALGO_MODE=g3_vistool_gapo    bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh

# G4：多轮视觉工具 + MR.DAPO（工具必要性信用分配，主力配置）
ALGO_MODE=g4_vistool_mr_dapo bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
```

| `ALGO_MODE` | 多轮视觉工具 | 优势函数 | 核心验证目标 |
|---|---|---|---|
| `g1_single_dapo` | 关闭 | `grpo` + DAPO | 单轮直答基线 |
| `g2_vistool_dapo` | 开启 | `grpo` + DAPO | 引入多轮视觉工具带来的收益 |
| `g3_vistool_gapo` | 开启 | `gapo` + DAPO | 去除单组标准差难度偏置的收益 |
| `g4_vistool_mr_dapo` | 开启 | `mr_dapo` + DAPO | 组内工具必要性信用分配 + 防滥用（主力） |

> 默认核心配方：`FSDP2` + `freeze_vision_tower=True` + 去 RefPolicy（`use_kl_in_reward=False`, `use_kl_loss=False`）+ `Clip-Higher (0.2 / 0.28)` + 全局 `token-mean` + `filter_groups.metric=acc` + `overlong_buffer (len=512)` + `Padding-Free` + `vLLM (n=5, max_assistant_turns=2)`。

---

## 6. 评测与反事实安慰剂验证

### 6.1 常规评测

训练脚本默认 `TOTAL_EPOCHS=5`、`TEST_FREQ=5`（每 5 个训练 step 在 `val.parquet` 上按 ChartQA 5% Relaxed Accuracy 评测一次）、`SAVE_FREQ=20`。

### 6.2 反事实视觉扰动评测（Placebo Test）

用于证明多轮涨点真正来自「模型看懂了高亮/裁剪后的新图像」，而非多输出了一轮思考文字。**训练完成后无需重训**，仅修改 [chart_vision_tools.yaml](examples/vistool_trainer/configs/chart_vision_tools.yaml) 中的 `perturbation` 字段并重跑评测：

| `perturbation` | 工具实际返回 | 预期验证结论 |
|---|---|---|
| `none`（默认） | 正常返回涂红 / 裁剪后的新图 | 正常准确率（基准） |
| `raw_copy` | 文本照常返回成功，但图片偷偷换回**未编辑原图** | 准确率显著回落 → 涨点来自视觉像素增益而非多轮文本 |
| `random_box` | 文本照常返回成功，但图片故意高亮**无关区域** | 准确率低于基线 → 铁证模型第二轮确实依赖高亮区域读数 |

> ⚠️ `perturbation` 在**训练阶段必须保持 `none`**，仅在评测验证阶段开启。

---

## 7. 本地 CPU 单元测试

无需 GPU，本地可直接验证全部 4 个 PR 的核心逻辑与官方 DAPO 回归测试（共 25 项单测）：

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

## 8. 实验结果（TODO）

> 以下表格为实验结果占位，待 GPU 集群训练完成后补充实测数据与训练曲线。

### 8.1 主结果：ChartQA `test.parquet`（Relaxed Accuracy, %）

| 配置 | Acc (%) | 平均轮数 | 工具调用率 (%) | 无效调用率 (%) |
|---|---|---|---|---|
| `Qwen2.5-VL-3B-Instruct` (Zero-shot) | TODO | 1.00 | 0.0 | — |
| `g1_single_dapo` | TODO | 1.00 | 0.0 | — |
| `g2_vistool_dapo` | TODO | TODO | TODO | TODO |
| `g3_vistool_gapo` | TODO | TODO | TODO | TODO |
| **`g4_vistool_mr_dapo` (Ours)** | **TODO** | **TODO** | **TODO** | **TODO** |

### 8.2 反事实安慰剂评测（基于 `g4_vistool_mr_dapo` 权重）

| `perturbation` | Acc (%) | $\Delta$ vs `none` |
|---|---|---|
| `none` | TODO | — |
| `raw_copy` | TODO | TODO |
| `random_box` | TODO | TODO |

### 8.3 系统效率对比（`freeze_vision_tower`）

| 指标 | `freeze_vision_tower=True` | `freeze_vision_tower=False` |
|---|---|---|
| 单卡峰值显存 (GB) | TODO | TODO |
| 单 Step 耗时 (s) | TODO | TODO |

### 8.4 实验补全清单

- [ ] 4 组消融实验在 ChartQA `test.parquet` 上的 Relaxed Accuracy
- [ ] `none` / `raw_copy` / `random_box` 反事实评测对比
- [ ] 工具调用行为统计（平均轮数 / 调用率 / 无效调用拦截率）
- [ ] `freeze_vision_tower` 开关前后的显存与吞吐实测
- [ ] W&B 训练曲线截图（Reward / Acc / Response Length / Tool Valid Ratio）
- [ ] 补充消融：关闭 `filter_groups`、对比连续相似度奖励 vs 5% 二值 RLVR

---

## 9. 四阶段工程改动清单

本项目以 4 个原子 PR 增量合入 `feat/vistool-rl` 分支，全部通过 `ruff`、`check_import_boundaries`、`check_license`、`check_docstrings` 及 25 项 CPU 单测：

| PR | Commit | 核心文件 | 解决的问题与机制 |
|---|---|---|---|
| **PR #1** | `a6322ee8` | [engine.py](verl/workers/config/engine.py), [engine_workers.py](verl/workers/engine_workers.py), [transformer_impl.py](verl/workers/engine/fsdp/transformer_impl.py), [trainer_utils.py](verl/trainer/ppo/trainer_utils.py) | 贯通 FSDP2 `freeze_vision_tower`（模块冻结 + 优化器过滤）；`inspect.signature` 按需透传 `non_tensor_batch` 给自定义优势函数 |
| **PR #2** | `cab7c79c` | [chart_vision_tool.py](verl/experimental/agent_loop/tools/chart_vision_tool.py), [chart_vision_tools.yaml](examples/vistool_trainer/configs/chart_vision_tools.yaml) | 实现 `focus_chart_region`（`smart_resize` 仿射换算）与无标注 `crop_and_zoom`；像素差分防空操作；反事实 `perturbation` 开关 |
| **PR #3** | `c6123138` | [chartqa_vcot.py](verl/experimental/reward_loop/reward_score/chartqa_vcot.py), [dapo.py](verl/experimental/reward_loop/reward_manager/dapo.py) | 5% Relaxed Accuracy 二值判分 + 严格个数与一对一二分匹配防刷分；`DAPORewardManager` 浅拷贝透传 `tool_extra_fields` / `num_turns` |
| **PR #4** | `706e71dc` | [vistool_algos.py](verl/trainer/ppo/vistool_algos.py), [core_algos.py](verl/trainer/ppo/core_algos.py), [chartqa_vcot_multiturn_w_tool.py](examples/data_preprocess/chartqa_vcot_multiturn_w_tool.py), [run_qwen2_5_vl_3b_fsdp.sh](examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh) | 注册 `gapo` / `mr_dapo` 优势函数（带 `response_mask` 掩码）；ChartQA-VCoT 数据转换脚本；4 组消融一键训练脚本 |

更详细的原理拆解（两步冻结原理、为什么乘 `response_mask`、原始/转换数据字段对照等）见 [examples/vistool_trainer/README.zh-CN.md](examples/vistool_trainer/README.zh-CN.md)。

---

## 10. 引用与致谢

本项目构建于开源 RLHF 框架 **[verl (HybridFlow)](https://github.com/verl-project/verl)**（原仓库文档保留在 [README_verl.md](README_verl.md)），视觉编辑工具思路与 ChartQA-VCoT 数据集参考 **[ReFocus (ICML 2025)](https://arxiv.org/abs/2501.05452)**。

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
