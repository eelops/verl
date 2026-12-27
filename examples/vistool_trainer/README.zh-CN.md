# VisTool-RL：多轮「看图工具」强化学习（ChartQA / verl V1）

> **Think with Images**：让 Qwen2.5-VL 在答题前**先调用视觉工具改图**（把某根柱子标红 / 把一块区域剪下来放大），再看着**改完的新图**回答。

[![Model](https://img.shields.io/badge/Model-Qwen2.5--VL--3B--Instruct-yellow)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
[![Dataset](https://img.shields.io/badge/Dataset-ReFocus%2FReFocus__Data-blue)](https://huggingface.co/datasets/ReFocus/ReFocus_Data)
[![Paper](https://img.shields.io/badge/Paper-ReFocus%20(ICML%202025)-red)](https://arxiv.org/abs/2501.05452)
[![Code](https://img.shields.io/badge/Code-ReFocus__Code-black)](https://github.com/zeyofu/ReFocus_Code)

英文版：[README.md](./README.md)

---

## 目录

1. [环境安装](#1-环境安装)
2. [数据准备（下载 + 转换）](#2-数据准备下载--转换)
3. [训练](#3-训练)
4. [评测](#4-评测)
5. [本地 CPU 单测](#5-本地-cpu-单测)
6. [结果（待补）](#6-结果待补)
7. [项目改了什么](#7-项目改了什么4-个-pr)
8. [一条样本的完整流程](#8-一条样本的完整流程)
9. [为什么优势要乘 response_mask](#9-为什么优势要乘-response_mask)
10. [文件结构](#10-文件结构)

---

## 1. 环境安装

本项目基于 **verl V1**（`ToolAgentLoop` + `ContinuousTokenBuilder` + `FSDP2` + `vLLM AsyncLLM` + `DAPORewardManager`）。

```bash
git clone https://github.com/eelops/verl.git
cd verl
git checkout feat/vistool-rl        # 4 个 PR 已全部合入这个分支

# 方式 A：uv（推荐，Linux + Python 3.12，见 verl 官方 docs/start/install.rst）
uv sync --frozen --extra vllm --extra fsdp

# 方式 B：pip（自己管环境）
pip install -e ".[vllm,fsdp]"
```

> 显存参考：1 节点 4 卡 A100/H100 可跑 Qwen2.5-VL-3B（`NGPUS_PER_NODE=4`，FSDP2 + vLLM）。

---

## 2. 数据准备（下载 + 转换）

我们用到的数据**全部来自 ReFocus 官方 HF 仓库**（[ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data)）：

| 文件 | 用途 | 大小 | 下载地址 |
|---|---|---|---|
| `images/ChartQA.zip` | ChartQA 原图 | ~880 MB | `https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true` |
| `train_raw_data/train_chartqa_vcot.zip` | VCoT 标注（`train/val/test.jsonl`，含 `x_values_bbox` / `y_values_bbox`） | ~3.5 MB | `https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true` |

### 2.1 下载

```bash
mkdir -p ~/data/chartqa && cd ~/data/chartqa

# ① ChartQA 原图（约 880MB）
wget -c -O ChartQA.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true"
unzip -q ChartQA.zip

# ② VCoT 标注（约 3.5MB，解压后是 chartqa_vcot/{train,val,test}.jsonl）
wget -c -O train_chartqa_vcot.zip \
  "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true"
```

也可以用 HF CLI：

```bash
pip install -U "huggingface_hub[cli]"
hf download ReFocus/ReFocus_Data \
  images/ChartQA.zip train_raw_data/train_chartqa_vcot.zip \
  --repo-type dataset --local-dir ~/data/chartqa
```

解压后的目录应该长这样：

```
~/data/chartqa/
├── ChartQA.zip
├── train_chartqa_vcot.zip
└── ChartQA/
    └── ChartQA Dataset/
        ├── train/png/*.png
        ├── val/png/*.png
        └── test/png/*.png
```

### 2.2 Qwen2.5-VL 模型下载

默认基座模型为 **[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)**（bf16 权重约 **7.5 GB**；显存充足时也可换 `Qwen/Qwen2.5-VL-7B-Instruct`）。不提前下也会在训练时自动拉取，但建议先下载到本地目录 `~/models/Qwen2.5-VL-3B-Instruct` 方便断点续传和复用：

```bash
# 方式 A：Hugging Face 官方 CLI（海外 / 有代理推荐）
pip install -U "huggingface_hub[cli]"
mkdir -p ~/models
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct
# （旧版 huggingface_hub 改用：huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct）

# 方式 B：HF-Mirror 国内镜像（国内云 GPU 推荐）
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct

# 方式 C：ModelScope 魔搭社区（国内高速直连）
pip install -U modelscope
modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct --local_dir ~/models/Qwen2.5-VL-3B-Instruct
```

下载完成后检查目录（应含 `config.json`、`preprocessor_config.json`、`tokenizer.json`、`model-*.safetensors`），训练时传 `MODEL_PATH=~/models/Qwen2.5-VL-3B-Instruct` 即可。

> 若后续换用 `Qwen2-VL` / `Qwen3-VL`，记得把 `examples/vistool_trainer/configs/chart_vision_tools.yaml` 里 `crop_and_zoom` 的 `coord_space` 从 `pixel` 改为 `norm_1000`。

### 2.3 转换成 verl V1 Parquet

```bash
python3 examples/data_preprocess/chartqa_vcot_multiturn_w_tool.py \
    --input-path ~/data/chartqa/train_chartqa_vcot.zip \
    --image-root ~/data/chartqa \
    --local-save-dir ~/data/chartqa_vcot_multiturn_w_tool
```

产物：

```
~/data/chartqa_vcot_multiturn_w_tool/
├── train.parquet
├── val.parquet
└── test.parquet
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--max-samples 200` | 只取每个 split 前 200 条，快速试跑 |
| `--dry-run-synthetic` | 没有图片时用 800×660 白图占位，只验证流程 |
| `--splits train val` | 只导出指定 split |

### 2.4 原始字段 → 转换后的字段

原始一行（`train.jsonl`）：

```json
{
  "id": "...", "question": "How many championships did Ferrari win?", "answer": "16",
  "image": "ChartQA/ChartQA Dataset/test/png/xxx.png",
  "x_values": ["Ferrari", "Williams"], "y_values": [],
  "x_values_bbox": [{"x1": 5, "y1": 38, "x2": 795, "y2": 72}, ...], "y_values_bbox": []
}
```

转换后一行（verl V1 `ToolAgentLoop` 需要的格式）：

```json
{
  "data_source": "chartqa_vcot",
  "agent_name": "tool_agent",
  "prompt": [
    {"role": "system", "content": "... call `focus_chart_region` ... end with `FINAL ANSWER: <answer>. TERMINATE` ..."},
    {"role": "user",   "content": "<image>\nQuestion: How many championships did Ferrari win?\nAvailable x-axis labels: ['Ferrari', 'Williams']"}
  ],
  "images": [{"bytes": "<PNG 二进制>"}],
  "reward_model": {"style": "rule", "ground_truth": "16"},
  "extra_info": {
    "need_tools_kwargs": true,
    "tools_kwargs": {
      "focus_chart_region": {
        "create_kwargs": {
          "x_values_bbox": "{\"Ferrari\": {\"x1\": 5, \"y1\": 38, \"x2\": 795, \"y2\": 72}}",
          "y_values_bbox": "{}",
          "orig_size": [800, 660]
        }
      }
    }
  }
}
```

五个关键点：

1. **prompt 里列出可用轴标签**：模型调 `focus_chart_region` 的 `targets` 必须写对名字（旧模板把 x/y 和 column/row 写反了，这里修正）。
2. **`ground_truth` 用 `|||` 分隔多答案**：`["Alice", "Bob"]` → `"Alice|||Bob"`，跟阅卷器约定一致。
3. **必须存 `orig_size`**：图片进 verl 前会被 `qwen_vl_utils.smart_resize` 缩成 28 的倍数（如 `800×660 → 560×448`），但 bbox 还是原图坐标。工具靠 `orig_size` 算缩放比例，否则荧光笔会画到别的行上。
4. **bbox 存成 JSON 字符串**：每张图的柱子/坐标轴标签名各不相同，空轴还会出现 `{}`；PyArrow 推断 Parquet schema 时会报 `Cannot write struct type 'x_values_bbox' with no child field`。改为 JSON 字符串后该列类型统一为 `string`，`ChartFocusTool.create()` 会自动 `json.loads`（同时兼容直接传 dict）。`crop_and_zoom` 不需要任何 create 参数，直接不写进 `tools_kwargs`（空 struct 同样会触发 Arrow 报错）。
5. **`need_tools_kwargs: true`**：告诉 `ToolAgentLoop` 在 `create()` 阶段把这些 kwargs 交给工具。

---

## 3. 训练

### 3.1 一键训练 + 4 组消融

```bash
ALGO_MODE=g1_single_dapo     bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
ALGO_MODE=g2_vistool_dapo    bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
ALGO_MODE=g3_vistool_gapo    bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
ALGO_MODE=g4_vistool_mr_dapo bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh   # 主力 SOTA
```

> 训练脚本会自动读取 `examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2` 并通过 Hydra 单引号转义注入 `actor_rollout_ref.model.custom_chat_template`，让 Qwen2.5-VL 的 prompt 真正包含 `<tools>` 工具声明与 `<tool_call>` 格式说明。

| `ALGO_MODE` | 多轮工具 | 优势函数 | 作用 |
|---|---|---|---|
| `g1_single_dapo` | 关 | `grpo` + DAPO | 单轮直答基线 |
| `g2_vistool_dapo` | 开 | `grpo` + DAPO | 多轮视觉工具 DAPO |
| `g3_vistool_gapo` | 开 | `gapo` | 去掉难度偏置 |
| `g4_vistool_mr_dapo` | 开 | `mr_dapo` | 工具必要性信用分配（主力） |

### 3.2 常用环境变量

```bash
MODEL_PATH=~/models/Qwen2.5-VL-3B-Instruct \
DATA_DIR=~/data/chartqa_vcot_multiturn_w_tool \
NGPUS_PER_NODE=4 \
TRAIN_BATCH_SIZE=128 \
ROLLOUT_N=5 \
FREEZE_VISION_TOWER=True \
ALGO_MODE=g4_vistool_mr_dapo \
bash examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh
```

### 3.3 已经配好的训练配方

| 项 | 值 | 说明 |
|---|---|---|
| 策略 | `fsdp2` | FSDP2 分片训练 |
| 视觉塔 | `freeze_vision_tower=True` | 不算梯度 + 不进 AdamW（PR #1） |
| 参考模型 | 不用 | `use_kl_in_reward=False` / `use_kl_loss=False` |
| Clip-Higher | `clip_ratio_low=0.2`, `clip_ratio_high=0.28` | DAPO 标配 |
| 损失聚合 | `token-mean` | 全局 token 平均，避免长度偏置 |
| 动态采样 | `filter_groups.metric=acc` | 整组同分的数据直接丢掉 |
| 长回复惩罚 | `overlong_buffer` len=512, factor=1.0 | DAPO soft penalty |
| Rollout | `vLLM`, `n=5`, `max_assistant_turns=2` | 两轮：调工具 → 答题 |
| Padding-Free | `use_remove_padding=True` | 变长序列提速 |

---

## 4. 评测

### 4.1 正常评测

`run_qwen2_5_vl_3b_fsdp.sh` 默认 `TOTAL_EPOCHS=5`、`TEST_FREQ=5`（**训练 iteration** 数），每 5 个 step 在 `val.parquet` 上评一次，用的是同一个阅卷器（ChartQA Relaxed Accuracy，5% 容差）。`SAVE_FREQ=20` 控制 checkpoint 保存频率。

### 4.2 反事实评测（证明涨点真来自「看了新图」）

训练完**不重训**，只改 `examples/vistool_trainer/configs/chart_vision_tools.yaml` 里的 `perturbation`：

| 设置 | 工具实际行为 | 预期现象 |
|---|---|---|
| `none` | 正常涂红，返回新图 | 正常准确率 |
| `raw_copy` | 文字照说「成功」，但返回**原图** | 掉点 → 涨点来自高亮像素，不是多说了话 |
| `random_box` | 文字照说「成功」，但涂红**无关的另一根柱子** | 掉更多 → 模型真的在盯着高亮区读数 |

```yaml
# examples/vistool_trainer/configs/chart_vision_tools.yaml
config:
  perturbation: none        # none | raw_copy | random_box
```

> ⚠️ `perturbation` **训练时必须保持 `none`**，只在评测时打开。

---

## 5. 本地 CPU 单测

不需要 GPU：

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

## 6. 结果（待补）

> 下面是待填的实验表，跑完实验后把数字补进来。

### 6.1 主结果：ChartQA `test.parquet`（Relaxed Accuracy, %）

| 配置 | Acc | 平均轮数 | 工具调用率 | 无效调用率 |
|---|---|---|---|---|
| `g1_single_dapo` | TODO | — | — | — |
| `g2_vistool_dapo` | TODO | TODO | TODO | TODO |
| `g3_vistool_gapo` | TODO | TODO | TODO | TODO |
| `g4_vistool_mr_dapo` | TODO | TODO | TODO | TODO |

### 6.2 反事实评测（用 `g4` 训好的模型）

| `perturbation` | Acc | Δ vs `none` |
|---|---|---|
| `none` | TODO | — |
| `raw_copy` | TODO | TODO |
| `random_box` | TODO | TODO |

### 6.3 工程指标

| 项 | 开 | 关 |
|---|---|---|
| `freeze_vision_tower` 峰值显存 | TODO | TODO |
| 单 step 时间 | TODO | TODO |

### 6.4 待办清单

- [ ] 4 组消融在 `test.parquet` 上的准确率
- [ ] 反事实评测三档准确率
- [ ] 工具行为统计（平均轮数 / 调用率 / 无效调用率）
- [ ] `freeze_vision_tower` 前后显存与吞吐对比
- [ ] 训练曲线（reward / acc / response length）
- [ ] 补充消融：去掉 `filter_groups`、改回连续相似度奖励

---

## 7. 项目改了什么（4 个 PR）

| PR | 分支 | 文件 | 解决什么问题 | 关键机制 |
|---|---|---|---|---|
| ① | `fix/fsdp-freeze-vision-tower` | `verl/workers/config/engine.py`<br>`verl/workers/engine_workers.py`<br>`verl/workers/engine/fsdp/transformer_impl.py`<br>`verl/trainer/ppo/trainer_utils.py` | `freeze_vision_tower` 开关在半路断了（没生效）；自定义优势函数拿不到工具调用信息 | 配置 → Worker → FSDP 引擎 → 优化器四级贯通；`requires_grad=False` + 优化器过滤；`inspect.signature` 按需透传 `non_tensor_batch` |
| ② | `feat/chart-vision-tools` | `verl/experimental/agent_loop/tools/chart_vision_tool.py`<br>`examples/vistool_trainer/configs/chart_vision_tools.yaml` | 模型需要一个「改图」的能力 | `focus_chart_region`（荧光笔/红框/涂白）、`crop_and_zoom`（无标注裁剪）；坐标按 `smart_resize` 比例换算；像素差分拦截空操作；`perturbation` 反事实开关 |
| ③ | `feat/chartqa-rlvr-reward` | `verl/experimental/reward_loop/reward_score/chartqa_vcot.py`<br>`verl/experimental/reward_loop/reward_manager/dapo.py` | 旧阅卷器能被 `16\|\|16\|\|16` 刷分；答错还给 0.94 的假高分；`dapo.py` 漏传工具记录 | 先数个数 + 一对一二分图匹配；5% 容差二值（0/1）；取最后一个 `FINAL ANSWER`；`extra_info` 先浅拷贝再合并 `tool_extra_fields` / `num_turns` |
| ④ | `feat/vistool-algos-examples` | `verl/trainer/ppo/vistool_algos.py`<br>`verl/trainer/ppo/core_algos.py`<br>`examples/data_preprocess/chartqa_vcot_multiturn_w_tool.py`<br>`examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh` | 需要多轮工具专用优势函数；需要数据与训练脚本 | 注册 `gapo`（不除组内 std，去难度偏置）和 `mr_dapo`（组内「调工具 vs 直答」反事实对比）；ChartQA-VCoT → verl V1 Parquet；4 组消融一键跑 |

### 7.1 为什么冻结视觉塔要做两件事

- `_build_module` 里把视觉参数 `requires_grad = False` → 反向传播**根本不给它算梯度**，`param.grad` 是 `None`（不是全 0）。
- `_build_optimizer` 里只把 `p.requires_grad` 为真的参数交给 `AdamW` → 省掉它的**一阶 / 二阶动量显存**，也杜绝 `weight_decay` 偷偷衰减冻结权重。

只做第一步的话，视觉权重仍可能被 `weight_decay` 慢慢拉向 0。

### 7.2 为什么优势函数用 `inspect.signature` 透传

verl 里已经有十几个老的优势函数，参数表里没有 `non_tensor_batch`，硬塞进去会直接 `TypeError`。改成**检查函数有没有声明这个形参**：声明了就传，没声明就不传，老函数零影响。

V1 路径中 `_compute_advantage` 会先拉取 `extra_fields` 并把 `reward_extra_info`（`tool_valid` / `tool_total_calls` 等）解包进 `non_tensor_batch`；若 `mr_dapo` 缺少必需字段会直接报错，不再静默退化成 `gapo`。训练日志同时输出 `train/filtered_*` 与 `train/mr_dapo/*`（混合策略组占比、非零 shaping 占比、shaping 绝对值均值等）诊断指标。

### 7.3 `mr_dapo` 的三种情况

把同一道题 `uid` 采出的 5 条轨迹划成三个**互斥**集合：**有效调工具组 T**（`valid=1`）、**直答组 D**（`total_calls=0`）和**无效工具组 N**（`total_calls>0` 且 `valid=0`）。只比较 T 与 D 计算 Δ = 均分(T) − 均分(D)；N 不参与 Δ，只单独施加惩罚：

| 场景 | 判断 | 怎么调优势 | 效果 |
|---|---|---|---|
| 难题 | Δ > 0（工具真有用） | 「调工具且高于组均值」的轨迹 **+0.5·Δ** | 治工具坍缩 |
| 简单题 | Δ ≤ 0（直答就够） | 直答 **+0.15**、多余工具调用 **−0.15**（仅在 T∪D 内零均值，不影响 N） | 治工具滥用 |
| 瞎调工具（N） | `total_calls>0` 且 `valid==0` | 一律 **−0.1**，不进入 D 的直答均值 | 治胡编柱子名 |

---

## 8. 一条样本的完整流程

```
① DataLoader
   └─ 读 parquet：prompt / images / ground_truth / tools_kwargs
        │
        ▼
② Rollout（ToolAgentLoop，每道题采样 n=5 条轨迹）
   ├─ Turn 1：模型看原图 + 问题 → 输出 <tool_call>{"name":"focus_chart_region",...}</tool_call>
   ├─ 工具执行：按 orig_size 缩放坐标 → 涂红 → ToolResponse(image=[新图], text="Focused on ['Ferrari']")
   │           同时在 extra_fields 记账：vistool_total_calls += 1，成功则 vistool_valid_calls += 1
   └─ Turn 2：模型看到「原图 + 新图 + 工具文字」→ 输出 FINAL ANSWER: 16. TERMINATE
   └─ ContinuousTokenBuilder 拼成一条 token 序列：
        response_mask = 1（模型自己吐的 token）
        response_mask = 0（工具观察、插入的图片占位符、padding）
        │
        ▼
③ Reward（DAPORewardManager → chartqa_vcot.compute_score）
   ├─ 取最后一个 FINAL ANSWER，按 || 拆成多项
   ├─ 数个数 + 一对一二分匹配 + 5% 容差二值 → acc ∈ {0, 1}
   └─ 返回 {score, acc, format_reward, tool_valid, tool_valid_calls, tool_total_calls, num_turns}
      （tool_* 来自 dapo.py 合并的 tool_extra_fields）
        │
        ▼
④ Advantage（gapo / mr_dapo，按 uid 分组）
   ├─ gapo：r_i - mean(组内)，不除 std
   ├─ mr_dapo：见 7.3 的三种情况
   └─ 最后 × response_mask
        │
        ▼
⑤ Loss & 更新（FSDP2）
   ├─ DAPO Clip-Higher：clip_ratio_low=0.2 / clip_ratio_high=0.28
   ├─ loss_agg_mode=token-mean
   ├─ 不用 KL（去 RefPolicy 省显存）
   ├─ filter_groups.metric=acc（整组同分直接丢掉）
   └─ freeze_vision_tower=True：视觉塔不算梯度、不进 AdamW
```

---

## 9. 为什么优势要乘 `response_mask`

`advantage` 是**一条轨迹一个标量**（这轮做得比平均好多少），算完后广播到这条轨迹的每个 token 位置：

```python
advantages = adv_scalar.unsqueeze(-1) * response_mask
```

但多轮场景里，`response` 这段张量**不全是模型说的话**：

```
[模型 Turn1 的 <tool_call> ...][工具返回的文字][<|image_pad|>×300][模型 Turn2 的 FINAL ANSWER ...][padding]
 response_mask = 1              response_mask = 0   response_mask = 0        response_mask = 1            = 0
```

工具返回的文字和插入的图片占位符是**环境给的，不是模型生成的**，它们不该带任何梯度信号。所以：

1. **不加 mask**：这些位置也会被填上非零优势值。虽然策略损失里通常还会再乘一次 mask，但 verl 里 `advantages` 同时被当作 `returns` 返回（value 路径、统计量、日志指标都会读它），一旦有非零值混进 padding 或工具观测位，均值、方差、诊断指标都会算错。
2. **加了 mask**：模型自己的 token 拿完整优势，环境给的 token 严格为 `0`，语义上「只有模型做的决策才该被评价」。
3. 和 verl 官方一致——`compute_grpo_outcome_advantage` 最后同样是 `scores.unsqueeze(-1) * response_mask`。

一句话：**优势是对「模型的决策」的评价，`response_mask` 就是「哪些 token 是模型的决策」的名单，两者必须相乘。**

---

## 10. 文件结构

```
verl/
├── verl/
│   ├── workers/
│   │   ├── config/engine.py                       # ① EngineConfig.freeze_vision_tower
│   │   ├── engine_workers.py                      # ① 配置转发
│   │   └── engine/fsdp/transformer_impl.py        # ① 冻结视觉塔 + 优化器过滤
│   ├── trainer/ppo/
│   │   ├── trainer_utils.py                       # ① inspect.signature 透传 non_tensor_batch
│   │   ├── core_algos.py                          # ④ 注册 gapo / mr_dapo
│   │   └── vistool_algos.py                       # ④ 两个优势函数实现
│   ├── experimental/
│   │   ├── agent_loop/tools/chart_vision_tool.py  # ② 两个视觉工具
│   │   └── reward_loop/
│   │       ├── reward_score/chartqa_vcot.py       # ③ 防刷分阅卷器
│   │       └── reward_manager/dapo.py             # ③ 补齐工具元数据透传
├── examples/
│   ├── data_preprocess/chartqa_vcot_multiturn_w_tool.py   # ④ 数据转换
│   └── vistool_trainer/
│       ├── configs/chart_vision_tools.yaml        # ② 工具 schema + perturbation 开关
│       ├── configs/qwen_vl_tool_chat_template.jinja2  # 工具调用 chat 模板（渲染 tools schema）
│       ├── run_qwen2_5_vl_3b_fsdp.sh              # ④ 4 组消融训练脚本
│       ├── README.md
│       └── README.zh-CN.md                        # 本文件
└── tests/                                         # 全部 CPU 可跑
    ├── workers/engine/fsdp/test_freeze_vision_tower_on_cpu.py
    ├── trainer/ppo/test_custom_adv_metadata_on_cpu.py
    ├── experimental/agent_loop/tools/test_chart_vision_tool_on_cpu.py
    ├── experimental/reward_loop/test_chartqa_vcot_reward_on_cpu.py
    ├── experimental/agent_loop/tools/test_vistool_chat_template_on_cpu.py
    └── trainer/ppo/test_vistool_algos_on_cpu.py
```

---

## 引用

本项目的视觉工具与数据来自 ReFocus（ICML 2025）：

```bibtex
@inproceedings{fu2025refocus,
  title     = {ReFocus: Visual Editing as a Chain of Thought for Structured Image Understanding},
  author    = {Fu, Xingyu and Liu, Minqian and Yang, Zhengyuan and Corring, John and Lu, Yijuan
               and Yang, Jianwei and Roth, Dan and Florencio, Dinei and Zhang, Cha},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2501.05452}
}
```

以及 verl：

```bibtex
@article{sheng2024hybridflow,
  title   = {HybridFlow: A Flexible and Efficient RLHF Framework},
  author  = {Sheng, Guangming and Zhang, Chi and Ye, Zilingfeng and Wu, Xibin and Zhang, Wei
             and Zhang, Ru and Peng, Yanghua and Lin, Haibin and Wu, Chuan},
  journal = {arXiv preprint arXiv:2409.19256},
  year    = {2024}
}
```
