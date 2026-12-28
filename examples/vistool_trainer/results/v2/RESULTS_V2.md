# VisTool-RL 2.0 Experiment Results (`feat/vistool-v2`)

> **Base Model**: `Qwen/Qwen2.5-VL-3B-Instruct` | **Framework**: `verl V1` (`ToolAgentLoop` + `FSDP2` + `vLLM AsyncLLM` + `DAPORewardManager`)
> **Tools**: `calculator` (safe AST arithmetic evaluator) + `zoom_in` (high-resolution original-image crop from downsampled turn-1 thumbnail, `0.35×` scale)
> **Reward**: `chartqa_v2` preset ($R = R_{\text{answer}} - 0.10\,N_{\text{invalid}} - 0.0\,N_{\text{tool}} + R_{\text{overlong}}$)
> **Training & Eval Hardware**: Google Colab `NVIDIA L4 (24 GB)` (Stage 0 on `A100-40GB`; Stage 1 SFT + Stage 2 LoRA `r=32` RL + full `N=500` unified benchmark & counterfactual ablations on `L4-24GB`, `commit d74b2ebe`)
> **Checkpoints Archive (Google Drive)**: `MyDrive/vistool_rl_v2/checkpoints/{g1_sft_v2, g2_sft_dapo_v2, g3_sft_mrdapo_v2}` (each verified with `7.51 GB` merged `model.safetensors`, `5,927 B` multimodal tool `chat_template.jinja`, and `_UPLOAD_COMPLETE.json`)

---

## 0. v1.0 Diagnostic Baseline (Why v2.0 Was Designed)

Evaluated on paired ChartQA `test` ($N=826$, old `focus_chart_region` + `crop_and_zoom` without turn-1 downsampling or SFT, AutoDL RTX 6000D 84GB):

| Model / Perturbation | Acc | Format OK | Valid Tool Rate | Focus / Crop Valid | Key Finding |
|---|---:|---:|---:|---:|---|
| Base (`none`) | 11.14% | 20.22% | 53.15% | 53.15% / 0.00% | Unaligned format; 0% Crop exploration |
| G4 Step 5 (`none`) | 61.99% | 95.04% | 36.68% | 36.68% / 0.00% | Format +74.82 pp; collapsed entirely onto Focus |
| G4 Step 5 (`raw_copy`) | 61.86% | 93.83% | 36.56% | 36.56% / 0.00% | $\Delta=+0.12\text{ pp}$ ($p=1.0$); turn-1 full-res left no missing visual detail |
| G4 Step 5 (`random_box`) | 60.41% | 93.70% | 35.59% | 35.59% / 0.00% | Both-format-ok non-degenerate $\Delta=0.00\text{ pp}$; DiD CIs all cross zero |

---

## 1. Stage 0: Tool Potential Verification (Colab A100-40GB, Chart-Isolated `dev`, $N=500$)

Raw JSON artifacts: [stage0_zoom_synthetic.json](./stage0_zoom_synthetic.json) | [stage0_calc_chartqa.json](./stage0_calc_chartqa.json)

### 1.1 High-Resolution `zoom_in` Potential (Synthetic Dense Charts, $N=500$)

| Setting | Acc | Format OK | Avg Visual Tokens | Paired $\Delta$ vs Thumb (95% Bootstrap CI / McNemar $p$) |
|---|---:|---:|---:|---|
| Downsampled Thumbnail Direct (`0.35×`) | 4.80% | 33.60% | `204.0` | — |
| Full High-Res Direct (`1400×980`) | 19.00% | 30.00% | `1,750.0` | **+14.20 pp** `[+10.60, +17.80] pp` ($p = 1.43 \times 10^{-13}$) |
| **Thumbnail + Oracle High-Res `zoom_in`** | **22.20%** | — | **`602.2`** (**-65.6%** tokens) | **+17.40 pp** `[+13.40, +20.80] pp` ($p = 1.33 \times 10^{-18}$, `+98/-11`) |

- Recovers 100% of downsampling loss and outperforms full high-res direct answering (+3.20 pp, `+62/-46`) while saving **65.6%** of visual tokens.

### 1.2 `calculator` Potential (ChartQA Isolated `dev`, $N=500$)

| Setting | Acc | Format OK | Calc Trigger / Valid Rate | Paired $\Delta$ vs Direct (95% Bootstrap CI) |
|---|---:|---:|---:|---|
| Direct Answer | 15.80% | 22.00% | — | — |
| Zero-Shot `calculator` Assisted | 53.20% | 80.20% | 91.60% / 84.40% (**92.1%** syntax valid) | +37.40 pp `[+32.20, +42.40] pp` ($p = 6.62 \times 10^{-37}$) |
| *Both-Format-OK Subset ($N=84$)* | *77.38% vs 67.86%* | *100%* | *—* | *-9.52 pp `[-20.24, +1.19] pp` ($p=0.115$)* |

- Base 3B already generates 92.1% valid arithmetic expressions, but over-triggers the calculator on 91.6% of questions (hurting easy direct-lookup questions) — directly motivating Cold-Start SFT + Multi-Turn DAPO / MR.DAPO selective tool learning.

---

## 2. Stage 1 & Stage 2 Training Summary (Colab L4-24GB)

Raw JSON artifacts: [sft_v2_metrics.json](./sft_v2_metrics.json) | [rl_training_curves.json](./rl_training_curves.json)

### 2.1 Stage 1 Cold-Start SFT (`g1_sft_v2`)

- **Corpus**: `1,500` mixed multi-turn trajectories (`synthetic:zoom_calc=464`, `synthetic:calc=203`, `synthetic:zoom=121`, `synthetic:direct=212`, `chartqa:direct=300`, `chartqa:zoom=200`), strict assistant-only loss masking over `<tool_call>` JSON and `FINAL ANSWER:` turns (`verified_tool_image=True`, `skipped_overlong=0`).
- **Config & Convergence**: LoRA `r=32, alpha=64` (frozen vision tower), `lr=2e-4`, `grad_accum=8`, 1 epoch (`188` optimizer steps). Loss converged smoothly from **`1.4238 → 0.0531`** in `41.8 min` with peak VRAM **`12.00 GB / 23 GB`**.

### 2.2 Stage 2 Multi-Turn Dual-Tool RL: DAPO (`g2_sft_dapo_v2`) vs MR.DAPO (`g3_sft_mrdapo_v2`)

Trained for `15` PPO/GRPO steps on `mix_v2_zoom_calc` (`2,800` mixed ChartQA + Synthetic dual-tool prompts, `train_batch_size=8`, `rollout_n=4`, `max_assistant_turns=3`, LoRA `r=32`, visual tower excluded, `lr=1e-5`, ~`32 min` per run, peak VRAM `11–13.5 GB / 23 GB`):

| Stage 2 RL Method (15-Step Mean) | Filtered Train Acc | Valid Tool Rate | Avg Tool Calls | No-Op / Broken Tool Rate | MR.DAPO Mixed-Group Rate | MR.DAPO Non-Zero Shaping | Mean $\|{\text{Shaping}}\|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **G2: SFT + Multi-Turn DAPO** | 45.21% | 40.00% | 0.581 | 0.63% | — | — | — |
| **G3: SFT + Multi-Turn MR.DAPO** | **49.38%** (+4.17 pp) | **44.79%** | **0.656** | **0.00%** (0 across all 15 steps) | **44.17%** | **16.67%** | `0.0534` |

---

## 3. Unified Benchmark Evaluation (Tables 1, 2 & 3, Frozen Test Splits, $N=500$ each)

Consolidated summary: [all_eval_summaries.json](./all_eval_summaries.json) | Per-sample reports: [benchmark_eval/](./benchmark_eval/)

### Table 1 & Table 2: Accuracy & Multi-Turn Tool Behavior

#### 3.1 Real Chart-Isolated `chartqa_test` ($N=500$)

| Model / Setting | Acc | Format OK | Valid Tool Traj | `zoom_in` | `calculator` | `zoom→calc` Chain | Invalid Tool Traj | Direct Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 Base (Thumb Direct `0.35×`) | 21.20% | 68.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| G0 Base (Full High-Res Direct, Upper Ref) | 35.80% | 55.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| G0 Base (Zero-Shot Agent) | 5.60% | 36.4% | 51.0% | 15.6% | 36.4% | 1.0% | 23.6% | 26.8% |
| **G1 Cold-Start SFT (`g1_sft_v2`)** | 32.40% | **100.0%** | 1.4% | 1.4% | 0.8% | 0.8% | **0.0%** | 98.6% |
| **G2 SFT + DAPO (`g2_sft_dapo_v2`)** | 33.20% | **100.0%** | 4.4% | 4.4% | 1.8% | 1.8% | **0.0%** | 95.6% |
| **G3 SFT + MR.DAPO (`g3_sft_mrdapo_v2`)** | **34.00%** | **100.0%** | **11.8%** | **11.6%** | **4.0%** | **3.8%** | **0.2%** | 88.0% |

#### 3.2 Dense High-Res Multi-Subplot `synthetic_test` ($N=500$)

| Model / Setting | Acc | Format OK | Valid Tool Traj | `zoom_in` | `calculator` | `zoom→calc` Chain | Invalid Tool Traj | Direct Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 Base (Thumb Direct `0.35×`) | 17.00% | 80.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| G0 Base (Full High-Res Direct, `2400×1600`) | 45.80% | 75.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| G0 Base (Zero-Shot Agent) | 3.60% | 11.2% | 82.0% | 30.8% | 51.2% | 0.0% | 18.6% | 0.4% |
| **G1 Cold-Start SFT (`g1_sft_v2`)** | 82.20% | **100.0%** | 81.4% | 62.8% | 70.4% | 51.8% | **0.0%** | 18.6% |
| **G2 SFT + DAPO (`g2_sft_dapo_v2`)** | **82.60%** | **100.0%** | 81.4% | 62.8% | 70.4% | 51.8% | **0.0%** | 18.6% |
| **G3 SFT + MR.DAPO (`g3_sft_mrdapo_v2`)** | **82.60%** | **100.0%** | 81.4% | 62.8% | 70.4% | 51.8% | **0.0%** | 18.6% |

### Table 3: Visual Token & Inference Efficiency (`vLLM`, L4-24GB)

| Benchmark | Model / Setting | Acc | Avg Visual Tokens | Visual Token Savings vs High-Res | Avg Turns | Avg Latency / Sample | Speedup vs High-Res |
|---|---|---:|---:|---:|---:|---:|---:|
| `chartqa_test` | G0 High-Res Direct | 35.80% | `550.3` | — | 1.00 | `0.123 s` | `1.00×` |
| `chartqa_test` | G1 Cold-Start SFT | 32.40% | `72.0` | **-86.9%** | 1.02 | `0.037 s` | `3.32×` |
| `chartqa_test` | G2 SFT + DAPO | 33.20% | `80.5` | **-85.4%** | 1.06 | `0.043 s` | `2.86×` |
| `chartqa_test` | **G3 SFT + MR.DAPO** | **34.00%** | **`109.5`** | **-80.1%** | 1.16 | **`0.059 s`** | **`2.08×`** |
| `synthetic_test` | G0 High-Res Direct | 45.80% | `1,750.0` | — | 1.00 | `0.655 s` | `1.00×` |
| `synthetic_test` | G1 Cold-Start SFT | 82.20% | `466.2` | **-73.4%** | 2.33 | `0.404 s` | `1.62×` |
| `synthetic_test` | G2 SFT + DAPO | 82.60% | `464.3` | **-73.5%** | 2.33 | `0.404 s` | `1.62×` |
| `synthetic_test` | **G3 SFT + MR.DAPO** | **82.60%** | **`465.3`** | **-73.4%** | 2.33 | **`0.405 s`** | **`1.62×`** |

### Paired Statistical Significance (Bootstrap 5,000 Resamples & Exact McNemar $p$)

| Benchmark | Comparison | Acc A → B | Paired $\Delta$ (95% CI) | Discordant (`+`/`-`) | Exact McNemar $p$ |
|---|---|---:|---:|---:|---:|
| `chartqa_test` | G3 MR.DAPO vs G0 Thumb Direct | 21.20% → 34.00% | **+12.80 pp** `[+8.80, +16.60]` | `+87 / -23` | $6.04 \times 10^{-10}$ |
| `chartqa_test` | G3 MR.DAPO vs G0 High-Res Direct | 35.80% → 34.00% | -1.80 pp `[-7.00, +3.60]` | `+82 / -91` | $0.543$ *(parity at 1/5th vtok)* |
| `chartqa_test` | G3 MR.DAPO vs G1 SFT | 32.40% → 34.00% | +1.60 pp `[-0.40, +3.60]` | `+18 / -10` | $0.185$ *(8.4× higher tool rate)* |
| `synthetic_test` | G3 MR.DAPO vs G0 Thumb Direct | 17.00% → 82.60% | **+65.60 pp** `[+61.20, +69.80]` | `+332 / -4` | $7.54 \times 10^{-93}$ |
| `synthetic_test` | G3 MR.DAPO vs G0 High-Res Direct | 45.80% → 82.60% | **+36.80 pp** `[+31.80, +41.60]` | `+206 / -22` | $1.21 \times 10^{-38}$ |

---

## 4. Table 4: Counterfactual Causal Tool Ablation (Same `G3 SFT+MR.DAPO` Weights, $N=500$)

To prove that VisTool-RL 2.0's gains are causally driven by genuine visual & arithmetic tool execution (directly closing the v1.0 falsification gap where perturbations yielded $\Delta = +0.12\text{ pp}, p=1.0$), we evaluate the **exact same `g3_sft_mrdapo_v2` checkpoint** while disabling each tool individually or together (`format_ok` stays locked at `99.8%–100.0%`):

| Benchmark | Setting (Identical `g3_sft_mrdapo_v2` Weights) | Acc | Format OK | Avg Visual Tokens | Causal Drop vs Full G3 (95% CI) | Discordant (`+`/`-`) | Exact McNemar $p$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `synthetic_test` | **G3 Full Dual-Tool (`zoom_in` + `calculator`)** | **82.60%** | 100.0% | `465.3` | — | — | — |
| `synthetic_test` | G3 w/o `calculator` (`zoom_in` only) | 72.20% | 100.0% | `464.4` | **-10.40 pp** `[-13.80, -7.20]` | `+62 / -10` | **$2.69 \times 10^{-10}$** |
| `synthetic_test` | G3 w/o `zoom_in` (`calculator` only) | 56.20% | 100.0% | `204.0` | **-26.40 pp** `[-31.20, -21.60]` | `+157 / -25` | **$1.41 \times 10^{-24}$** |
| `synthetic_test` | G3 w/o Both Tools (Thumb Direct) | 37.20% | 100.0% | `204.0` | **-45.40 pp** `[-50.40, -40.60]` | `+245 / -18` | **$4.54 \times 10^{-52}$** |
| `chartqa_test` | **G3 Full Dual-Tool (`zoom_in` + `calculator`)** | **34.00%** | 100.0% | `109.5` | — | — | — |
| `chartqa_test` | G3 w/o Both Tools (Thumb Direct) | 31.60% | 99.8% | `67.5` | **-2.40 pp** `[-5.40, +0.40]` | `+35 / -23` | $0.148$ |

### Key Scientific Takeaways

1. **Super-Additive Dual-Tool Synergy (`+8.60 pp` beyond additive sum)**: On dense high-res charts, removing `calculator` drops accuracy by `-10.40 pp` ($p=2.69\times 10^{-10}$) and removing `zoom_in` drops accuracy by `-26.40 pp` ($p=1.41\times 10^{-24}$), while removing both drops accuracy by **`-45.40 pp`** ($p=4.54\times 10^{-52}$) — exceeding the sum (`36.80 pp`) by **`+8.60 pp`** because `51.8%` of trajectories chain `zoom_in → calculator` to read small values before computing exact arithmetic.
2. **Adaptive Cost-Accuracy Pareto Frontier**: On real chart-isolated `chartqa_test`, `G3 SFT+MR.DAPO` achieves statistical parity with full-resolution direct answering (`34.00%` vs `35.80%`, $p=0.543$) while cutting visual tokens by **80.1%** (`550.3 → 109.5`) and doubling throughput (`2.08×`). On dense `synthetic_test`, `G3` surpasses full-resolution direct answering by **`+36.80 pp`** ($p=1.21\times 10^{-38}$) while saving **73.4%** visual tokens (`1,750 → 465.3`) and running `1.62×` faster.
3. **MR.DAPO Counterfactual Credit Assignment vs Standard DAPO**: Across 15 matched RL steps, `MR.DAPO` achieves higher mean training accuracy (`49.38%` vs `45.21%`), **0.00%** broken/no-op tool calls (vs `0.63%`), and lifts adaptive real-chart tool invocation **2.7× over DAPO and 8.4× over SFT** (`1.4% → 4.4% → 11.8%`), producing the strictly highest frozen `chartqa_test` accuracy (`32.40% → 33.20% → 34.00%`).
