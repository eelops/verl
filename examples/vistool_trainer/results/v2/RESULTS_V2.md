# VisTool-RL 2.0 Experiment Results (`feat/vistool-v2`)

> **Model**: `Qwen/Qwen2.5-VL-3B-Instruct` | **Framework**: `verl V1` (`ToolAgentLoop` + `FSDP2` + `vLLM AsyncLLM` + `DAPORewardManager`)
> **Tools**: `calculator` (safe AST arithmetic evaluator) + `zoom_in` (high-resolution original-image crop from downsampled turn-1 thumbnail)
> **Reward**: `chartqa_v2` preset ($R = R_{\text{answer}} - 0.10 N_{\text{invalid}} - 0.0 N_{\text{tool}} + R_{\text{overlong}}$)

---

## 0. v1.0 Diagnostic Baseline (Why v2.0 Was Designed)

Evaluated on paired ChartQA `test` ($N=826$, old `focus_chart_region` + `crop_and_zoom` without turn-1 downsampling or SFT, AutoDL RTX 6000D 84GB):

| Model / Perturbation | Acc | Format OK | Valid Tool Rate | Focus / Crop Valid | Key Finding |
|---|---:|---:|---:|---:|---|
| Base (`none`) | 11.14% | 20.22% | 53.15% | 53.15% / 0.00% | Unaligned format; 0% Crop exploration |
| G4 Step 5 (`none`) | 61.99% | 95.04% | 36.68% | 36.68% / 0.00% | Format +74.82pp; collapsed entirely onto Focus |
| G4 Step 5 (`raw_copy`) | 61.86% | 93.83% | 36.56% | 36.56% / 0.00% | $\Delta=+0.12\text{pp}$ ($p=1.0$); turn-1 full-res left no missing visual detail |
| G4 Step 5 (`random_box`) | 60.41% | 93.70% | 35.59% | 35.59% / 0.00% | Both-format-ok non-degenerate $\Delta=0.00\text{pp}$; DiD CIs all cross zero |

---

## 1. Stage 0: Tool Potential Verification (Colab A100-40GB, Chart-Isolated `dev`, $N=500$)

Raw JSON artifacts: [stage0_zoom_synthetic.json](./stage0_zoom_synthetic.json) | [stage0_calc_chartqa.json](./stage0_calc_chartqa.json)

### 1.1 High-Resolution `zoom_in` Potential (Synthetic Dense Charts, $N=500$)

| Setting | Acc | Format OK | Avg Visual Tokens | Paired $\Delta$ vs Thumb (95% Bootstrap CI / McNemar $p$) |
|---|---:|---:|---:|---|
| Downsampled Thumbnail Direct (`0.35x`) | 4.80% | 33.60% | `204.0` | — |
| Full High-Res Direct (`1400x980`) | 19.00% | 30.00% | `1,750.0` | **+14.20 pp** `[+10.60, +17.80]pp` ($p = 1.43 \times 10^{-13}$) |
| **Thumbnail + Oracle High-Res `zoom_in`** | **22.20%** | — | **`602.2`** (**-65.6%** tokens) | **+17.40 pp** `[+13.40, +20.80]pp` ($p = 1.33 \times 10^{-18}$, 98 vs 11) |

- Recovers 100% of downsampling loss and even outperforms full high-res direct answering (+3.20 pp, 62 vs 46) while saving **65.6%** of visual tokens.

### 1.2 `calculator` Potential (ChartQA Isolated `dev`, $N=500$)

| Setting | Acc | Format OK | Calc Trigger / Valid Rate | Paired $\Delta$ vs Direct (95% Bootstrap CI) |
|---|---:|---:|---:|---|
| Direct Answer | 15.80% | 22.00% | — | — |
| Zero-Shot `calculator` Assisted | 53.20% | 80.20% | 91.60% / 84.40% (**92.1%** syntax valid) | +37.40 pp `[+32.20, +42.40]pp` ($p = 6.62 \times 10^{-37}$) |
| *Both-Format-OK Subset ($N=84$)* | *77.38% vs 67.86%* | *100%* | *—* | *-9.52 pp `[-20.24, +1.19]pp` ($p=0.115$)* |

- Base 3B already generates 92.1% valid arithmetic expressions, but over-triggers the calculator on 91.6% of questions (hurting easy direct-lookup questions) — directly motivating Cold-start SFT + Multi-turn DAPO / MR.DAPO selective tool learning.

---

## 2. Stage 1 & Stage 2: SFT + Multi-Turn DAPO vs MR.DAPO (In Progress)

### Table 1: Overall Accuracy (Frozen ChartQA Test & Synthetic High-Res Test)
*(Pending Stage 1 SFT + Stage 2 DAPO / MR.DAPO completion on Colab A100)*

### Table 2: Tool-Use Strategy & Behavior
*(Pending Stage 1 SFT + Stage 2 DAPO / MR.DAPO completion on Colab A100)*

### Table 3: Visual Token & Inference Efficiency
*(Pending Stage 1 SFT + Stage 2 DAPO / MR.DAPO completion on Colab A100)*
