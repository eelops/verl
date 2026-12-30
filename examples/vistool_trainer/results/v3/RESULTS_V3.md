# VisTool-RL v3 Experimental Report (Stage 0–2 Checkpoint @ 30 Steps, Seed 42)

- **Branch**: `feat/vistool-v3` (`verl` + Qwen2.5-VL-3B-Instruct, Colab NVIDIA L4 24 GB)
- **Motivation**: Post-audit redesign following VisTool-RL v2 critical review — fixing upscaling & bbox padding, logging full per-sample responses/tool calls/bboxes, adding a matched **High-Res Direct** SFT yardstick, rebalancing SFT v3 with real ChartQA arithmetic chains + gentler early stopping, purifying the RL pool via `Pass@8`, and unlocking RL update scale (`LoRA LR=1e-4`, `Group=8`, `Batch=16`).
- **Scope of this checkpoint**: Single-seed (`seed=42`) **DAPO v3 (`g2_sft_dapo_v3_step30`)** stopped at **30 steps** per milestone review (prior to running MR.DAPO or additional seeds). All large checkpoints are archived on Google Drive (`MyDrive/vistool_rl_v3/checkpoints/` & `fsdp_ckpts/`); all evaluation JSONs (with full per-sample `response_text`, `turns_text`, `parsed_tool_calls`, and `bbox_2d`) and training curves are archived in this directory.

---

## 1. Engineering & Data Pipeline Summary (Phase A)

1. **Tool & Audit Fixes**:
   - `chart_vision_tool.py`: Capped `_compute_zoomed_size` to never exceed source image dimensions and enabled `bbox_pad_ratio=0.08` (min 8 px padding) to preserve axis/bar label context.
   - `eval_v2_benchmark.py`: Persists full `response_text`, `turns_text`, `parsed_tool_calls`, `bbox_2d`, `orig_size`, and `thumb_size` for every sample; distinguishes batched `throughput_s_per_sample` from single-query latency; clean ablation mode scrubs disabled tools from both `system prompt` and `tool_schemas`.
   - CPU unit test gate: **42/42 passed**.
2. **Matched SFT v3 & Fair Upper-Bound Yardstick**:
   - Harvested verified real ChartQA arithmetic chains from `chartqa_train` only (`chartqa:zoom_calc=142`, `chartqa:calc=70`; zero `dev`/`test` leakage).
   - **`g1_sft_v3`**: `1,262` examples (`612` ChartQA with `chartqa:direct=22.9%` + `650` Synthetic), LoRA `r=32`, `lr=9e-5`, **early-stopped cleanly at step 87** (`rolling_10_loss=0.1933 <= 0.20`).
   - **`g1_sft_highres_direct_v3`**: Trained on the **exact same 1,262 QA pairs** with full original high-res images, zero tools, same LoRA/LR, matched `max_steps=87`.
3. **Offline RL Pool Purification (`Pass@8`, `T=0.8`)**:
   - Filtered `2,600` candidates using `g1_sft_v3`, strictly keeping **`0 < Pass@8 < 1`**: **`1,755` kept (`67.5%`)** — ChartQA `1,600 → 1,049 (65.6%)`, Synthetic `1,000 → 706 (70.6%)` (`passk_filter_report.json`).
4. **RL v3 Training (`rl_dapo_v3`, `seed=42`, stopped at Step 30)**:
   - Config: `LoRA r=32`, `lr=1e-4`, `rollout_n=8`, `train_batch_size=16`, `ppo_mini_batch_size=8`, `max_assistant_turns=3`, `save_freq=10` (`rl_dapo_v3_s42_30step_curve.json`).
   - Stability: Smooth gradients throughout (`actor/grad_norm` `0.127–0.262`, `actor/entropy` `0.257 → ~0.10–0.12`, `filtered_acc` rising from `29.7%` at step 1 to `67.2%–76.6%` peaks, `evicted_samples` growing from `2–6` to `35–84` as prompts became 8/8 solved).
   - **Curve coverage caveat**: `rl_dapo_v3_s42_30step_curve.json` records **steps 1–28 only**. The run did stop at step 30 and `global_step_30` was checkpointed and is what the evaluations below use, but the per-step metrics for steps 29–30 were not written out before the trainer was terminated (the Colab runtime has since been released, so they cannot be backfilled).

---

## 2. Main Benchmark Results (`N=500` Frozen Test Sets)

### Table 1: Accuracy, Visual Tokens, and Batched Throughput

| Dataset (`N=500`) | Model | Acc | Format OK | Tool Traj | Zoom | Calc | Zoom→Calc | Invalid | Avg Visual Tok | Δ Tok vs HighRes | Batch Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`chartqa_test`** *(250 charts)* | `g1_sft_highres_direct_v3` *(yardstick)* | **70.40%** | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 550.3 | — | 0.099 s/q |
| **`chartqa_test`** *(250 charts)* | `g1_sft_v3` *(before RL)* | 38.60% | 99.2% | 35.8% | 28.6% | 32.8% | 25.6% | 1.2% | 135.5 | -75.4% | 0.132 s/q |
| **`chartqa_test`** *(250 charts)* | **`g2_sft_dapo_v3_step30`** *(30-step RL)* | **65.00%** | 99.8% | 100.0% | 100.0% | 39.2% | 39.2% | 0.4% | 541.4 | -1.6% | 0.290 s/q |
| **`synthetic_test`** *(500 charts)* | `g1_sft_highres_direct_v3` *(yardstick)* | 57.40% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1750.0 | — | 0.626 s/q |
| **`synthetic_test`** *(500 charts)* | `g1_sft_v3` *(before RL)* | 49.00% | 100.0% | 81.4% | 15.2% | 70.4% | 4.2% | 0.0% | 277.9 | -84.1% | 0.155 s/q |
| **`synthetic_test`** *(500 charts)* | **`g2_sft_dapo_v3_step30`** *(30-step RL)* | **84.60%** | 100.0% | 88.8% | 88.8% | 70.2% | **70.2%** | 0.2% | **1178.1** | **-32.7%** | 0.923 s/q |

### Table 2: Paired Significance Tests (`N=500`, 5,000-resample Bootstrap)

> Bootstrap CI endpoints are reproducible to `±0.2 pp` depending on RNG seed; the canonical values are those printed by `verify_v3_results.py` (fixed `seed=0`). Note `chartqa_test`'s 500 questions come from only **250 charts**, so the chart-clustered CI is the conservative one.

| Dataset | Comparison | Δ Acc | Sample 95% CI | Chart-Clustered 95% CI | McNemar (`b01` vs `b10`) | Exact Two-Sided `p` |
|---|---|---:|---|---|---|---:|
| `chartqa_test` | `G2 DAPO v3 (30st)` vs `G1 SFT v3` | **+26.40 pp** | `[+22.00, +31.00] pp` | `[+21.80, +31.00] pp` | `149` vs `17` | **`1.60e-27`** |
| `chartqa_test` | `G2 DAPO v3 (30st)` vs `G1 HighRes Direct` | -5.40 pp | `[-9.40, -1.40] pp` | `[-9.40, -1.60] pp` | `38` vs `65` | `1.01e-02` |
| `synthetic_test` | `G2 DAPO v3 (30st)` vs `G1 SFT v3` | **+35.60 pp** | `[+31.20, +40.20] pp` | — *(1 QA/chart)* | `191` vs `13` | **`9.61e-42`** |
| `synthetic_test` | `G2 DAPO v3 (30st)` vs `G1 HighRes Direct` | **+27.20 pp** | `[+22.40, +32.20] pp` | — *(1 QA/chart)* | `165` vs `29` | **`2.67e-24`** |

### Table 3: Per-Source Breakdown

| Sub-category | `N` | `G1 HighRes Direct` | `G1 SFT v3` | `G2 DAPO v3 (30st)` | `G2` Mean Crop Area | `G2` Avg Visual Tok |
|---|---:|---:|---:|---:|---:|---:|
| `chartqa_h_bar` | 444 | 68.2% | 37.2% | **63.3%** | 76.9% | 530.3 |
| `chartqa_v_bar` | 56 | 87.5% | 50.0% | **78.6%** | 86.0% | 629.0 |
| `synthetic_dense_line` | 166 | 59.0% | 42.2% | **77.7%** | 75.5% | 1187.7 |
| `synthetic_grouped_bar` | 167 | 52.1% | 57.5% | **78.4%** | 63.6% | 1541.2 |
| `synthetic_multi_subplot` | 167 | 61.1% | 47.3% | **97.6%** | **26.9%** | **805.3** (`-54.0%`) |

---

## 3. Critical `bbox_2d` Audit & Honest Findings

Full per-sample `bbox_2d` audit (normalized against each sample's thumbnail dimensions `thumb_size = [thumb_w, thumb_h]`) revealed both a **major RL breakthrough** and a **clear reward-hacking failure mode** that directly guides the next iteration:

1. **RL v3 Unblocked True Multi-Step Visual-Tool Learning (Massive Gain Over v2)**:
   - Unlike v2 (`lr=1e-5, G=4, B=8, 15 steps`, where ChartQA moved only `+1.2 pp, p=0.45`), unlocking `lr=1e-4, G=8, B=16` + `Pass@8` purification + relaxed SFT v3 delivered massive, highly significant RL gains in just 30 steps: **`+26.40 pp` on `chartqa_test` (`p=1.6e-27`)** and **`+35.60 pp` on `synthetic_test` (`p=9.6e-42`)**.
   - On `synthetic_test`, RL discovered genuine **multi-turn tool composition**: `zoom_in → calculator` chaining surged from **`4.2% → 70.2%`** (`82.1%` accuracy on 351 chained trajectories; `98.9%` accuracy on 93 `zoom_only` trajectories — the single miss is `syn_test_00133`, which zoomed but never called the calculator for a three-panel sum; `76.8%` on the 56 no-tool trajectories), beating the matched High-Res Direct yardstick by **`+27.20 pp`** (`84.60%` vs `57.40%`) while saving **`-32.7%` visual tokens**.
   - On **`synthetic_multi_subplot`**, the ideal VisTool behavior emerged cleanly: **`97.6%` accuracy** (`+36.5 pp` over High-Res Direct `61.1%`) with **focused panel crops (`mean_crop_area = 26.9%`)** and **`-54.0%` visual tokens (`805.3` vs `1750.0`)**.

2. **Identified Reward Hacking — Crop-Area Expansion ("Large-Box Zoom Hacking")**:
   - Because pure DAPO optimizes **only final accuracy** with **zero visual-token / crop-area cost penalty**, the policy rationally expanded `zoom_in` boxes wherever global context helped:
     - On **`chartqa_test`**: `zoom` rate jumped `28.6% → 100.0%` and `mean_crop_area` jumped **`33.6% → 77.9%`** (`98.4%` of crops have area `>= 50%`, `78.4% >= 70%`). Adding the thumbnail (`~75` tok) + a `78%` crop (`~466` tok) resulted in **`541.4` visual tokens vs `550.3` High-Res Direct (-1.6% only)** — effectively losing the token-efficiency advantage on small ChartQA images while still trailing High-Res Direct by `-5.40 pp` (`65.00%` vs `70.40%`).
     - On **`synthetic_dense_line` (`75.5%` mean area)** and **`synthetic_grouped_bar` (`63.6%` mean area)**, similar box inflation occurred (though overall accuracy still beat High-Res Direct by `+18.7 pp` and `+26.3 pp` thanks to `calculator` chaining).

3. **Concrete Next-Step Diagnostic / Fix (if continuing)**:
   - Adding a lightweight **crop-area / visual-token budget penalty** (or capping max crop area / penalizing `area > 0.35` on correct trajectories, or using MR.DAPO's token-efficiency shaping term) directly targets this exact failure mode: preserving `zoom → calc` accuracy gains while forcing the policy to keep tight crops (`~20–35%` area) and skip `zoom_in` on easy direct questions.

---

## 4. Independent Re-check

All numbers above were independently recomputed from the archived per-sample evaluation JSONs by `examples/vistool_trainer/verify_v3_results.py` (does not read this report, re-derives accuracy / tool rates / visual tokens / `bbox_2d` crop areas / per-source splits / McNemar exact tests / SFT early-stop / Pass@8 report). Full audit notes and the remaining caveats (single seed, step-29/30 metrics missing from the curve, `chartqa_test` sample skew toward `h_bar`, 30 steps covering only ~27% of the purified pool) are in `REVIEW_V3.md`.

## 5. Archived Artifacts

- **GitHub (`examples/vistool_trainer/results/v3/`)**:
  - `g1_sft_v3_metrics.json`, `g1_sft_highres_direct_v3_metrics.json`, `passk_filter_report.json`
  - `rl_dapo_v3_s42_30step_curve.json` *(steps 1–28 recorded)*
  - `REVIEW_V3.md` (independent re-check + caveats), `../../verify_v3_results.py` (reproducible audit script)
  - `benchmark_eval/g1_sft_highres_direct_v3_{chartqa,synthetic}_test.json`
  - `benchmark_eval/g1_sft_v3_agent_{chartqa_dev,chartqa_test,synthetic_test}.json`
  - `benchmark_eval/g2_sft_dapo_v3_step30_agent_{chartqa_test,synthetic_test}.json`
- **Google Drive (`MyDrive/vistool_rl_v3/`)**:
  - `checkpoints/g1_sft_v3`, `checkpoints/g1_sft_highres_direct_v3`, `checkpoints/g2_sft_dapo_v3_step30`
  - `fsdp_ckpts/g2_sft_dapo_v3_s42/global_step_{10,20,30}` (resumable FSDP checkpoints)
  - `data/chartqa_v3_calc_sft.jsonl`, `data/mix_v3_purified/{train,val}.parquet`
