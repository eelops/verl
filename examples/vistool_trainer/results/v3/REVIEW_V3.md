# VisTool-RL v3 结果复核（Review of RESULTS_V3.md）

- **复核对象**：`RESULTS_V3.md`（30 步 DAPO v3 收口报告）
- **复核方式**：`python examples/vistool_trainer/verify_v3_results.py`（只读 `benchmark_eval/*.json` 的逐样本记录，**不复用** `summary` 之外的任何报告数字）
- **结论**：核心结论（准确率、工具率、视觉 Token、裁剪面积、显著性）全部复现；**3 处表述错误已修正**，无一处影响主要结论。

---

## 1. 逐项复现结果

| 复核项 | 来源 | 结果 |
|---|---|---|
| 6 组 `N=500` 的 acc / format_ok / zoom / calc / chain / avg_visual_tokens | `samples[]` 重算 vs `summary` | 全部一致（18/18 PASS） |
| `chartqa_test` RL 裁剪面积 | `bbox_2d / thumb_size` 重算 | `mean=0.7788`（报告 `77.9%`）、`median=0.7643`、`p10=0.638`、`p90=0.929`、`≥50% = 98.4%`、`≥70% = 78.4%` — 一致 |
| `synthetic_test` RL 裁剪面积 | 同上 | `mean=0.5273`、`median=0.6179`、`≥50% = 62.4%`、`≥70% = 28.4%` — 一致 |
| 5 个子类准确率（HR / SFT / RL 三列） | 按 `source` 分组重算 | 全部一致（5/5） |
| `synthetic_multi_subplot` 裁剪面积 | 重算 | `26.9%`、`vtok=805.3` — 一致 |
| 4 组 McNemar 精确检验（`b01/b10/p`） | 逐样本配对重算 | 全部一致（`p=1.60e-27 / 1.01e-02 / 9.61e-42 / 2.67e-24`） |
| SFT 早停 | `g1_sft_v3_metrics.json` | `opt_steps=87, early_stopped=True, rolling10=0.1933`（阈值 `0.20`）— 一致 |
| High-Res 标尺预算对齐 | `g1_sft_highres_direct_v3_metrics.json` | `num_examples=1262, opt_steps=87, early_stopped=False` — 一致 |
| Pass@8 提纯报告 | `passk_filter_report.json` | `2600 → 1755 (67.5%)`，ChartQA `1600→1049`、Synthetic `1000→706` — 一致 |
| 训练曲线范围 | `rl_dapo_v3_s42_30step_curve.json` | `grad_norm 0.1274–0.2617`、`entropy 0.2570→0.0959`、`filtered_acc 0.2969→0.7656`、`evicted 4→84` — 数值一致，**但仅记录了 28/30 步**（见下） |

---

## 2. 已修正的 3 处错误

1. **训练曲线步数**：`rl_dapo_v3_s42_30step_curve.json` 实际只含 **step 1–28**，报告原写“stopped at Step 30”并暗示曲线覆盖 30 步。事实是：`global_step_30` 检查点确实落盘且评测用的是它，但 **step 29–30 的逐步指标在停训瞬间未写进曲线 JSON**（无法事后补采，Colab 运行时已释放）。已在报告中显式标注。
2. **`synthetic_test` 的 `zoom_only` 子集**：报告写“92 条、准确率 100.0%”，实测为 **93 条、98.9%**（唯一错例 `syn_test_00133`，`synthetic_multi_subplot`，问三面板 Q1+Q2+Q3 之和，gt `686.1`，只调了 `zoom_in` 未调 `calculator`）。这反过来是支持“需要 calc 串联”的证据。
3. **`evicted_samples` 早期区间**：报告写 `2–5`，实测 step 1–5 为 `4, 5, 2, 2, 6`，正确写法为 **`2–6`**。

此外补充了两条此前未写进报告的实测事实（不改结论）：

- `synthetic_test` 上 RL 模型有 **56 条（11.2%）完全不调工具**，准确率 `76.8%`；即 RL 学会了“简单题直接答、难题才 zoom”，这削弱了“一律乱放大”的极端说法（但仍不能改变 ChartQA 上 100% zoom、78% 面积的事实）。
- `chartqa_test` 的 500 条只对应 **250 张图**（每题 2 问），因此按样本 bootstrap 的 CI 会**低估**方差；报告中按图聚类的 CI 才是更保守的口径（`+21.80~+31.00`）。

---

## 3. 仍存在的口径风险（不构成错误，但引用时需注意）

1. **单种子**：仅 `seed=42` 一次，无跨种子方差；DAPO 这类组相对优势算法的 step-level 噪声很大（`filtered_acc` 单步在 `41%–77%` 间摆动），因此 30 步的“峰值”不能当趋势外推。
2. **Bootstrap CI 有 RNG 抖动**：不同 seed 下 CI 端点可差 `±0.2pp`（如 `synthetic rl-vs-sft` 复核得 `[+31.20, +40.20]`，报告为 `[+31.00, +40.20]`）。`verify_v3_results.py` 固定 `seed=0`，以脚本输出为准。
3. **`chartqa_test` 仍落后 High-Res 标尺 `-5.4pp`（`p=0.010`）**：这是唯一一处 RL 模型显著劣于“不调工具、直接看高清单图”的设定，且视觉 Token 只省 `1.6%` —— 即 **ChartQA 上当前策略基本没有性价比**，报告的“大框 zoom hacking”诊断成立。
4. **评测集分布偏斜**：`chartqa_test` 中 `chartqa_h_bar` 占 444/500，`chartqa_v_bar` 仅 56，子类结论（如 `63.3%` vs `78.6%`）样本量小、不宜过度解读。
5. **训练步数少**：30 步、`bsz=16`、`rollout_n=8` 只覆盖 `~30×16=480` 个不同 prompt（提纯池 `1755` 条的约 27%），未做完整 epoch，模型可能仍处于早期上升段；报告把它称为“收口结果”而非“收敛结果”是恰当的。
6. **`bbox_2d` 审计的归一化基准**：面积一律按各样本 `thumb_size` 归一化（模型看到的坐标空间）。若 `eval_v2_benchmark.py` 的缩放/裁剪实现变更，该口径需同步复核。

---

## 4. 建议的下一步（按性价比排序）

1. **先不加新算法，先补成本项**：在现有 DAPO reward 上加一个轻量的 `crop_area` / `visual_token` 预算惩罚（或把 `area > 0.35` 的正确轨迹 reward 打 0.9 折），只跑 30 步复评 —— 直接验证“大框 hacking 是否可被廉价修掉”。
2. **补一个 `chartqa_test` 的对照基线**：同预算下“只允许 `calculator`、禁止 `zoom_in`”的干净消融，用来确认 ChartQA 上那 `-5.4pp` 究竟来自 zoom 噪声还是 calc 能力不足。
3. **再考虑 MR.DAPO**：`rl_mrdapo_v3` 阶段脚本已就绪但本次未跑；在 (1) 的结论出来前不建议并行投入。
4. **补齐可复现性**：曲线缺的 step 29–30 指标属于一次性损失；若后续再跑，建议把 `perf/time_per_step` 与 `train/filtered_acc` 改为**每步落盘**（现在看起来是收尾时一次性导出）。

---

## 5. 复核脚本

```bash
python examples/vistool_trainer/verify_v3_results.py
# 输出 8 个小节：summary 复算 / 裁剪面积 / 子类拆分 / 显著性检验 /
# 工具组合拆分 / 训练曲线 / SFT 早停 / Pass@8 提纯
# 任何硬校验失败会以非零退出码结束
```
