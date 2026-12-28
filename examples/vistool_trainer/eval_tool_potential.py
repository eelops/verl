# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage 0 offline tool-potential verification for VisTool-RL 2.0.

Measures paired accuracy deltas (point estimate + 95% bootstrap CI + exact
McNemar p-value) on a chart-isolated ``dev`` split (recommend N >= 500) before
investing compute in SFT / multi-turn RL:

- ``--mode calc_oracle``:
    Compares (A) Direct image QA vs (B) Calculator-assisted QA (model emits
    either a direct answer or an arithmetic expression executed by
    ``evaluate_math_expression`` and fed back for the final answer).
- ``--mode zoom_oracle``:
    Compares (A) Downsampled thumbnail direct QA vs (B) Full high-res original
    image direct QA (visual upper bound) vs (C) Downsampled thumbnail + oracle
    high-res crop from ``target_bbox`` (synthetic) or union of matched axis
    bboxes (ChartQA).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
from math import comb
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import estimate_qwen_vl_tokens
from verl.experimental.agent_loop.tools.calculator_tool import evaluate_math_expression
from verl.experimental.agent_loop.tools.chart_vision_tool import apply_crop_and_zoom
from verl.experimental.reward_loop.reward_score.chartqa_vcot import compute_score

_EXPR_TAG_RE = re.compile(r"<calc>(.*?)</calc>", re.IGNORECASE | re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.IGNORECASE | re.DOTALL)


def mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def paired_delta_stats(
    base_correct: list[int],
    treat_correct: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired treatment - baseline delta, 95% bootstrap CI, and McNemar p."""
    a = np.asarray(base_correct, dtype=np.float64)
    b = np.asarray(treat_correct, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diff = b - a
    n10 = int(np.sum((b == 1) & (a == 0)))
    n01 = int(np.sum((b == 0) & (a == 1)))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(len(diff)),
        "base_acc": float(a.mean()),
        "treat_acc": float(b.mean()),
        "delta_pp": float(diff.mean() * 100.0),
        "ci_low_pp": float(ci_lo * 100.0),
        "ci_high_pp": float(ci_hi * 100.0),
        "discordant_treat_only": n10,
        "discordant_base_only": n01,
        "mcnemar_p": float(mcnemar_exact_p(n10, n01)),
    }


def extract_calc_expression(text: str) -> Optional[str]:
    """Extract an arithmetic expression from ``<calc>...</calc>`` or Hermes ``<tool_call>``."""
    m = _EXPR_TAG_RE.search(text or "")
    if m and m.group(1).strip():
        return m.group(1).strip()
    m2 = _TOOL_CALL_RE.search(text or "")
    if m2:
        try:
            payload = json.loads(m2.group(1))
            if payload.get("name") == "calculator":
                args = payload.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                expr = args.get("expression")
                if isinstance(expr, str) and expr.strip():
                    return expr.strip()
        except Exception:
            return None
    return None


def _resolve_oracle_bbox(extra_info: dict[str, Any], orig_size: tuple[int, int]) -> Optional[list[float]]:
    target = extra_info.get("target_bbox")
    if isinstance(target, (list, tuple, np.ndarray)) and len(target) == 4:
        return [float(v) for v in target]

    # Fallback for ChartQA: union of axis bboxes mentioned in the question.
    question_l = str(extra_info.get("question", "")).lower()
    matched_boxes: list[tuple[float, float, float, float]] = []
    for key in ("x_values_bbox_json", "y_values_bbox_json"):
        raw = extra_info.get(key)
        if isinstance(raw, str) and raw.strip():
            try:
                bmap = json.loads(raw)
            except json.JSONDecodeError:
                bmap = {}
            for lbl, box in bmap.items():
                if isinstance(box, dict) and str(lbl).strip() and str(lbl).lower() in question_l:
                    try:
                        matched_boxes.append((float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])))
                    except (KeyError, TypeError, ValueError):
                        continue
    if matched_boxes:
        pad = 24.0
        w, h = orig_size
        x1 = max(0.0, min(b[0] for b in matched_boxes) - pad)
        y1 = max(0.0, min(b[1] for b in matched_boxes) - pad)
        x2 = min(float(w), max(b[2] for b in matched_boxes) + pad)
        y2 = min(float(h), max(b[3] for b in matched_boxes) + pad)
        if (x2 - x1) >= 28 and (y2 - y1) >= 28 and ((x2 - x1) * (y2 - y1)) / max(1.0, w * h) < 0.95:
            return [x1, y1, x2, y2]
    return None


def _load_pil_from_row(row: dict[str, Any]) -> Image.Image:
    imgs = row["images"]
    item = imgs[0]
    raw = item["bytes"] if isinstance(item, dict) else item
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _load_high_res_from_row(row: dict[str, Any], fallback_img: Image.Image) -> Image.Image:
    extra = row.get("extra_info") or {}
    orig_path = str(extra.get("orig_image_path", "") or "").strip()
    if orig_path and os.path.isfile(orig_path):
        with Image.open(orig_path) as im:
            return im.convert("RGB")
    return fallback_img


def _run_vllm_batch(
    llm: Any,
    processor: Any,
    prompts_messages: list[list[dict[str, Any]]],
    images_list: list[list[Image.Image]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> list[str]:
    from vllm import SamplingParams

    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    inputs = []
    for msgs, imgs in zip(prompts_messages, images_list, strict=True):
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs.append({"prompt": text, "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
    outputs = llm.generate(inputs, sampling_params=sampling, use_tqdm=True)
    return [out.outputs[0].text for out in outputs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 paired tool-potential verification for VisTool-RL 2.0.")
    parser.add_argument("--model-path", required=True, help="Local HF model directory (e.g. Qwen2.5-VL-3B-Instruct).")
    parser.add_argument("--data-path", required=True, help="Chart-isolated dev Parquet path.")
    parser.add_argument("--mode", choices=["calc_oracle", "zoom_oracle"], required=True)
    parser.add_argument("--num-samples", type=int, default=500, help="Number of dev samples (recommend >= 500).")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--output-json", default="", help="Optional path to save full paired metrics JSON.")
    args = parser.parse_args()

    from transformers import AutoProcessor
    from vllm import LLM

    df = pd.read_parquet(args.data_path)
    if args.num_samples > 0 and len(df) > args.num_samples:
        df = df.iloc[: args.num_samples].reset_index(drop=True)
    rows = df.to_dict(orient="records")
    print(f"Loaded {len(rows)} samples from {args.data_path} (mode={args.mode})")

    processor = AutoProcessor.from_pretrained(args.model_path)
    llm_kwargs = dict(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": 2},
    )
    try:
        llm = LLM(**llm_kwargs, mm_encoder_attn_backend="TORCH_SDPA")
    except TypeError:
        llm = LLM(**llm_kwargs)

    questions = [str((r.get("extra_info") or {}).get("question", "")) for r in rows]
    gts = [r["reward_model"]["ground_truth"] for r in rows]
    turn1_imgs = [_load_pil_from_row(r) for r in rows]

    direct_sys = (
        "You are an expert visual chart analyst. Answer accurately based on the chart image. "
        "Always end your response with `FINAL ANSWER: <answer>. TERMINATE`."
    )
    fmt_suffix = "\nEnd your response with `FINAL ANSWER: <answer>. TERMINATE`."

    # Baseline A: Direct answering on turn-1 image (explicit user-turn format reminder so format_ok matches B/C)
    msgs_a = [
        [
            {"role": "system", "content": direct_sys},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Question: {q}{fmt_suffix}"}]},
        ]
        for q in questions
    ]
    outs_a = _run_vllm_batch(llm, processor, msgs_a, [[im] for im in turn1_imgs])
    scores_a = [compute_score(o, gt) for o, gt in zip(outs_a, gts, strict=True)]
    acc_a = [int(s["acc"] >= 0.5) for s in scores_a]
    fmt_a = float(np.mean([s["format_reward"] for s in scores_a]))
    fmt_ok_a_idx = [i for i, s in enumerate(scores_a) if s["format_reward"] >= 0.5]

    report: dict[str, Any] = {
        "mode": args.mode,
        "data_path": args.data_path,
        "n_samples": len(rows),
        "baseline_direct": {
            "acc": float(np.mean(acc_a)),
            "format_ok": fmt_a,
            "acc_given_format_ok": float(np.mean([acc_a[i] for i in fmt_ok_a_idx])) if fmt_ok_a_idx else None,
            "avg_visual_tokens": float(np.mean([estimate_qwen_vl_tokens(im.size) for im in turn1_imgs])),
        },
    }

    if args.mode == "calc_oracle":
        calc_sys = (
            "You are an expert visual chart analyst with access to an exact calculator. "
            "If the question needs any arithmetic (sum, difference, average, ratio, percentage), "
            "first read the numbers from the chart and output `<calc>EXPRESSION</calc>` (e.g. `<calc>(358.2 - 271.6) / 271.6 * 100</calc>`). "
            "Otherwise answer directly with `FINAL ANSWER: <answer>. TERMINATE`."
        )
        msgs_t1 = [
            [
                {"role": "system", "content": calc_sys},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": (
                                f"Question: {q}\n"
                                "If calculation is needed, output `<calc>EXPRESSION</calc>`. "
                                "Otherwise end your response with `FINAL ANSWER: <answer>. TERMINATE`."
                            ),
                        },
                    ],
                },
            ]
            for q in questions
        ]
        outs_t1 = _run_vllm_batch(llm, processor, msgs_t1, [[im] for im in turn1_imgs], max_tokens=256)

        final_outs_b = list(outs_t1)
        follow_indices: list[int] = []
        follow_msgs: list[list[dict[str, Any]]] = []
        follow_imgs: list[list[Image.Image]] = []
        valid_calc_count = 0

        for idx, (q, im, o1) in enumerate(zip(questions, turn1_imgs, outs_t1, strict=True)):
            expr = extract_calc_expression(o1)
            if expr is None:
                continue
            _, ok, msg = evaluate_math_expression(expr)
            if ok:
                valid_calc_count += 1
            follow_indices.append(idx)
            follow_msgs.append(
                [
                    {"role": "system", "content": direct_sys},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Question: {q}"}]},
                    {"role": "assistant", "content": o1},
                    {
                        "role": "user",
                        "content": (
                            f"Calculator output: {msg}\n"
                            "Now provide the final answer ending with `FINAL ANSWER: <answer>. TERMINATE`."
                        ),
                    },
                ]
            )
            follow_imgs.append([im])

        if follow_indices:
            outs_t2 = _run_vllm_batch(llm, processor, follow_msgs, follow_imgs, max_tokens=256)
            for idx, o2 in zip(follow_indices, outs_t2, strict=True):
                final_outs_b[idx] = o2

        scores_b = [compute_score(o, gt) for o, gt in zip(final_outs_b, gts, strict=True)]
        acc_b = [int(s["acc"] >= 0.5) for s in scores_b]
        both_fmt_idx = [
            i for i, (sa, sb) in enumerate(zip(scores_a, scores_b, strict=True))
            if sa["format_reward"] >= 0.5 and sb["format_reward"] >= 0.5
        ]
        report["calc_assisted"] = {
            "acc": float(np.mean(acc_b)),
            "format_ok": float(np.mean([s["format_reward"] for s in scores_b])),
            "calc_triggered_rate": float(len(follow_indices) / max(1, len(rows))),
            "calc_valid_rate": float(valid_calc_count / max(1, len(rows))),
            "paired_vs_direct": paired_delta_stats(acc_a, acc_b),
            "paired_both_format_ok": (
                paired_delta_stats([acc_a[i] for i in both_fmt_idx], [acc_b[i] for i in both_fmt_idx])
                if both_fmt_idx
                else None
            ),
        }

        # Bonus subset: only samples where calculator was actually invoked validly
        if follow_indices:
            sub_a = [acc_a[i] for i in follow_indices]
            sub_b = [acc_b[i] for i in follow_indices]
            report["calc_assisted"]["paired_on_calc_triggered_subset"] = paired_delta_stats(sub_a, sub_b)

    else:
        # zoom_oracle: B = high-res original direct; C = thumbnail + oracle high-res crop
        hi_imgs = [_load_high_res_from_row(r, im) for r, im in zip(rows, turn1_imgs, strict=True)]
        outs_hi = _run_vllm_batch(llm, processor, msgs_a, [[im] for im in hi_imgs])
        scores_hi = [compute_score(o, gt) for o, gt in zip(outs_hi, gts, strict=True)]
        acc_hi = [int(s["acc"] >= 0.5) for s in scores_hi]

        report["high_res_direct"] = {
            "acc": float(np.mean(acc_hi)),
            "format_ok": float(np.mean([s["format_reward"] for s in scores_hi])),
            "avg_visual_tokens": float(np.mean([estimate_qwen_vl_tokens(im.size) for im in hi_imgs])),
            "paired_vs_thumb": paired_delta_stats(acc_a, acc_hi),
        }

        crop_indices: list[int] = []
        crop_msgs: list[list[dict[str, Any]]] = []
        crop_imgs: list[list[Image.Image]] = []
        crop_tokens: list[int] = []
        for idx, (row, q, thumb_im, hi_im) in enumerate(zip(rows, questions, turn1_imgs, hi_imgs, strict=True)):
            box = _resolve_oracle_bbox(row.get("extra_info") or {}, hi_im.size)
            if box is None:
                continue
            cropped, ok, _ = apply_crop_and_zoom(hi_im, box, coord_space="pixel", min_output_side=224)
            if not ok or cropped is None:
                continue
            crop_indices.append(idx)
            crop_tokens.append(estimate_qwen_vl_tokens(thumb_im.size) + estimate_qwen_vl_tokens(cropped.size))
            crop_msgs.append(
                [
                    {"role": "system", "content": direct_sys},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": (
                                    f"Question: {q}\n"
                                    "The second image is a high-resolution zoomed crop of the relevant chart region."
                                    f"{fmt_suffix}"
                                ),
                            },
                        ],
                    },
                ]
            )
            crop_imgs.append([thumb_im, cropped])

        if crop_indices:
            outs_c = _run_vllm_batch(llm, processor, crop_msgs, crop_imgs)
            acc_c_sub = [int(compute_score(o, gts[i])["acc"] >= 0.5) for i, o in zip(crop_indices, outs_c, strict=True)]
            acc_a_sub = [acc_a[i] for i in crop_indices]
            acc_hi_sub = [acc_hi[i] for i in crop_indices]
            report["thumb_plus_oracle_zoom"] = {
                "coverage": float(len(crop_indices) / max(1, len(rows))),
                "n_cropped": len(crop_indices),
                "acc_on_cropped_subset": float(np.mean(acc_c_sub)),
                "avg_visual_tokens_thumb_plus_crop": float(np.mean(crop_tokens)),
                "paired_vs_thumb_on_subset": paired_delta_stats(acc_a_sub, acc_c_sub),
                "paired_vs_high_res_on_subset": paired_delta_stats(acc_hi_sub, acc_c_sub),
            }

    print("\n================ STAGE 0 TOOL POTENTIAL REPORT ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report to {out_p}")


if __name__ == "__main__":
    main()
