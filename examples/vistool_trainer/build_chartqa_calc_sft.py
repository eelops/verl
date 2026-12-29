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

"""Build rejection-sampled, verified ChartQA ``zoom_calc`` and ``calc`` SFT trajectories.

Uses ONLY the chart-isolated ChartQA ``train`` split (zero ``dev``/``test`` leakage):
1. Selects arithmetic-style ChartQA train rows (sum, difference, average, ratio,
   percentage, etc.) with numeric ground truth.
2. Prompts the base VLM (``Qwen2.5-VL-3B-Instruct``) on the **high-resolution
   original chart** to emit a ``<calc>expression</calc>`` arithmetic expression.
3. Evaluates each expression via ``evaluate_math_expression`` and keeps ONLY rows
   where:
   - The expression contains a genuine arithmetic operator/function (rejecting
     trivial single-number echoes like ``42``), AND
   - The evaluated result matches ChartQA's ground truth under ``compute_score``.
4. Formats verified rows into authentic 3-turn ``chartqa:zoom_calc`` trajectories
   (when a valid oracle target bbox exists) or 2-turn ``chartqa:calc`` trajectories.
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import random
import re
import sys
from pathlib import Path
from typing import Any, Optional

_REPO_HINT = Path(__file__).resolve().parents[2]
if str(_REPO_HINT) not in sys.path:
    sys.path.insert(0, str(_REPO_HINT))

from PIL import Image

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import SYSTEM_PROMPT_ZOOM_CALC
from examples.vistool_trainer.train_sft_v2 import _resolve_chartqa_oracle_box, _scale_box_px
from verl.experimental.agent_loop.tools.calculator_tool import evaluate_math_expression
from verl.experimental.reward_loop.reward_score.chartqa_vcot import compute_score

_ARITH_Q_RE = re.compile(
    r"\b(sum|total|difference|diff|average|avg|mean|ratio|percent|percentage|"
    r"more than|less than|fewer than|combined|together|subtract|add|plus|minus|"
    r"multiply|divide|exceed|change|increase|decrease|how many more|how much more|"
    r"how many fewer|how much less|product|half|twice|times|greater than|smaller than|"
    r"overall|altogether|net|gap|margin|growth|drop|decline)\b",
    re.IGNORECASE,
)
_CALC_TAG_RE = re.compile(r"<calc>\s*(.*?)\s*</calc>", re.IGNORECASE | re.DOTALL)
_HAS_MATH_OP_RE = re.compile(r"(\d\s*[+\-*/×÷]\s*\d|sum\(|mean\(|abs\(|sqrt\(|pow\()", re.IGNORECASE)


def _is_numeric_gt(gt: str) -> bool:
    s = str(gt or "").strip().replace(",", "").rstrip("%").strip()
    try:
        float(s)
        return True
    except ValueError:
        return False


def is_nontrivial_expression(expr: str) -> bool:
    """Return True only if ``expr`` performs real arithmetic (not just echoing a single number)."""
    s = (expr or "").strip()
    if not s or len(s) > 200:
        return False
    return bool(_HAS_MATH_OP_RE.search(s))


def main() -> None:
    import pandas as pd
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description="Build verified ChartQA zoom_calc & calc SFT trajectories.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--chartqa-train-parquet", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--max-candidates", type=int, default=1400)
    parser.add_argument("--target-zoom-calc", type=int, default=260)
    parser.add_argument("--target-calc", type=int, default=120)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    parser.add_argument("--max-model-len", type=int, default=4608)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_parquet(args.chartqa_train_parquet)
    candidates_with_box: list[dict[str, Any]] = []
    candidates_no_box: list[dict[str, Any]] = []

    for rec in df.to_dict(orient="records"):
        extra = rec["extra_info"]
        q = str(extra.get("question", "")).strip()
        gt = str(rec["reward_model"]["ground_truth"]).strip()
        orig_path = str(extra.get("orig_image_path", "") or "").strip()
        if not q or not gt or not orig_path or not os.path.isfile(orig_path):
            continue
        if not _is_numeric_gt(gt) or not _ARITH_Q_RE.search(q):
            continue
        orig_size = tuple(int(v) for v in extra["orig_size"])
        oracle_box = _resolve_chartqa_oracle_box(extra, orig_size)
        item = {"row": rec, "oracle_box": oracle_box}
        if oracle_box is not None:
            candidates_with_box.append(item)
        else:
            candidates_no_box.append(item)

    rng = random.Random(args.seed)
    rng.shuffle(candidates_with_box)
    rng.shuffle(candidates_no_box)

    # Prioritize oracle-box arithmetic candidates (for 3-turn zoom_calc) plus box-free candidates (for 2-turn calc).
    n_box = min(len(candidates_with_box), int(args.max_candidates * 0.72))
    n_nobox = min(len(candidates_no_box), args.max_candidates - n_box)
    selected = candidates_with_box[:n_box] + candidates_no_box[:n_nobox]
    print(
        f"[ChartQA Calc SFT] Found arith candidates: with_box={len(candidates_with_box)} "
        f"no_box={len(candidates_no_box)} | running teacher on {len(selected)} rows",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_path)
    llm_kwargs = dict(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=64,
        enforce_eager=args.enforce_eager,
        limit_mm_per_prompt={"image": 1},
    )
    try:
        llm = LLM(**llm_kwargs, mm_encoder_attn_backend="TORCH_SDPA", attention_backend="TRITON_ATTN")
    except TypeError:
        llm = LLM(**llm_kwargs)

    sys_p = (
        "You are an expert chart analyst. Read the exact relevant numbers from the chart and write ONLY "
        "the arithmetic expression needed to answer the question inside <calc>...</calc> tags. "
        "For example: <calc>(45.2 - 31.8) / 31.8 * 100</calc>. Do not compute the final number mentally."
    )

    vllm_inputs = []
    for item in selected:
        extra = item["row"]["extra_info"]
        q = str(extra["question"]).strip()
        with Image.open(extra["orig_image_path"]) as im:
            hi_rgb = im.convert("RGB")
        msgs = [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Question: {q}\nOutput the arithmetic expression inside <calc>...</calc>."},
                ],
            },
        ]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        vllm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": hi_rgb}})

    # Generate 2 samples per candidate (greedy + low-temp) to maximize verified yield without hurting precision.
    sp = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=160, n=2)
    outputs = llm.generate(vllm_inputs, sampling_params=sp, use_tqdm=True)

    verified_zoom_calc: list[dict[str, Any]] = []
    verified_calc: list[dict[str, Any]] = []

    for item, out in zip(selected, outputs, strict=True):
        row = item["row"]
        extra = row["extra_info"]
        gt = str(row["reward_model"]["ground_truth"]).strip()
        q = str(extra["question"]).strip()
        orig_path = str(extra["orig_image_path"])
        orig_size = tuple(int(v) for v in extra["orig_size"])
        thumb_size = tuple(int(v) for v in extra["thumb_size"])
        oracle_box: Optional[list[int]] = item["oracle_box"]

        matched_expr: Optional[str] = None
        matched_resp_json: Optional[str] = None

        for cand in out.outputs:
            m = _CALC_TAG_RE.search(cand.text or "")
            if not m:
                continue
            expr = m.group(1).strip()
            if not is_nontrivial_expression(expr):
                continue
            val, ok, msg_json = evaluate_math_expression(expr)
            if not ok or val is None:
                continue
            sc = compute_score(f"FINAL ANSWER: {val}. TERMINATE", gt)
            if sc["acc"] >= 0.99:
                matched_expr = expr
                matched_resp_json = msg_json
                break

        if matched_expr is None or matched_resp_json is None:
            continue

        ans_display = gt.replace("|||", "||")
        if oracle_box is not None and len(verified_zoom_calc) < args.target_zoom_calc:
            thumb_box = _scale_box_px(oracle_box, orig_size, thumb_size)
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_ZOOM_CALC},
                {"role": "user", "content": f"<image>\nQuestion: {q}"},
                {
                    "role": "assistant",
                    "content": "Let me zoom in on the relevant chart region to read the exact numbers.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "zoom_in",
                                "arguments": {"bbox_2d": thumb_box, "label": "target_region"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"Cropped high-resolution region {oracle_box}."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "Now I will use the calculator to compute the exact answer.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": {"expression": matched_expr},
                            },
                        }
                    ],
                },
                {"role": "tool", "content": matched_resp_json},
                {"role": "assistant", "content": f"FINAL ANSWER: {ans_display}. TERMINATE"},
            ]
            verified_zoom_calc.append(
                {
                    "id": str(extra.get("id", "")),
                    "chart_id": str(extra.get("chart_id", "")),
                    "source": "chartqa",
                    "traj_type": "zoom_calc",
                    "raw_image_path": orig_path,
                    "target_bbox": oracle_box,
                    "oracle_expression": matched_expr,
                    "answer": gt,
                    "messages": msgs,
                }
            )
        elif len(verified_calc) < args.target_calc:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_ZOOM_CALC},
                {"role": "user", "content": f"<image>\nQuestion: {q}"},
                {
                    "role": "assistant",
                    "content": "I will use the calculator to compute the exact answer.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": {"expression": matched_expr},
                            },
                        }
                    ],
                },
                {"role": "tool", "content": matched_resp_json},
                {"role": "assistant", "content": f"FINAL ANSWER: {ans_display}. TERMINATE"},
            ]
            verified_calc.append(
                {
                    "id": str(extra.get("id", "")),
                    "chart_id": str(extra.get("chart_id", "")),
                    "source": "chartqa",
                    "traj_type": "calc",
                    "raw_image_path": orig_path,
                    "target_bbox": None,
                    "oracle_expression": matched_expr,
                    "answer": gt,
                    "messages": msgs,
                }
            )

        if len(verified_zoom_calc) >= args.target_zoom_calc and len(verified_calc) >= args.target_calc:
            break

    all_rows = verified_zoom_calc + verified_calc
    out_p = Path(args.output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in all_rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[ChartQA Calc SFT] Saved {len(all_rows)} verified trajectories "
        f"(zoom_calc={len(verified_zoom_calc)}, calc={len(verified_calc)}) -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
