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

"""Offline Pass@K RL training pool purification for VisTool-RL v3.

Runs the Stage 1 Cold-Start SFT checkpoint (``g1_sft_v3``) through the authentic
multi-turn Hermes tool loop with ``n=K`` stochastic rollouts per prompt
(default ``K=8, temperature=0.8``), and retains strictly **informative** prompts
satisfying ``0 < pass@K < 1`` (i.e., ``1 <= correct_rollouts <= K - 1``).

This eliminates:
- Trivial all-correct synthetic templates (``K/K``) that produce zero GRPO/DAPO
  advantage gradient and waste rollout compute.
- Unsolvable/noisy dead prompts (``0/K``) that produce zero reward signal.

Every RL step then concentrates 100% of its gradient on hard ChartQA cases and
challenging Synthetic cases where tool-use strategy actually determines success.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_HINT = Path(__file__).resolve().parents[2]
if str(_REPO_HINT) not in sys.path:
    sys.path.insert(0, str(_REPO_HINT))

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import SYSTEM_PROMPT_ZOOM_CALC
from examples.vistool_trainer.eval_v2_benchmark import (
    _EvalAgentData,
    _exec_tool_call,
    _load_tool_schemas,
    _load_turn1_image,
    parse_hermes_tool_call,
)
from verl.experimental.agent_loop.tools.calculator_tool import CalculatorTool
from verl.experimental.agent_loop.tools.chart_vision_tool import ImageCropZoomTool
from verl.experimental.reward_loop.reward_score.chartqa_vcot import compute_score


def main() -> None:
    import datasets
    import pandas as pd
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description="Offline Pass@K purification of the VisTool-RL v3 training pool.")
    parser.add_argument("--model-path", required=True, help="Stage 1 SFT checkpoint (e.g. g1_sft_v3).")
    parser.add_argument("--chartqa-train-parquet", required=True)
    parser.add_argument("--synthetic-train-parquet", required=True)
    parser.add_argument("--chartqa-dev-parquet", required=True)
    parser.add_argument("--synthetic-dev-parquet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tool-config-path", default="examples/vistool_trainer/configs/chart_v2_tools.yaml")
    parser.add_argument("--chat-template-path", default="examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2")
    parser.add_argument("--max-chartqa-candidates", type=int, default=1600)
    parser.add_argument("--max-synthetic-candidates", type=int, default=1000)
    parser.add_argument("--pass-k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-model-len", type=int, default=4608)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--val-each", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _align_row(rec: dict[str, Any]) -> dict[str, Any]:
        ei = dict(rec["extra_info"])
        clean_ei = {
            "split": str(ei.get("split", "")),
            "index": int(ei.get("index", 0)),
            "id": str(ei.get("id", "")),
            "chart_id": str(ei.get("chart_id", "")),
            "source": str(ei.get("source", "")),
            "question": str(ei.get("question", "")),
            "answer": str(ei.get("answer", "")),
            "orig_image_path": str(ei.get("orig_image_path", "")),
            "orig_size": [int(v) for v in ei.get("orig_size", [0, 0])],
            "thumb_size": [int(v) for v in ei.get("thumb_size", [0, 0])],
            "need_tools_kwargs": True,
            "tools_kwargs": ei["tools_kwargs"],
        }
        return {
            "data_source": "chartqa_v2",
            "agent_name": "tool_agent",
            "prompt": list(rec["prompt"]),
            "images": list(rec["images"]),
            "ability": "chart_visual_reasoning",
            "reward_model": dict(rec["reward_model"]),
            "extra_info": clean_ei,
        }

    df_c = pd.read_parquet(args.chartqa_train_parquet)
    df_c = df_c.sample(n=min(args.max_chartqa_candidates, len(df_c)), random_state=args.seed)
    df_s = pd.read_parquet(args.synthetic_train_parquet)
    if len(df_s) > args.max_synthetic_candidates:
        df_s = df_s.sample(n=args.max_synthetic_candidates, random_state=args.seed)

    cand_rows = [_align_row(r) for r in df_c.to_dict(orient="records")] + [
        _align_row(r) for r in df_s.to_dict(orient="records")
    ]
    print(f"[Pass@{args.pass_k} Filter] Total candidates: {len(cand_rows)} (ChartQA={len(df_c)}, Synthetic={len(df_s)})", flush=True)

    chat_tpl = Path(args.chat_template_path).read_text(encoding="utf-8")
    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.chat_template = chat_tpl
    processor.tokenizer.chat_template = chat_tpl
    tool_schemas = _load_tool_schemas(Path(args.tool_config_path), disabled=set())

    llm_kwargs = dict(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=args.enforce_eager,
        limit_mm_per_prompt={"image": 3},
    )
    try:
        llm = LLM(**llm_kwargs, mm_encoder_attn_backend="TORCH_SDPA", attention_backend="TRITON_ATTN")
    except TypeError:
        llm = LLM(**llm_kwargs)

    calc_tool = CalculatorTool(config={"type": "native", "max_expr_len": 256, "valid_tool_reward": 0.0})
    zoom_tool = ImageCropZoomTool(
        config={
            "type": "native",
            "coord_space": "pixel",
            "crop_from_raw_image": True,
            "min_output_side": 224,
            "bbox_pad_ratio": 0.08,
            "perturbation": "none",
            "valid_tool_reward": 0.0,
        }
    )
    zoom_tool.name = "zoom_in"

    t0 = time.time()
    # Process in chunks to keep RAM bounded on L4/A100 while maintaining full GPU utilization.
    chunk_size = 256
    kept_rows: list[dict[str, Any]] = []
    stats_by_domain: dict[str, Counter] = {"chartqa": Counter(), "synthetic": Counter()}
    per_prompt_pass: list[dict[str, Any]] = []

    for chunk_start in range(0, len(cand_rows), chunk_size):
        chunk = cand_rows[chunk_start : chunk_start + chunk_size]
        # Turn 1: batched n=K generation per prompt (shares visual prefill across all K rollouts!)
        turn1_inputs = []
        turn1_imgs = []
        for row in chunk:
            im0 = _load_turn1_image(row, use_high_res=False)
            turn1_imgs.append(im0)
            q = str(row["extra_info"]["question"]).strip()
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_ZOOM_CALC},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Question: {q}"}]},
            ]
            pstr = processor.apply_chat_template(msgs, tools=tool_schemas, tokenize=False, add_generation_prompt=True)
            if chunk_start == 0 and len(turn1_inputs) == 0:
                assert "<tools>" in pstr, "Pass@K filter chat template failed to render <tools>!"
            turn1_inputs.append({"prompt": pstr, "multi_modal_data": {"image": im0}})

        sp_t1 = SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, n=args.pass_k)
        outs_t1 = llm.generate(turn1_inputs, sampling_params=sp_t1, use_tqdm=True)

        # Build K rollout states per prompt in this chunk.
        rollouts: list[dict[str, Any]] = []
        for p_idx, (row, im0, out) in enumerate(zip(chunk, turn1_imgs, outs_t1, strict=True)):
            q = str(row["extra_info"]["question"]).strip()
            for k_idx, completion in enumerate(out.outputs):
                rollouts.append(
                    {
                        "p_idx": p_idx,
                        "k_idx": k_idx,
                        "row": row,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT_ZOOM_CALC},
                            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Question: {q}"}]},
                        ],
                        "images": [im0],
                        "agent_data": _EvalAgentData(image_data=[im0]),
                        "transcript": [],
                        "pending_text": completion.text,
                        "done": False,
                    }
                )

        async def _apply_tools(indices: list[int], texts: list[str], turn_idx: int) -> None:
            for r_i, text in zip(indices, texts, strict=True):
                st = rollouts[r_i]
                st["transcript"].append(text)
                if turn_idx >= args.max_turns - 1:
                    st["messages"].append({"role": "assistant", "content": text})
                    st["done"] = True
                    continue
                parsed = parse_hermes_tool_call(text)
                if parsed is None:
                    st["messages"].append({"role": "assistant", "content": text})
                    st["done"] = True
                    continue
                tname, targs, perr = parsed
                if perr is not None:
                    st["messages"].append({"role": "assistant", "content": text})
                    st["messages"].append({"role": "tool", "content": perr})
                    continue
                resp_text, resp_img, _ = await _exec_tool_call(
                    tool_name=tname,
                    tool_args=targs,
                    calc_tool=calc_tool,
                    zoom_tool=zoom_tool,
                    row=st["row"],
                    agent_data=st["agent_data"],
                    disabled=set(),
                )
                st["messages"].append({"role": "assistant", "content": text})
                if resp_img is not None:
                    st["images"].append(resp_img)
                    st["messages"].append(
                        {"role": "tool", "content": [{"type": "image"}, {"type": "text", "text": resp_text}]}
                    )
                else:
                    st["messages"].append({"role": "tool", "content": resp_text})

        # Apply turn-1 tool calls
        asyncio.run(_apply_tools(list(range(len(rollouts))), [r["pending_text"] for r in rollouts], 0))

        # Run remaining turns (turns 2..max_turns) only on active tool-calling rollouts
        sp_next = SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, n=1)
        for turn_idx in range(1, args.max_turns):
            active = [i for i, st in enumerate(rollouts) if not st["done"]]
            if not active:
                break
            nxt_inputs = []
            for i in active:
                st = rollouts[i]
                pstr = processor.apply_chat_template(
                    st["messages"], tools=tool_schemas, tokenize=False, add_generation_prompt=True
                )
                imgs = st["images"]
                nxt_inputs.append({"prompt": pstr, "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
            outs_nxt = llm.generate(nxt_inputs, sampling_params=sp_next, use_tqdm=True)
            asyncio.run(_apply_tools(active, [o.outputs[0].text for o in outs_nxt], turn_idx))

        # Score each prompt's K rollouts
        correct_counts = [0] * len(chunk)
        tool_counts = [0] * len(chunk)
        for st in rollouts:
            pi = st["p_idx"]
            gt = st["row"]["reward_model"]["ground_truth"]
            sc = compute_score("\n".join(st["transcript"]), gt, extra_info=st["agent_data"].extra_fields)
            if sc["acc"] >= 0.5:
                correct_counts[pi] += 1
            if sc["tool_valid"] >= 0.5:
                tool_counts[pi] += 1

        for pi, row in enumerate(chunk):
            c = correct_counts[pi]
            src = str(row["extra_info"].get("source", ""))
            dom = "synthetic" if src.startswith("synthetic") else "chartqa"
            stats_by_domain[dom]["total"] += 1
            if c == 0:
                stats_by_domain[dom]["all_wrong_0"] += 1
            elif c == args.pass_k:
                stats_by_domain[dom]["all_right_k"] += 1
            else:
                stats_by_domain[dom]["kept_mixed"] += 1
                kept_rows.append(row)
            per_prompt_pass.append(
                {
                    "id": row["extra_info"]["id"],
                    "domain": dom,
                    "source": src,
                    "correct": c,
                    "pass_k": args.pass_k,
                    "tool_valid_rollouts": tool_counts[pi],
                }
            )
        print(
            f"[Pass@{args.pass_k} Filter] Progress {min(len(cand_rows), chunk_start + chunk_size)}/{len(cand_rows)} "
            f"| kept={len(kept_rows)} | elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    random.Random(args.seed).shuffle(kept_rows)
    assert kept_rows, "Pass@K filter kept 0 rows!"
    datasets.Dataset.from_list(kept_rows).to_parquet(str(out_dir / "train.parquet"))

    df_c_val = pd.read_parquet(args.chartqa_dev_parquet).iloc[: args.val_each]
    df_s_val = pd.read_parquet(args.synthetic_dev_parquet).iloc[: args.val_each]
    val_rows = [_align_row(r) for r in df_c_val.to_dict(orient="records")] + [
        _align_row(r) for r in df_s_val.to_dict(orient="records")
    ]
    datasets.Dataset.from_list(val_rows).to_parquet(str(out_dir / "val.parquet"))

    report = {
        "model_path": args.model_path,
        "pass_k": args.pass_k,
        "temperature": args.temperature,
        "total_candidates": len(cand_rows),
        "kept_train_rows": len(kept_rows),
        "keep_rate": round(len(kept_rows) / max(1, len(cand_rows)), 4),
        "val_rows": len(val_rows),
        "elapsed_s": round(time.time() - t0, 1),
        "by_domain": {k: dict(v) for k, v in stats_by_domain.items()},
    }
    (out_dir / "passk_filter_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
