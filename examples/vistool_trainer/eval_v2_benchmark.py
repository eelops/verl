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

"""Unified multi-turn benchmark evaluator for VisTool-RL 2.0 (Tables 1, 2 & 3).

Runs authentic multi-turn Hermes ``<tool_call>`` inference with vLLM on any HF
checkpoint (G0 Base, G1 SFT, G2 SFT+DAPO, G3 SFT+MR.DAPO), executing real
``CalculatorTool`` and high-res ``ImageCropZoomTool`` calls up to ``max_turns``,
and reports:
- Table 1 (Accuracy): ``acc``, ``format_ok``, ``acc_given_format_ok``
- Table 2 (Tool Behavior): ``tool_valid_rate``, ``calc_use_rate``, ``zoom_use_rate``,
  ``zoom_to_calc_chain_rate``, ``invalid_call_rate``, ``direct_answer_rate``
- Table 3 (Efficiency): ``avg_visual_tokens``, ``avg_tool_calls``, ``avg_turns``,
  ``avg_latency_s``
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from PIL import Image

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import (
    SYSTEM_PROMPT_CALC,
    SYSTEM_PROMPT_ZOOM_CALC,
    estimate_qwen_vl_tokens,
)
from verl.experimental.agent_loop.tools.calculator_tool import CalculatorTool
from verl.experimental.agent_loop.tools.chart_vision_tool import ImageCropZoomTool
from verl.experimental.reward_loop.reward_score.chartqa_vcot import compute_score

SYSTEM_PROMPT_ZOOM_ONLY = (
    "You are an expert visual chart analyst. Answer the user's question accurately based on the chart image. "
    "When numbers, labels, bars, or subplots are small or dense, call `zoom_in` with pixel coordinates "
    "`[x1, y1, x2, y2]` on the current image to inspect the high-resolution local region. If the answer is "
    "already clear, answer directly without calling unnecessary tools. Always end your final response with "
    "`FINAL ANSWER: <answer>. TERMINATE` (separate multiple answers with `||`)."
)

SYSTEM_PROMPT_DIRECT = (
    "You are an expert visual chart analyst. Answer the user's question accurately based on the chart image. "
    "Always end your final response with `FINAL ANSWER: <answer>. TERMINATE` (separate multiple answers with `||`)."
)


def select_system_prompt(mode: str, disabled: set[str]) -> str:
    """Choose a system prompt that mentions ONLY the enabled tools (zero prompt/schema mismatch in ablations)."""
    if mode != "agent":
        return SYSTEM_PROMPT_DIRECT
    zoom_on = ("zoom_in" not in disabled) and ("crop_and_zoom" not in disabled)
    calc_on = "calculator" not in disabled
    if zoom_on and calc_on:
        return SYSTEM_PROMPT_ZOOM_CALC
    if zoom_on:
        return SYSTEM_PROMPT_ZOOM_ONLY
    if calc_on:
        return SYSTEM_PROMPT_CALC
    return SYSTEM_PROMPT_DIRECT

_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)


def parse_hermes_tool_call(text: str) -> Optional[tuple[str, Any, Optional[str]]]:
    """Extract the first ``<tool_call>...</tool_call>`` JSON object from assistant text.

    Returns ``(tool_name, arguments, parse_error)`` or ``None`` if no ``<tool_call>``
    tag is present.
    """
    m = _HERMES_TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return ("__invalid_json__", None, f"Invalid tool JSON: {exc.msg}")
    if not isinstance(obj, dict) or "name" not in obj:
        return ("__invalid_schema__", None, "Tool call JSON must be an object with 'name'.")
    name = str(obj.get("name", "")).strip()
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return (name, args, None)


@dataclass
class _EvalAgentData:
    image_data: list[Image.Image] = field(default_factory=list)
    extra_fields: dict[str, Any] = field(default_factory=dict)


def _load_turn1_image(row: dict[str, Any], *, use_high_res: bool = False) -> Image.Image:
    if use_high_res:
        extra = row.get("extra_info") or {}
        orig_path = str(extra.get("orig_image_path", "") or "").strip()
        if orig_path and os.path.isfile(orig_path):
            with Image.open(orig_path) as im:
                return im.convert("RGB")
    imgs = row["images"]
    item = imgs[0]
    raw = item["bytes"] if isinstance(item, dict) else item
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _load_tool_schemas(tool_yaml: Path, *, disabled: set[str]) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(tool_yaml.read_text(encoding="utf-8"))
    out = []
    for entry in cfg.get("tools", []):
        schema = entry.get("tool_schema")
        if not schema:
            continue
        name = schema.get("function", {}).get("name", "")
        if name in disabled:
            continue
        out.append(schema)
    return out


async def _exec_tool_call(
    *,
    tool_name: str,
    tool_args: Any,
    calc_tool: CalculatorTool,
    zoom_tool: ImageCropZoomTool,
    row: dict[str, Any],
    agent_data: _EvalAgentData,
    disabled: set[str],
) -> tuple[str, Optional[Image.Image], bool]:
    if tool_name in disabled:
        agent_data.extra_fields["vistool_total_calls"] = int(agent_data.extra_fields.get("vistool_total_calls", 0)) + 1
        return f"Tool '{tool_name}' is disabled in this evaluation.", None, False

    if tool_name == "calculator":
        iid, _ = await calc_tool.create()
        try:
            resp, _, meta = await calc_tool.execute(iid, tool_args, agent_data=agent_data)
            return resp.text or "", None, bool(meta.get("tool_valid", False))
        finally:
            await calc_tool.release(iid)

    if tool_name in ("zoom_in", "crop_and_zoom"):
        extra = row.get("extra_info") or {}
        orig_sz = extra.get("orig_size")
        thumb_sz = extra.get("thumb_size")
        create_kw = {
            "raw_image_path": extra.get("orig_image_path", ""),
            "orig_size": [int(v) for v in orig_sz] if (orig_sz is not None and len(orig_sz) == 2) else None,
            "thumb_size": [int(v) for v in thumb_sz] if (thumb_sz is not None and len(thumb_sz) == 2) else None,
        }
        iid, _ = await zoom_tool.create(create_kwargs=create_kw)
        try:
            resp, _, meta = await zoom_tool.execute(iid, tool_args if isinstance(tool_args, dict) else {}, agent_data=agent_data)
            img = resp.image[0] if (resp.image and len(resp.image) > 0) else None
            return resp.text or "", img, bool(meta.get("tool_valid", False))
        finally:
            await zoom_tool.release(iid)

    agent_data.extra_fields["vistool_total_calls"] = int(agent_data.extra_fields.get("vistool_total_calls", 0)) + 1
    return f"Unknown tool '{tool_name}'.", None, False


def main() -> None:
    import pandas as pd
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description="Evaluate VisTool-RL 2.0 checkpoints on multi-turn benchmarks.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--mode", choices=["agent", "high_res_direct", "thumb_direct"], default="agent")
    parser.add_argument("--disable-tools", nargs="*", default=[], help="Optional tools to disable for ablation.")
    parser.add_argument("--tool-config-path", default="examples/vistool_trainer/configs/chart_v2_tools.yaml")
    parser.add_argument("--chat-template-path", default="examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.data_path)
    if args.max_samples > 0 and len(df) > args.max_samples:
        df = df.iloc[: args.max_samples].reset_index(drop=True)
    rows = df.to_dict(orient="records")
    disabled = set(args.disable_tools)
    if args.mode != "agent":
        disabled.update({"calculator", "zoom_in", "crop_and_zoom"})

    chat_tpl = Path(args.chat_template_path).read_text(encoding="utf-8")
    processor = AutoProcessor.from_pretrained(args.model_path)
    # transformers 5.x reads processor.chat_template (ignoring tokenizer.chat_template); set both.
    processor.chat_template = chat_tpl
    processor.tokenizer.chat_template = chat_tpl
    tool_schemas = [] if args.mode != "agent" else _load_tool_schemas(Path(args.tool_config_path), disabled=disabled)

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
        try:
            llm = LLM(**llm_kwargs, mm_encoder_attn_backend="TORCH_SDPA")
        except TypeError:
            llm = LLM(**llm_kwargs)
    sampling = SamplingParams(temperature=0.0, max_tokens=512)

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

    use_hi = args.mode == "high_res_direct"
    sys_prompt = select_system_prompt(args.mode, disabled)
    for dis_name in disabled:
        assert dis_name not in sys_prompt, f"Disabled tool {dis_name!r} leaked into system prompt!"
        assert all(s.get("function", {}).get("name") != dis_name for s in tool_schemas), (
            f"Disabled tool {dis_name!r} leaked into tool_schemas!"
        )

    states: list[dict[str, Any]] = []
    for row in rows:
        im0 = _load_turn1_image(row, use_high_res=use_hi)
        q = str((row.get("extra_info") or {}).get("question", "")).strip()
        effective_agent = args.mode == "agent" and len(tool_schemas) > 0
        suffix = "" if effective_agent else "\nEnd your response with `FINAL ANSWER: <answer>. TERMINATE`."
        states.append(
            {
                "row": row,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Question: {q}{suffix}"}]},
                ],
                "images": [im0],
                "visual_tokens": estimate_qwen_vl_tokens(im0.size),
                "agent_data": _EvalAgentData(image_data=[im0]),
                "turns": 0,
                "done": False,
                "transcript": [],
                "parsed_tool_calls": [],
            }
        )

    t0 = time.time()
    effective_agent_mode = args.mode == "agent" and len(tool_schemas) > 0
    max_turns = 1 if not effective_agent_mode else args.max_turns

    async def _run_turn_tools(active_indices: list[int], outputs_text: list[str], turn_idx: int) -> None:
        for idx, text in zip(active_indices, outputs_text, strict=True):
            st = states[idx]
            st["turns"] += 1
            st["transcript"].append(text)
            if turn_idx >= max_turns - 1 or not effective_agent_mode:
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
                st["agent_data"].extra_fields["vistool_total_calls"] = (
                    int(st["agent_data"].extra_fields.get("vistool_total_calls", 0)) + 1
                )
                st["parsed_tool_calls"].append(
                    {
                        "turn": turn_idx + 1,
                        "name": tname,
                        "arguments": targs,
                        "bbox_2d": None,
                        "expression": None,
                        "valid": False,
                        "error": perr,
                        "tool_response": perr,
                    }
                )
                st["messages"].append({"role": "assistant", "content": text})
                st["messages"].append({"role": "tool", "content": perr})
                continue

            resp_text, resp_img, is_valid = await _exec_tool_call(
                tool_name=tname,
                tool_args=targs,
                calc_tool=calc_tool,
                zoom_tool=zoom_tool,
                row=st["row"],
                agent_data=st["agent_data"],
                disabled=disabled,
            )
            bbox_val = targs.get("bbox_2d") if isinstance(targs, dict) else None
            expr_val = targs.get("expression") if isinstance(targs, dict) else None
            st["parsed_tool_calls"].append(
                {
                    "turn": turn_idx + 1,
                    "name": tname,
                    "arguments": targs if isinstance(targs, (dict, list, str, int, float, bool)) or targs is None else str(targs),
                    "bbox_2d": bbox_val,
                    "expression": expr_val,
                    "valid": bool(is_valid),
                    "error": None if is_valid else resp_text[:300],
                    "tool_response": resp_text[:300],
                }
            )
            st["messages"].append({"role": "assistant", "content": text})
            if resp_img is not None:
                st["images"].append(resp_img)
                st["visual_tokens"] += estimate_qwen_vl_tokens(resp_img.size)
                st["messages"].append(
                    {
                        "role": "tool",
                        "content": [{"type": "image"}, {"type": "text", "text": resp_text}],
                    }
                )
            else:
                st["messages"].append({"role": "tool", "content": resp_text})

    for turn_idx in range(max_turns):
        active_indices = [i for i, st in enumerate(states) if not st["done"]]
        if not active_indices:
            break
        vllm_inputs = []
        for i in active_indices:
            st = states[i]
            prompt_str = processor.apply_chat_template(
                st["messages"],
                tools=tool_schemas if tool_schemas else None,
                tokenize=False,
                add_generation_prompt=True,
            )
            if turn_idx == 0 and i == active_indices[0] and args.mode == "agent" and tool_schemas:
                assert "<tools>" in prompt_str, "Chat template did not render <tools> block in agent eval!"
            imgs = st["images"]
            vllm_inputs.append({"prompt": prompt_str, "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
        outs = llm.generate(vllm_inputs, sampling_params=sampling, use_tqdm=True)
        texts = [o.outputs[0].text for o in outs]
        asyncio.run(_run_turn_tools(active_indices, texts, turn_idx))

    total_time = time.time() - t0
    accs, fmts, valids, calcs, zooms, chains, invalids, directs, total_calls, vtoks, turns = (
        [], [], [], [], [], [], [], [], [], [], []
    )
    per_sample: list[dict[str, Any]] = []
    for st in states:
        gt = st["row"]["reward_model"]["ground_truth"]
        extra = dict(st["row"].get("extra_info") or {})
        extra.update(st["agent_data"].extra_fields)
        extra["num_turns"] = st["turns"]
        full_sol = "\n".join(st["transcript"])
        sc = compute_score(full_sol, gt, extra_info=extra, invalid_tool_penalty=0.10, tool_cost_penalty=0.0)
        accs.append(sc["acc"])
        fmts.append(sc["format_reward"])
        valids.append(sc["tool_valid"])
        calcs.append(1.0 if sc["calc_valid_calls"] > 0 else 0.0)
        zooms.append(1.0 if sc["zoom_valid_calls"] > 0 else 0.0)
        chains.append(sc["multi_tool_chain"])
        invalids.append(1.0 if sc["tool_invalid_calls"] > 0 else 0.0)
        directs.append(1.0 if sc["tool_total_calls"] == 0 else 0.0)
        total_calls.append(sc["tool_total_calls"])
        vtoks.append(st["visual_tokens"])
        turns.append(st["turns"])
        orig_sz_raw = extra.get("orig_size")
        thumb_sz_raw = extra.get("thumb_size")
        per_sample.append(
            {
                "id": str(extra.get("id", "")),
                "chart_id": str(extra.get("chart_id", "")),
                "source": str(extra.get("source", "")),
                "question": str(extra.get("question", "")),
                "ground_truth": str(gt),
                "orig_size": [int(v) for v in orig_sz_raw] if (orig_sz_raw is not None and len(orig_sz_raw) == 2) else None,
                "thumb_size": [int(v) for v in thumb_sz_raw] if (thumb_sz_raw is not None and len(thumb_sz_raw) == 2) else None,
                "acc": sc["acc"],
                "format_ok": sc["format_reward"],
                "tool_total_calls": sc["tool_total_calls"],
                "tool_valid_calls": sc["tool_valid_calls"],
                "tool_invalid_calls": sc["tool_invalid_calls"],
                "tool_names": sc["tool_names"],
                "visual_tokens": st["visual_tokens"],
                "turns": st["turns"],
                "response_text": full_sol,
                "turns_text": list(st["transcript"]),
                "parsed_tool_calls": st["parsed_tool_calls"],
            }
        )

    fmt_accs = [a for a, f in zip(accs, fmts, strict=True) if f >= 0.5]
    total_tool_attempts = sum(total_calls)
    total_valid_attempts = sum(p["tool_valid_calls"] for p in per_sample)
    summary = {
        "label": args.label or f"{Path(args.model_path).name}_{args.mode}",
        "model_path": args.model_path,
        "data_path": args.data_path,
        "mode": args.mode,
        "disabled_tools": sorted(disabled),
        "n_samples": len(states),
        "acc": float(np.mean(accs)),
        "format_ok": float(np.mean(fmts)),
        "acc_given_format_ok": float(np.mean(fmt_accs)) if fmt_accs else None,
        "tool_call_legal_rate": (
            float(total_valid_attempts / total_tool_attempts) if total_tool_attempts > 0 else None
        ),
        "tool_valid_traj_rate": float(np.mean(valids)),
        "calc_use_rate": float(np.mean(calcs)),
        "zoom_use_rate": float(np.mean(zooms)),
        "zoom_to_calc_chain_rate": float(np.mean(chains)),
        "invalid_call_traj_rate": float(np.mean(invalids)),
        "direct_answer_rate": float(np.mean(directs)),
        "avg_tool_calls": float(np.mean(total_calls)),
        "avg_visual_tokens": float(np.mean(vtoks)),
        "avg_turns": float(np.mean(turns)),
        "total_time_s": round(total_time, 2),
        "throughput_s_per_sample": round(total_time / max(1, len(states)), 4),
        "avg_latency_s": round(total_time / max(1, len(states)), 4),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "samples": per_sample}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation report to {out_p}")


if __name__ == "__main__":
    main()
