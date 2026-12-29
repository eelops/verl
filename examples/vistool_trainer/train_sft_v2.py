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

"""Stage 1 Cold-Start Multi-Turn Multimodal Tool SFT for VisTool-RL 2.0.

Builds a balanced multi-turn trajectory dataset (Direct, Calculator, High-Res Zoom,
and Zoom -> Calculator) from synthetic high-res charts + real ChartQA train rows,
formats conversations with ``qwen_vl_tool_chat_template.jinja2`` and the exact
``chart_v2_tools.yaml`` tool schemas, masks loss strictly to assistant tokens
(including ``<tool_call>`` turns and ``<|im_end|>``), trains a LoRA adapter on
``Qwen2.5-VL-3B-Instruct`` with frozen vision tower, and merges into a standalone
Hugging Face checkpoint ready for ``verl`` multi-turn DAPO / MR.DAPO RL.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from PIL import Image

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import (
    SYSTEM_PROMPT_ZOOM_CALC,
    downsample_image_bytes,
)
from examples.vistool_trainer.eval_v2_benchmark import SYSTEM_PROMPT_DIRECT
from verl.experimental.agent_loop.tools.chart_vision_tool import apply_crop_and_zoom


def mask_assistant_only_labels(
    input_ids: list[int],
    *,
    im_start_id: int,
    im_end_id: int,
    assistant_prefix_ids: list[int],
) -> list[int]:
    """Return labels with ``-100`` everywhere except assistant turn contents + closing ``<|im_end|>``.

    In Qwen2.5-VL ChatML, each assistant turn begins with the sequence
    ``[im_start_id, *assistant_prefix_ids]`` (typically ``<|im_start|>assistant\\n``)
    and terminates at the next ``im_end_id``.
    """
    n = len(input_ids)
    labels = [-100] * n
    header = [im_start_id] + list(assistant_prefix_ids)
    hlen = len(header)
    i = 0
    while i < n:
        if i + hlen <= n and input_ids[i : i + hlen] == header:
            j = i + hlen
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


def _load_tool_schemas(tool_yaml_path: Path) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(tool_yaml_path.read_text(encoding="utf-8"))
    schemas = []
    for entry in cfg.get("tools", []):
        if "tool_schema" in entry:
            schemas.append(entry["tool_schema"])
    return schemas


def _normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure user messages convert ``<image>`` placeholder to structured multimodal list."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content")
        if role == "user" and isinstance(content, str) and "<image>" in content:
            parts = content.split("<image>")
            structured: list[dict[str, Any]] = []
            for idx, part in enumerate(parts):
                if idx > 0:
                    structured.append({"type": "image"})
                if part.strip():
                    structured.append({"type": "text", "text": part.strip()})
            out.append({"role": role, "content": structured})
        else:
            out.append(msg)
    return out


def _resolve_chartqa_oracle_box(extra_info: dict[str, Any], orig_size: tuple[int, int]) -> Optional[list[int]]:
    question_l = str(extra_info.get("question", "")).lower()
    boxes: list[tuple[float, float, float, float]] = []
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
                        boxes.append((float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])))
                    except (KeyError, TypeError, ValueError):
                        continue
    if not boxes:
        return None
    w, h = orig_size
    pad = 24.0
    x1 = max(0, int(round(min(b[0] for b in boxes) - pad)))
    y1 = max(0, int(round(min(b[1] for b in boxes) - pad)))
    x2 = min(w, int(round(max(b[2] for b in boxes) + pad)))
    y2 = min(h, int(round(max(b[3] for b in boxes) + pad)))
    if (x2 - x1) < 28 or (y2 - y1) < 28:
        return None
    if ((x2 - x1) * (y2 - y1)) / max(1.0, float(w * h)) >= 0.90:
        return None
    return [x1, y1, x2, y2]


def _scale_box_px(box: list[int], orig_size: tuple[int, int], thumb_size: tuple[int, int]) -> list[int]:
    sx = thumb_size[0] / float(orig_size[0])
    sy = thumb_size[1] / float(orig_size[1])
    return [
        int(round(box[0] * sx)),
        int(round(box[1] * sy)),
        int(round(box[2] * sx)),
        int(round(box[3] * sy)),
    ]


@dataclass
class SFTExample:
    messages: list[dict[str, Any]]
    raw_image_path: str
    thumb_scale: float
    crop_bbox_orig: Optional[list[int]]
    traj_type: str
    source: str


def build_mixed_sft_examples(
    *,
    synthetic_sft_jsonl: Optional[Path],
    chartqa_train_parquet: Optional[Path],
    chartqa_calc_sft_jsonl: Optional[Path] = None,
    max_synthetic: int = 650,
    max_chartqa_direct: int = 140,
    max_chartqa_zoom: int = 260,
    max_chartqa_zoom_calc: int = 180,
    max_chartqa_calc: int = 70,
    thumb_scale: float = 0.35,
    direct_highres: bool = False,
    seed: int = 42,
) -> list[SFTExample]:
    """Assemble a balanced multi-turn SFT corpus (or matched High-Res Direct baseline) from synthetic + ChartQA train."""
    rng = random.Random(seed)
    examples: list[SFTExample] = []
    used_chartqa_ids: set[str] = set()

    def _to_direct_highres_messages(question: str, answer_text: str) -> list[dict[str, Any]]:
        return _normalize_messages_for_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT_DIRECT},
                {"role": "user", "content": f"<image>\nQuestion: {question}"},
                {"role": "assistant", "content": f"FINAL ANSWER: {answer_text}. TERMINATE"},
            ]
        )

    def _extract_qa_from_messages(msgs: list[dict[str, Any]]) -> tuple[str, str]:
        q_text = ""
        a_text = ""
        for m in msgs:
            if m.get("role") == "user" and not q_text:
                c = m.get("content", "")
                if isinstance(c, str):
                    q_text = c.replace("<image>", "").strip()
                elif isinstance(c, list):
                    q_text = " ".join(p.get("text", "") for p in c if isinstance(p, dict)).strip()
                if q_text.lower().startswith("question:"):
                    q_text = q_text[len("question:") :].strip()
            if m.get("role") == "assistant" and isinstance(m.get("content"), str) and "FINAL ANSWER:" in m["content"]:
                tail = m["content"].split("FINAL ANSWER:", 1)[1].strip()
                if tail.upper().endswith("TERMINATE"):
                    tail = tail[: -len("TERMINATE")].strip()
                a_text = tail.rstrip(".").strip()
        return q_text, a_text

    if synthetic_sft_jsonl and synthetic_sft_jsonl.is_file():
        raw_lines = [json.loads(line) for line in synthetic_sft_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(raw_lines)
        for rec in raw_lines[:max_synthetic]:
            ttype = rec.get("traj_type", "direct")
            if direct_highres:
                q_t, a_t = _extract_qa_from_messages(rec["messages"])
                msgs = _to_direct_highres_messages(q_t, a_t)
                crop_box = None
                out_type = "highres_direct"
            else:
                msgs = _normalize_messages_for_template(rec["messages"])
                crop_box = rec.get("target_bbox") if ttype in ("zoom", "zoom_calc") else None
                out_type = ttype
            examples.append(
                SFTExample(
                    messages=msgs,
                    raw_image_path=str(rec["raw_image_path"]),
                    thumb_scale=1.0 if direct_highres else thumb_scale,
                    crop_bbox_orig=[int(v) for v in crop_box] if crop_box else None,
                    traj_type=out_type,
                    source="synthetic",
                )
            )

    if chartqa_calc_sft_jsonl and chartqa_calc_sft_jsonl.is_file():
        calc_lines = [
            json.loads(line) for line in chartqa_calc_sft_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        rng.shuffle(calc_lines)
        n_zc = 0
        n_c = 0
        for rec in calc_lines:
            ttype = str(rec.get("traj_type", "calc"))
            if ttype == "zoom_calc" and n_zc >= max_chartqa_zoom_calc:
                continue
            if ttype == "calc" and n_c >= max_chartqa_calc:
                continue
            if ttype not in ("zoom_calc", "calc"):
                continue
            raw_p = str(rec.get("raw_image_path", ""))
            if not raw_p or not os.path.isfile(raw_p):
                continue
            if rec.get("id"):
                used_chartqa_ids.add(str(rec["id"]))
            if direct_highres:
                q_t, a_t = _extract_qa_from_messages(rec["messages"])
                msgs = _to_direct_highres_messages(q_t, a_t)
                crop_box = None
                out_type = "highres_direct"
            else:
                msgs = _normalize_messages_for_template(rec["messages"])
                crop_box = rec.get("target_bbox") if ttype == "zoom_calc" else None
                out_type = ttype
            examples.append(
                SFTExample(
                    messages=msgs,
                    raw_image_path=raw_p,
                    thumb_scale=1.0 if direct_highres else thumb_scale,
                    crop_bbox_orig=[int(v) for v in crop_box] if crop_box else None,
                    traj_type=out_type,
                    source="chartqa",
                )
            )
            if ttype == "zoom_calc":
                n_zc += 1
            else:
                n_c += 1

    if chartqa_train_parquet and chartqa_train_parquet.is_file():
        import pandas as pd

        df = pd.read_parquet(chartqa_train_parquet)
        indices = list(range(len(df)))
        rng.shuffle(indices)
        n_direct = 0
        n_zoom = 0
        for idx in indices:
            if n_direct >= max_chartqa_direct and n_zoom >= max_chartqa_zoom:
                break
            row = df.iloc[idx]
            extra = row["extra_info"]
            rid = str(extra.get("id", ""))
            if rid and rid in used_chartqa_ids:
                continue
            orig_path = str(extra.get("orig_image_path", "") or "").strip()
            if not orig_path or not os.path.isfile(orig_path):
                continue
            question = str(extra.get("question", "")).strip()
            gt = str(row["reward_model"]["ground_truth"]).strip()
            if not question or not gt:
                continue
            orig_size = tuple(int(v) for v in extra["orig_size"])
            thumb_size = tuple(int(v) for v in extra["thumb_size"])
            ans_display = gt.replace("|||", "||")

            oracle_box = _resolve_chartqa_oracle_box(extra, orig_size)
            if oracle_box is not None and n_zoom < max_chartqa_zoom:
                if direct_highres:
                    msgs = _to_direct_highres_messages(question, ans_display)
                    crop_box = None
                    out_type = "highres_direct"
                else:
                    thumb_box = _scale_box_px(oracle_box, orig_size, thumb_size)
                    msgs = _normalize_messages_for_template(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT_ZOOM_CALC},
                            {"role": "user", "content": f"<image>\nQuestion: {question}"},
                            {
                                "role": "assistant",
                                "content": "Let me zoom in on the relevant region of the chart to read the exact value.",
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
                            {"role": "assistant", "content": f"FINAL ANSWER: {ans_display}. TERMINATE"},
                        ]
                    )
                    crop_box = oracle_box
                    out_type = "zoom"
                examples.append(
                    SFTExample(
                        messages=msgs,
                        raw_image_path=orig_path,
                        thumb_scale=1.0 if direct_highres else thumb_scale,
                        crop_bbox_orig=crop_box,
                        traj_type=out_type,
                        source="chartqa",
                    )
                )
                n_zoom += 1
            elif n_direct < max_chartqa_direct:
                if direct_highres:
                    msgs = _to_direct_highres_messages(question, ans_display)
                    out_type = "highres_direct"
                else:
                    msgs = _normalize_messages_for_template(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT_ZOOM_CALC},
                            {"role": "user", "content": f"<image>\nQuestion: {question}"},
                            {"role": "assistant", "content": f"FINAL ANSWER: {ans_display}. TERMINATE"},
                        ]
                    )
                    out_type = "direct"
                examples.append(
                    SFTExample(
                        messages=msgs,
                        raw_image_path=orig_path,
                        thumb_scale=1.0 if direct_highres else thumb_scale,
                        crop_bbox_orig=None,
                        traj_type=out_type,
                        source="chartqa",
                    )
                )
                n_direct += 1

    rng.shuffle(examples)
    return examples


def materialize_example_images(ex: SFTExample) -> list[Image.Image]:
    """Load the turn-1 downsampled thumbnail and (if needed) the high-res cropped tool image."""
    raw_bytes = Path(ex.raw_image_path).read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as hi_im:
        hi_rgb = hi_im.convert("RGB")
        orig_size = hi_rgb.size
    thumb_bytes, _ = downsample_image_bytes(raw_bytes, orig_size, thumb_scale=ex.thumb_scale)
    with Image.open(io.BytesIO(thumb_bytes)) as th_im:
        thumb_rgb = th_im.convert("RGB")

    imgs = [thumb_rgb]
    if ex.crop_bbox_orig is not None:
        cropped, ok, _ = apply_crop_and_zoom(
            hi_rgb, ex.crop_bbox_orig, coord_space="pixel", min_output_side=224, bbox_pad_ratio=0.08
        )
        if not ok or cropped is None:
            # Fallback safe center crop so multimodal placeholder count always matches 2 images.
            w, h = hi_rgb.size
            cropped = hi_rgb.crop((w // 6, h // 6, (5 * w) // 6, (5 * h) // 6))
        imgs.append(cropped)
    return imgs


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description="Stage 1 Cold-start Multimodal Multi-turn Tool SFT.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True, help="Merged HF checkpoint directory.")
    parser.add_argument("--synthetic-sft-jsonl", default="")
    parser.add_argument("--chartqa-train-parquet", default="")
    parser.add_argument("--chartqa-calc-sft-jsonl", default="", help="Verified ChartQA zoom_calc & calc JSONL.")
    parser.add_argument("--tool-config-path", default="examples/vistool_trainer/configs/chart_v2_tools.yaml")
    parser.add_argument("--chat-template-path", default="examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2")
    parser.add_argument("--max-synthetic", type=int, default=650)
    parser.add_argument("--max-chartqa-direct", type=int, default=140)
    parser.add_argument("--max-chartqa-zoom", type=int, default=260)
    parser.add_argument("--max-chartqa-zoom-calc", type=int, default=180)
    parser.add_argument("--max-chartqa-calc", type=int, default=70)
    parser.add_argument("--thumb-scale", type=float, default=0.35)
    parser.add_argument("--direct-highres", action="store_true", help="Train matched High-Res Direct baseline (no tools).")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=9e-5)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=3584)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard cap for smoke/early stop (0 = full epochs).")
    parser.add_argument(
        "--early-stop-loss",
        type=float,
        default=0.0,
        help="Optional rolling-window loss threshold for gentle early stopping (e.g. 0.20; 0 disables).",
    )
    parser.add_argument("--early-stop-window", type=int, default=10)
    parser.add_argument("--min-steps", type=int, default=80, help="Minimum optimizer steps before early-stop can fire.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-json", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    examples = build_mixed_sft_examples(
        synthetic_sft_jsonl=Path(args.synthetic_sft_jsonl) if args.synthetic_sft_jsonl else None,
        chartqa_train_parquet=Path(args.chartqa_train_parquet) if args.chartqa_train_parquet else None,
        chartqa_calc_sft_jsonl=Path(args.chartqa_calc_sft_jsonl) if args.chartqa_calc_sft_jsonl else None,
        max_synthetic=args.max_synthetic,
        max_chartqa_direct=args.max_chartqa_direct,
        max_chartqa_zoom=args.max_chartqa_zoom,
        max_chartqa_zoom_calc=args.max_chartqa_zoom_calc,
        max_chartqa_calc=args.max_chartqa_calc,
        thumb_scale=args.thumb_scale,
        direct_highres=args.direct_highres,
        seed=args.seed,
    )
    assert examples, "No SFT examples constructed!"
    counts: dict[str, int] = {}
    for ex in examples:
        k = f"{ex.source}:{ex.traj_type}"
        counts[k] = counts.get(k, 0) + 1
    print(f"[SFT Data] total={len(examples)} breakdown={json.dumps(counts, sort_keys=True)}", flush=True)

    tool_schemas = [] if args.direct_highres else _load_tool_schemas(Path(args.tool_config_path))
    chat_template = Path(args.chat_template_path).read_text(encoding="utf-8")

    processor = AutoProcessor.from_pretrained(args.model_path)
    # transformers 5.x reads processor.chat_template (ignoring tokenizer.chat_template); set both.
    processor.chat_template = chat_template
    processor.tokenizer.chat_template = chat_template

    tok = processor.tokenizer
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    assistant_prefix_ids = tok.encode("assistant\n", add_special_tokens=False)
    print(
        f"[SFT Masking] im_start={im_start_id} im_end={im_end_id} assistant_prefix={assistant_prefix_ids}",
        flush=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Freeze vision tower (consistent with RL FSDP freeze_vision_tower=True).
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    total_micro_steps = len(examples) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    warmup_steps = max(1, int(total_opt_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_count = 0
    accum_loss = 0.0
    loss_history: list[dict[str, float]] = []
    skipped_overlong = 0
    verified_tool_image = False
    early_stopped = False
    t0 = time.time()

    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.Random(args.seed + epoch).shuffle(order)
        with ThreadPoolExecutor(max_workers=2) as img_pool:
            prefetched = img_pool.submit(materialize_example_images, examples[order[0]]) if order else None
            for pos, idx in enumerate(order):
                if (args.max_steps > 0 and opt_step >= args.max_steps) or early_stopped:
                    break
                ex = examples[idx]
                imgs = prefetched.result() if prefetched is not None else materialize_example_images(ex)
                if pos + 1 < len(order):
                    prefetched = img_pool.submit(materialize_example_images, examples[order[pos + 1]])
                else:
                    prefetched = None
                rendered = processor.apply_chat_template(
                    ex.messages,
                    tools=tool_schemas if tool_schemas else None,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                if (not args.direct_highres) and ex.traj_type != "direct" and not verified_tool_image:
                    assert "<tools>" in rendered and "<tool_call>" in rendered and "<tool_response>" in rendered, (
                        f"Chat template failed to render tool tags for traj={ex.traj_type}! "
                        f"has_tools={'<tools>' in rendered}, has_call={'<tool_call>' in rendered}, "
                        f"has_resp={'<tool_response>' in rendered}"
                    )
                batch = processor(text=[rendered], images=imgs, return_tensors="pt")
                seq_len = int(batch["input_ids"].shape[1])
                if seq_len > args.max_seq_len:
                    skipped_overlong += 1
                    continue

                ids_list = batch["input_ids"][0].tolist()
                labels_list = mask_assistant_only_labels(
                    ids_list,
                    im_start_id=im_start_id,
                    im_end_id=im_end_id,
                    assistant_prefix_ids=assistant_prefix_ids,
                )
                sup_tokens = sum(1 for v in labels_list if v != -100)
                if sup_tokens == 0:
                    continue

                if len(imgs) == 2 and not verified_tool_image:
                    print(
                        f"[SFT Smoke Check] Verified multi-turn tool-image sample: "
                        f"traj={ex.traj_type} images=2 seq_len={seq_len} supervised_tokens={sup_tokens}",
                        flush=True,
                    )
                    verified_tool_image = True

                batch_gpu = {
                    k: (v.to("cuda:0", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda:0"))
                    for k, v in batch.items()
                }
                batch_gpu["labels"] = torch.tensor([labels_list], dtype=torch.long, device="cuda:0")

                outputs = model(**batch_gpu)
                loss = outputs.loss / float(args.grad_accum)
                loss.backward()
                accum_loss += float(outputs.loss.detach().item())
                accum_count += 1

                if accum_count >= args.grad_accum:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1
                    mean_loss = accum_loss / float(accum_count)
                    cur_lr = float(scheduler.get_last_lr()[0])
                    loss_history.append({"step": opt_step, "loss": mean_loss, "grad_norm": grad_norm, "lr": cur_lr})
                    if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                        print(
                            f"[SFT] step={opt_step}/{total_opt_steps} epoch={epoch+1} "
                            f"loss={mean_loss:.4f} grad_norm={grad_norm:.3f} lr={cur_lr:.2e} "
                            f"peak_vram={peak_gb:.2f}GB elapsed={time.time()-t0:.1f}s",
                            flush=True,
                        )
                    accum_count = 0
                    accum_loss = 0.0
                    if (
                        args.early_stop_loss > 0.0
                        and opt_step >= args.min_steps
                        and len(loss_history) >= args.early_stop_window
                    ):
                        rolling = float(
                            np.mean([h["loss"] for h in loss_history[-args.early_stop_window :]])
                        )
                        if rolling <= args.early_stop_loss:
                            print(
                                f"[SFT Early Stop] step={opt_step} rolling_{args.early_stop_window}_loss="
                                f"{rolling:.4f} <= {args.early_stop_loss:.4f}; stopping gently to preserve RL entropy.",
                                flush=True,
                            )
                            early_stopped = True
                            break

        if (args.max_steps > 0 and opt_step >= args.max_steps) or early_stopped:
            break

    if accum_count > 0 and (args.max_steps == 0 or opt_step < args.max_steps) and not early_stopped:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SFT] Merging LoRA adapter into standalone HF checkpoint at {out_dir} ...", flush=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))

    summary = {
        "model_path": args.model_path,
        "output_dir": str(out_dir),
        "direct_highres": bool(args.direct_highres),
        "lr": float(args.lr),
        "num_examples": len(examples),
        "breakdown": counts,
        "opt_steps": opt_step,
        "early_stopped": bool(early_stopped),
        "early_stop_loss": float(args.early_stop_loss),
        "skipped_overlong": skipped_overlong,
        "verified_tool_image": verified_tool_image,
        "elapsed_s": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_history"}, indent=2))
    if args.metrics_json:
        mp = Path(args.metrics_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
