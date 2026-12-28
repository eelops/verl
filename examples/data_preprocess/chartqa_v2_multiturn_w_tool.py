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

"""Preprocess ChartQA-VCoT into VisTool-RL 2.0 multi-turn Parquet files.

Key upgrades over v1 (``chartqa_vcot_multiturn_w_tool.py``):
1. Drops ``focus_chart_region`` and removes pre-annotated axis label leaks from
   the user prompt so the deployed agent works on arbitrary unannotated charts.
2. Supports Phase 1 (``--tool-mode calc``) and Phase 2 (``--tool-mode zoom_calc``).
3. Supports explicit turn-1 image downsampling (``--thumb-scale < 1.0``) while
   keeping the original high-resolution image path + ``orig_size`` / ``thumb_size``
   in ``extra_info.tools_kwargs.zoom_in.create_kwargs`` so ``zoom_in`` genuinely
   recovers missing visual detail.
4. Supports strict chart-ID isolation (``--isolate-by-chart-id``) to build an
   unleaked ``dev`` split (>= 500 samples for Stage 0 statistical power) while
   keeping the official ``test`` split frozen for final reporting.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

SYSTEM_PROMPT_CALC = (
    "You are an expert visual chart analyst. Answer the user's question accurately based on the chart image. "
    "When the question requires arithmetic (such as sums, differences, averages, ratios, or percentage changes), "
    "read the exact numbers from the chart and call `calculator` with a clear arithmetic expression to avoid "
    "mental math errors. If the answer can be read directly without calculation, answer directly without calling "
    "unnecessary tools. Always end your final response with `FINAL ANSWER: <answer>. TERMINATE` "
    "(separate multiple answers with `||`)."
)

SYSTEM_PROMPT_ZOOM_CALC = (
    "You are an expert visual chart analyst. Answer the user's question accurately based on the chart image. "
    "When numbers, labels, bars, or subplots are small or dense, call `zoom_in` with pixel coordinates "
    "`[x1, y1, x2, y2]` on the current image to inspect the high-resolution local region. When arithmetic "
    "(such as sums, differences, averages, ratios, or percentage changes) is needed, call `calculator` with "
    "a clear expression. You may chain `zoom_in` followed by `calculator` when both are helpful. If the answer "
    "is already clear and needs no calculation, answer directly without calling unnecessary tools. Always end "
    "your final response with `FINAL ANSWER: <answer>. TERMINATE` (separate multiple answers with `||`)."
)


def _round_to_28(val: float, minimum: int = 112) -> int:
    return max(minimum, int(round(val / 28.0)) * 28)


def estimate_qwen_vl_tokens(size: tuple[int, int]) -> int:
    """Estimate Qwen2.5-VL visual patch tokens (28x28 spatial merge factor)."""
    w, h = size
    return int(math.ceil(w / 28.0) * math.ceil(h / 28.0))


def downsample_image_bytes(
    raw_bytes: bytes,
    orig_size: tuple[int, int],
    *,
    thumb_scale: float = 1.0,
    min_side: int = 112,
) -> tuple[bytes, tuple[int, int]]:
    """Explicitly downsample turn-1 image bytes when ``thumb_scale < 1.0``."""
    if thumb_scale >= 0.999:
        return raw_bytes, orig_size
    w, h = orig_size
    new_w = min(w, _round_to_28(w * thumb_scale, minimum=min_side))
    new_h = min(h, _round_to_28(h * thumb_scale, minimum=min_side))
    if (new_w, new_h) == (w, h):
        return raw_bytes, orig_size
    with Image.open(io.BytesIO(raw_bytes)) as img:
        resized = img.convert("RGB").resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        resized.save(buf, format="PNG")
        return buf.getvalue(), (new_w, new_h)


def build_bbox_map(values: Any, bboxes: Any) -> dict[str, dict[str, Any]]:
    if isinstance(bboxes, dict):
        return {str(k): v for k, v in bboxes.items() if isinstance(v, dict)}
    if not isinstance(values, list) or not isinstance(bboxes, list):
        return {}
    return {str(v): b for v, b in zip(values, bboxes, strict=False) if isinstance(b, dict)}


def format_ground_truth(answer: Any) -> str:
    if isinstance(answer, list):
        return "|||".join(str(a).strip() for a in answer if str(a).strip())
    return str(answer or "").strip()


def extract_chart_id(record: dict[str, Any]) -> str:
    """Extract a canonical chart identifier from the image path for leakage-free splitting."""
    image_rel = str(record.get("image", "")).strip()
    if image_rel:
        return Path(image_rel).stem
    return str(record.get("id", "unknown"))


def build_v2_record(
    record: dict[str, Any],
    *,
    image_bytes: bytes,
    orig_size: tuple[int, int],
    thumb_size: tuple[int, int],
    raw_image_path: str,
    split: str,
    idx: int,
    tool_mode: str = "calc",
    data_source: str = "chartqa_v2",
    agent_name: str = "tool_agent",
) -> dict[str, Any]:
    """Build one verl V1 ``ToolAgentLoop`` row for VisTool-RL 2.0."""
    question = str(record.get("question", "")).strip()
    ground_truth = format_ground_truth(record.get("answer"))
    system_prompt = SYSTEM_PROMPT_ZOOM_CALC if tool_mode == "zoom_calc" else SYSTEM_PROMPT_CALC

    x_bbox_map = build_bbox_map(record.get("x_values", []), record.get("x_values_bbox", []))
    y_bbox_map = build_bbox_map(record.get("y_values", []), record.get("y_values_bbox", []))

    extra_info: dict[str, Any] = {
        "split": split,
        "index": idx,
        "id": str(record.get("id", idx)),
        "chart_id": extract_chart_id(record),
        "source": str(record.get("source", "")),
        "question": question,
        "answer": ground_truth,
        "orig_image_path": raw_image_path,
        "orig_size": [int(orig_size[0]), int(orig_size[1])],
        "thumb_size": [int(thumb_size[0]), int(thumb_size[1])],
        # Stored solely for offline Stage 0 oracle evaluation / SFT synthesis; NOT exposed in prompt.
        "x_values_bbox_json": json.dumps(x_bbox_map, ensure_ascii=False, sort_keys=True),
        "y_values_bbox_json": json.dumps(y_bbox_map, ensure_ascii=False, sort_keys=True),
    }

    if tool_mode == "zoom_calc":
        extra_info["need_tools_kwargs"] = True
        extra_info["tools_kwargs"] = {
            "zoom_in": {
                "create_kwargs": {
                    "raw_image_path": raw_image_path,
                    "orig_size": [int(orig_size[0]), int(orig_size[1])],
                    "thumb_size": [int(thumb_size[0]), int(thumb_size[1])],
                }
            }
        }
    else:
        extra_info["need_tools_kwargs"] = False

    return {
        "data_source": data_source,
        "agent_name": agent_name,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<image>\nQuestion: {question}"},
        ],
        "images": [{"bytes": image_bytes}],
        "ability": "chart_visual_reasoning",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
    }


def _load_split_records(input_path: Path, split: str) -> list[dict[str, Any]]:
    if input_path.is_file() and input_path.suffix == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            target = next(
                (n for n in zf.namelist() if n.endswith(f"/{split}.jsonl") and not n.startswith("__MACOSX")),
                None,
            )
            if target is None:
                raise FileNotFoundError(f"{split}.jsonl not found inside {input_path}")
            with zf.open(target) as fp:
                return [json.loads(line.decode("utf-8")) for line in fp if line.strip()]

    jsonl_file = input_path / f"{split}.jsonl"
    if not jsonl_file.is_file():
        raise FileNotFoundError(f"Expected {jsonl_file}")
    with jsonl_file.open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def _resolve_image_file(
    image_rel: str,
    image_root: Optional[Path],
    *,
    dry_run_synthetic: bool = False,
) -> tuple[bytes, tuple[int, int], str]:
    if dry_run_synthetic:
        buf = io.BytesIO()
        img = Image.new("RGB", (800, 660), color=(255, 255, 255))
        img.save(buf, format="PNG")
        return buf.getvalue(), (800, 660), ""

    candidates: list[Path] = []
    if image_root is not None:
        candidates.append(image_root / image_rel)
        marker = "ChartQA/ChartQA Dataset/"
        if marker in image_rel:
            candidates.append(image_root / image_rel.split(marker, 1)[1])
    candidates.append(Path(image_rel))

    for cand in candidates:
        if cand.is_file():
            raw = cand.read_bytes()
            with Image.open(io.BytesIO(raw)) as img:
                return raw, img.size, str(cand.resolve())

    raise FileNotFoundError(f"ChartQA image not found for {image_rel!r}; searched {candidates}")


def isolate_train_dev_by_chart(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    *,
    target_dev_size: int = 600,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build strictly chart-ID-isolated ``train`` and ``dev`` splits without touching ``test``.

    Any chart appearing in ``test`` is excluded from ``train`` and ``dev``.
    Existing ``val`` charts are prioritized into ``dev``, then additional
    deterministic chart groups from ``train`` are moved to ``dev`` until
    ``len(dev) >= target_dev_size``.
    """
    test_charts = {extract_chart_id(r) for r in test_records}

    by_chart: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_chart_ids: set[str] = set()

    for rec in val_records:
        cid = extract_chart_id(rec)
        if cid in test_charts:
            continue
        by_chart[cid].append(rec)
        val_chart_ids.add(cid)

    for rec in train_records:
        cid = extract_chart_id(rec)
        if cid in test_charts:
            continue
        by_chart[cid].append(rec)

    dev_charts: set[str] = set(val_chart_ids)
    dev_count = sum(len(by_chart[c]) for c in dev_charts)

    remaining = [c for c in by_chart if c not in dev_charts]
    # Deterministic hash ordering so split assignment is stable across Python runs.
    remaining.sort(key=lambda c: hashlib.sha256(f"{seed}:{c}".encode("utf-8")).hexdigest())

    for cid in remaining:
        if dev_count >= target_dev_size:
            break
        dev_charts.add(cid)
        dev_count += len(by_chart[cid])

    new_dev: list[dict[str, Any]] = []
    new_train: list[dict[str, Any]] = []
    for cid in sorted(by_chart):
        if cid in dev_charts:
            new_dev.extend(by_chart[cid])
        else:
            new_train.extend(by_chart[cid])

    return new_train, new_dev


def main() -> None:
    import datasets

    parser = argparse.ArgumentParser(description="Preprocess ChartQA into VisTool-RL 2.0 verl V1 Parquet.")
    parser.add_argument("--input-path", required=True, help="Path to train_chartqa_vcot.zip or extracted directory.")
    parser.add_argument("--image-root", default=None, help="Root folder containing ChartQA Dataset PNG images.")
    parser.add_argument("--local-save-dir", default="~/data/chartqa_v2_calc", help="Output Parquet directory.")
    parser.add_argument(
        "--tool-mode",
        choices=["calc", "zoom_calc"],
        default="calc",
        help="Phase 1 ('calc') or Phase 2 ('zoom_calc').",
    )
    parser.add_argument(
        "--thumb-scale",
        type=float,
        default=1.0,
        help="Turn-1 image downsampling scale (e.g. 1.0 for calc, 0.33 or 0.5 for zoom_calc).",
    )
    parser.add_argument(
        "--isolate-by-chart-id",
        action="store_true",
        help="Build chart-ID-isolated train/dev splits (excluding test charts) for leakage-free dev eval.",
    )
    parser.add_argument(
        "--dev-size",
        type=int,
        default=600,
        help="Target minimum number of rows in isolated dev split (default 600 for >=83% power at 5pp).",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap per split (0 = all).")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Use synthetic 800x660 PNG placeholders.")
    args = parser.parse_args()

    input_path = Path(os.path.expanduser(args.input_path))
    image_root = Path(os.path.expanduser(args.image_root)) if args.image_root else None
    save_dir = Path(os.path.expanduser(args.local_save_dir))
    save_dir.mkdir(parents=True, exist_ok=True)

    train_raw = _load_split_records(input_path, "train")
    val_raw = _load_split_records(input_path, "val")
    test_raw = _load_split_records(input_path, "test")

    if args.isolate_by_chart_id:
        train_split, dev_split = isolate_train_dev_by_chart(
            train_raw, val_raw, test_raw, target_dev_size=args.dev_size
        )
        split_map = {"train": train_split, "val": dev_split, "dev": dev_split, "test": test_raw}
        train_charts = {extract_chart_id(r) for r in train_split}
        dev_charts = {extract_chart_id(r) for r in dev_split}
        test_charts = {extract_chart_id(r) for r in test_raw}
        assert train_charts.isdisjoint(dev_charts), "Chart leakage between train and dev!"
        assert train_charts.isdisjoint(test_charts), "Chart leakage between train and test!"
        assert dev_charts.isdisjoint(test_charts), "Chart leakage between dev and test!"
        print(
            f"[Chart-Isolated Splits] train={len(train_split)} ({len(train_charts)} charts) | "
            f"dev={len(dev_split)} ({len(dev_charts)} charts) | test={len(test_raw)} ({len(test_charts)} charts)"
        )
    else:
        split_map = {"train": train_raw, "val": val_raw, "test": test_raw}

    orig_tokens: list[int] = []
    thumb_tokens: list[int] = []

    for split_name, records in split_map.items():
        if args.max_samples > 0:
            records = records[: args.max_samples]
        rows = []
        for idx, rec in enumerate(records):
            raw_bytes, orig_size, raw_path = _resolve_image_file(
                str(rec.get("image", "")),
                image_root,
                dry_run_synthetic=args.dry_run_synthetic,
            )
            thumb_bytes, thumb_size = downsample_image_bytes(
                raw_bytes, orig_size, thumb_scale=args.thumb_scale
            )
            orig_tokens.append(estimate_qwen_vl_tokens(orig_size))
            thumb_tokens.append(estimate_qwen_vl_tokens(thumb_size))
            rows.append(
                build_v2_record(
                    rec,
                    image_bytes=thumb_bytes,
                    orig_size=orig_size,
                    thumb_size=thumb_size,
                    raw_image_path=raw_path,
                    split=split_name,
                    idx=idx,
                    tool_mode=args.tool_mode,
                )
            )

        out_path = save_dir / f"{split_name}.parquet"
        datasets.Dataset.from_list(rows).to_parquet(str(out_path))
        print(f"Wrote {len(rows)} rows to {out_path}")

    if orig_tokens:
        print(
            f"[Visual Tokens Est.] orig mean={np.mean(orig_tokens):.1f} p50={np.median(orig_tokens):.0f} "
            f"p90={np.percentile(orig_tokens, 90):.0f} | "
            f"turn1(scale={args.thumb_scale}) mean={np.mean(thumb_tokens):.1f} "
            f"p50={np.median(thumb_tokens):.0f} p90={np.percentile(thumb_tokens, 90):.0f}"
        )


if __name__ == "__main__":
    main()
