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

"""Preprocess ChartQA-VCoT annotations into verl V1 multi-turn tool-calling Parquet files.

Reads ``train.jsonl`` / ``val.jsonl`` / ``test.jsonl`` from either a directory
or ``train_chartqa_vcot.zip`` and converts each example into the standard
``ToolAgentLoop`` schema:
- ``prompt``: OpenAI-style chat messages using Qwen2.5-VL native ``<tool_call>``
  instructions (fixing legacy column/row vs x_values/y_values template mismatch).
- ``images``: list of ``{"bytes": ...}`` payloads.
- ``reward_model``: ``{"style": "rule", "ground_truth": ...}``.
- ``extra_info.tools_kwargs``: passes ``x_values_bbox``, ``y_values_bbox`` as
  deterministic JSON-object strings (avoiding PyArrow struct inference failures
  on heterogeneous chart labels or empty maps), and original image size
  ``orig_size=[W, H]`` for affine alignment under ``smart_resize``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Optional

import datasets
from PIL import Image

SYSTEM_PROMPT = (
    "You are an expert visual chart analyst. Answer the user's question accurately based on the chart image. "
    "When bars, lines, or values are dense or easy to misread, call `focus_chart_region` (using labels listed "
    "in the prompt) or `crop_and_zoom` (using pixel coordinates [x1, y1, x2, y2] on the current image) to inspect "
    "the target region visually before answering. If the answer is already unambiguous, answer directly without "
    "calling unnecessary tools. Always end your final response with `FINAL ANSWER: <answer>. TERMINATE` "
    "(separate multiple answers with `||`)."
)


def build_bbox_map(values: Any, bboxes: Any) -> dict[str, dict[str, Any]]:
    """Pair axis label names with their original-image bounding box dicts."""
    if isinstance(bboxes, dict):
        return {str(k): v for k, v in bboxes.items() if isinstance(v, dict)}
    if not isinstance(values, list) or not isinstance(bboxes, list):
        return {}
    return {str(v): b for v, b in zip(values, bboxes, strict=False) if isinstance(b, dict)}


def format_ground_truth(answer: Any) -> str:
    """Normalize single or multi-item ChartQA answers into ``|||``-separated string."""
    if isinstance(answer, list):
        return "|||".join(str(a).strip() for a in answer if str(a).strip())
    return str(answer or "").strip()


def build_user_prompt(record: dict[str, Any]) -> str:
    """Build a clean user prompt aligned with actual ``x_values`` / ``y_values`` metadata."""
    question = str(record.get("question", "")).strip()
    x_values = record.get("x_values") or []
    y_values = record.get("y_values") or []

    axis_hints: list[str] = []
    if x_values:
        axis_hints.append(f"Available x-axis labels: {x_values}")
    if y_values:
        axis_hints.append(f"Available y-axis labels: {y_values}")

    hint_block = "\n".join(axis_hints)
    if hint_block:
        return f"<image>\nQuestion: {question}\n{hint_block}"
    return f"<image>\nQuestion: {question}"


def build_verl_record(
    record: dict[str, Any],
    *,
    image_bytes: bytes,
    orig_size: tuple[int, int],
    split: str,
    idx: int,
    data_source: str = "chartqa_vcot",
    agent_name: str = "tool_agent",
) -> dict[str, Any]:
    """Build one verl V1 ``RLHFDataset`` / ``ToolAgentLoop`` row dictionary."""
    ground_truth = format_ground_truth(record.get("answer"))
    x_bbox_map = build_bbox_map(record.get("x_values", []), record.get("x_values_bbox", []))
    y_bbox_map = build_bbox_map(record.get("y_values", []), record.get("y_values_bbox", []))

    return {
        "data_source": data_source,
        "agent_name": agent_name,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(record)},
        ],
        "images": [{"bytes": image_bytes}],
        "ability": "chart_visual_reasoning",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "split": split,
            "index": idx,
            "id": str(record.get("id", idx)),
            "source": str(record.get("source", "")),
            "question": str(record.get("question", "")),
            "answer": ground_truth,
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "focus_chart_region": {
                    "create_kwargs": {
                        "x_values_bbox": json.dumps(x_bbox_map, ensure_ascii=False, sort_keys=True),
                        "y_values_bbox": json.dumps(y_bbox_map, ensure_ascii=False, sort_keys=True),
                        "orig_size": [int(orig_size[0]), int(orig_size[1])],
                    }
                },
            },
        },
    }


def _load_split_records(input_path: Path, split: str) -> list[dict[str, Any]]:
    """Load ``<split>.jsonl`` from either a zip archive or an extracted directory."""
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


def _resolve_image_bytes(
    image_rel: str,
    image_root: Optional[Path],
    *,
    dry_run_synthetic: bool = False,
) -> tuple[bytes, tuple[int, int]]:
    """Read image bytes and ``(width, height)`` from disk or synthesize a placeholder for dry runs."""
    if dry_run_synthetic:
        buf = io.BytesIO()
        img = Image.new("RGB", (800, 660), color=(255, 255, 255))
        img.save(buf, format="PNG")
        return buf.getvalue(), (800, 660)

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
                return raw, img.size

    raise FileNotFoundError(f"ChartQA image not found for {image_rel!r}; searched {candidates}")


def main() -> None:
    """CLI entrypoint to generate verl V1 Parquet splits for ChartQA-VCoT."""
    parser = argparse.ArgumentParser(description="Preprocess ChartQA-VCoT to verl V1 multi-turn tool Parquet.")
    parser.add_argument("--input-path", required=True, help="Path to train_chartqa_vcot.zip or extracted folder.")
    parser.add_argument("--image-root", default=None, help="Root folder containing ChartQA Dataset PNG images.")
    parser.add_argument("--local-save-dir", default="~/data/chartqa_vcot_multiturn_w_tool", help="Output directory.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to export.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap per split (0 = all).")
    parser.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Use synthetic 800x660 PNG placeholders when raw ChartQA images are not yet downloaded.",
    )
    args = parser.parse_args()

    input_path = Path(os.path.expanduser(args.input_path))
    image_root = Path(os.path.expanduser(args.image_root)) if args.image_root else None
    save_dir = Path(os.path.expanduser(args.local_save_dir))
    save_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        raw_records = _load_split_records(input_path, split)
        if args.max_samples > 0:
            raw_records = raw_records[: args.max_samples]

        rows = []
        for idx, rec in enumerate(raw_records):
            img_bytes, orig_size = _resolve_image_bytes(
                str(rec.get("image", "")),
                image_root,
                dry_run_synthetic=args.dry_run_synthetic,
            )
            rows.append(
                build_verl_record(
                    rec,
                    image_bytes=img_bytes,
                    orig_size=orig_size,
                    split=split,
                    idx=idx,
                )
            )

        out_path = save_dir / f"{split}.parquet"
        datasets.Dataset.from_list(rows).to_parquet(str(out_path))
        print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
