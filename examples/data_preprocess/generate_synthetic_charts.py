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

"""Programmatic Matplotlib chart generator for VisTool-RL 2.0 (RLVR + SFT).

Generates high-resolution dense charts (grouped bar, dense multi-line,
dual-axis, and 2x2 multi-subplot) with ground-truth numeric tables, exact
arithmetic expressions, and exact target pixel bounding boxes for:
- Stage 0 oracle potential verification (``calc_oracle`` and ``zoom_oracle``)
- Stage 1 cold-start SFT trajectories (direct, calc, zoom, zoom_calc)
- Stage 2 multi-turn RLVR training & chart/seed-isolated dev/test evaluation
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import (
    SYSTEM_PROMPT_CALC,
    SYSTEM_PROMPT_ZOOM_CALC,
    downsample_image_bytes,
    estimate_qwen_vl_tokens,
)

DOMAINS = [
    ("Quarterly Revenue ($M)", ["Alpha", "Beta", "Gamma", "Delta"]),
    ("Energy Output (GWh)", ["Solar", "Wind", "Hydro", "Nuclear"]),
    ("Unit Shipments (k)", ["North", "South", "East", "West"]),
    ("Cloud Requests (M)", ["Search", "Ads", "Video", "Storage"]),
    ("Manufacturing Yield (t)", ["Plant A", "Plant B", "Plant C", "Plant D"]),
]

YEARS = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]


def _axes_bbox_px(fig: plt.Figure, ax: plt.Axes) -> list[int]:
    """Return ``[x1, y1, x2, y2]`` pixel bbox of ``ax`` in top-left image coordinates."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    bb = ax.get_window_extent(renderer=fig.canvas.get_renderer())
    x1 = max(0, int(round(bb.x0)) - 24)
    x2 = min(w, int(round(bb.x1)) + 24)
    y1 = max(0, int(round(h - bb.y1)) - 28)
    y2 = min(h, int(round(h - bb.y0)) + 28)
    return [x1, y1, x2, y2]


def _render_grouped_bar(rng: random.Random, save_path: Path) -> dict[str, Any]:
    title, series_names = rng.choice(DOMAINS)
    cats = YEARS[: rng.randint(5, 7)]
    values = {s: [round(rng.uniform(120.0, 980.0), 1) for _ in cats] for s in series_names}

    fig, ax = plt.subplots(figsize=(14, 9.8), dpi=100)
    x = np.arange(len(cats))
    width = 0.19
    for idx, s in enumerate(series_names):
        offset = (idx - (len(series_names) - 1) / 2.0) * width
        bars = ax.bar(x + offset, values[s], width=width, label=s)
        for bar, val in zip(bars, values[s], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=45,
            )

    ax.set_title(f"{title} by Year", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylabel(title, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.set_ylim(0, max(max(v) for v in values.values()) * 1.18)
    fig.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    # Pick two adjacent years and one series for a percentage-change or ratio calculation.
    target_series = rng.choice(series_names)
    yi = rng.randint(0, len(cats) - 2)
    y1_lbl, y2_lbl = cats[yi], cats[yi + 1]
    v1, v2 = values[target_series][yi], values[target_series][yi + 1]

    # Compute exact pixel box around the two target bars.
    p0 = ax.transData.transform((yi - 0.55, 0))
    p1 = ax.transData.transform((yi + 1.55, max(v1, v2) * 1.14))
    target_bbox = [
        max(0, int(round(p0[0])) - 15),
        max(0, int(round(h - p1[1])) - 20),
        min(w, int(round(p1[0])) + 15),
        min(h, int(round(h - p0[1])) + 35),
    ]

    fig.savefig(save_path, format="png", dpi=100)
    plt.close(fig)

    q_kind = rng.choice(["pct_change", "mean_two", "sum_series", "direct_max"])
    if q_kind == "pct_change":
        expr = f"({v2} - {v1}) / {v1} * 100"
        ans = f"{(v2 - v1) / v1 * 100.0:.2f}%"
        question = (
            f"What is the percentage change in {target_series} from {y1_lbl} to {y2_lbl}? "
            f"(Give the signed percentage, e.g. 12.34% or -5.67%.)"
        )
        traj_type = "zoom_calc"
    elif q_kind == "mean_two":
        s2 = rng.choice([s for s in series_names if s != target_series])
        u1 = values[s2][yi]
        expr = f"({v1} + {u1}) / 2"
        ans = f"{(v1 + u1) / 2.0:.2f}"
        question = f"What is the average of {target_series} and {s2} in {y1_lbl}?"
        traj_type = "calc"
    elif q_kind == "sum_series":
        vals_y = [values[s][yi] for s in series_names]
        expr = " + ".join(str(x) for x in vals_y)
        ans = f"{sum(vals_y):.1f}"
        question = f"What is the total sum across all four series in {y1_lbl}?"
        traj_type = "zoom_calc"
    else:
        max_idx = int(np.argmax(values[target_series]))
        expr = ""
        ans = cats[max_idx]
        question = f"Which year has the highest value for {target_series}?"
        traj_type = "direct"

    return {
        "chart_type": "grouped_bar",
        "question": question,
        "answer": ans,
        "oracle_expression": expr,
        "target_bbox": target_bbox,
        "traj_type": traj_type,
        "orig_size": [w, h],
    }


def _render_multi_subplot(rng: random.Random, save_path: Path) -> dict[str, Any]:
    title, panels = rng.choice(DOMAINS)
    cats = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.8), dpi=100)
    flat_axes = list(axes.flat)
    panel_data: dict[str, list[float]] = {}
    panel_bboxes: dict[str, list[int]] = {}

    for ax, pname in zip(flat_axes, panels, strict=True):
        vals = [round(rng.uniform(45.0, 490.0), 1) for _ in cats]
        panel_data[pname] = vals
        ax.plot(cats, vals, marker="o", linewidth=1.8)
        for xi, val in enumerate(vals):
            ax.text(xi, val + 10, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_title(f"Panel: {pname}", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_ylim(0, max(vals) * 1.22)

    fig.suptitle(f"{title} — 4-Panel Breakdown", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    for ax, pname in zip(flat_axes, panels, strict=True):
        panel_bboxes[pname] = _axes_bbox_px(fig, ax)

    fig.savefig(save_path, format="png", dpi=100)
    plt.close(fig)

    target_panel = rng.choice(panels)
    vals = panel_data[target_panel]
    target_bbox = panel_bboxes[target_panel]
    q_kind = rng.choice(["zoom_lookup", "zoom_pct", "zoom_sum"])
    if q_kind == "zoom_lookup":
        qi = rng.randint(0, len(cats) - 1)
        expr = ""
        ans = f"{vals[qi]:.1f}"
        question = f"In Panel {target_panel}, what is the exact value in {cats[qi]}?"
        traj_type = "zoom"
    elif q_kind == "zoom_pct":
        q1, q2 = 0, len(cats) - 1
        expr = f"({vals[q2]} - {vals[q1]}) / {vals[q1]} * 100"
        ans = f"{(vals[q2] - vals[q1]) / vals[q1] * 100.0:.2f}%"
        question = f"In Panel {target_panel}, what is the percentage change from {cats[q1]} to {cats[q2]}?"
        traj_type = "zoom_calc"
    else:
        expr = " + ".join(str(x) for x in vals[:3])
        ans = f"{sum(vals[:3]):.1f}"
        question = f"In Panel {target_panel}, what is the sum of {cats[0]}, {cats[1]}, and {cats[2]}?"
        traj_type = "zoom_calc"

    return {
        "chart_type": "multi_subplot",
        "question": question,
        "answer": ans,
        "oracle_expression": expr,
        "target_bbox": target_bbox,
        "traj_type": traj_type,
        "orig_size": [w, h],
    }


def _render_dense_line(rng: random.Random, save_path: Path) -> dict[str, Any]:
    title, series_names = rng.choice(DOMAINS)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    chosen = series_names[:3]
    data = {s: [round(rng.uniform(80.0, 620.0), 1) for _ in months] for s in chosen}

    fig, ax = plt.subplots(figsize=(14, 9.8), dpi=100)
    for s in chosen:
        ax.plot(months, data[s], marker="s", linewidth=2.0, label=s)
        for xi, val in enumerate(data[s]):
            ax.text(xi, val + 7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_title(f"Monthly {title}", fontsize=14, fontweight="bold")
    ax.set_ylabel(title, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, max(max(v) for v in data.values()) * 1.18)
    fig.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    s1, s2 = rng.sample(chosen, 2)
    mi = rng.randint(0, len(months) - 1)
    v1, v2 = data[s1][mi], data[s2][mi]
    p0 = ax.transData.transform((max(0, mi - 1.2), 0))
    p1 = ax.transData.transform((min(len(months) - 1, mi + 1.2), max(v1, v2) * 1.15))
    target_bbox = [
        max(0, int(round(p0[0])) - 20),
        max(0, int(round(h - p1[1])) - 20),
        min(w, int(round(p1[0])) + 20),
        min(h, int(round(h - p0[1])) + 30),
    ]

    fig.savefig(save_path, format="png", dpi=100)
    plt.close(fig)

    q_kind = rng.choice(["ratio_pct", "diff", "direct_series"])
    if q_kind == "ratio_pct":
        expr = f"{v1} / ({v1} + {v2}) * 100"
        ans = f"{v1 / (v1 + v2) * 100.0:.2f}%"
        question = f"In {months[mi]}, what percentage of the combined {s1} + {s2} total comes from {s1}?"
        traj_type = "zoom_calc"
    elif q_kind == "diff":
        expr = f"{v1} - {v2}"
        ans = f"{v1 - v2:.1f}"
        question = f"In {months[mi]}, what is {s1} minus {s2}?"
        traj_type = "calc"
    else:
        best_s = max(chosen, key=lambda s: data[s][mi])
        expr = ""
        ans = best_s
        question = f"Which series has the highest value in {months[mi]}?"
        traj_type = "direct"

    return {
        "chart_type": "dense_line",
        "question": question,
        "answer": ans,
        "oracle_expression": expr,
        "target_bbox": target_bbox,
        "traj_type": traj_type,
        "orig_size": [w, h],
    }


def _scale_box(box: list[int], orig_size: tuple[int, int], thumb_size: tuple[int, int]) -> list[int]:
    sx = thumb_size[0] / float(orig_size[0])
    sy = thumb_size[1] / float(orig_size[1])
    return [
        int(round(box[0] * sx)),
        int(round(box[1] * sy)),
        int(round(box[2] * sx)),
        int(round(box[3] * sy)),
    ]


def build_sft_trace(meta: dict[str, Any], *, thumb_size: tuple[int, int], tool_mode: str) -> dict[str, Any]:
    """Synthesize a clean multi-turn SFT conversation matching Qwen2.5-VL Hermes tool format."""
    orig_size = (int(meta["orig_size"][0]), int(meta["orig_size"][1]))
    thumb_box = _scale_box(meta["target_bbox"], orig_size, thumb_size)
    system_prompt = SYSTEM_PROMPT_ZOOM_CALC if tool_mode == "zoom_calc" else SYSTEM_PROMPT_CALC
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"<image>\nQuestion: {meta['question']}"},
    ]

    traj_type = meta["traj_type"]
    if tool_mode == "calc" and traj_type in ("zoom", "zoom_calc"):
        traj_type = "calc" if meta["oracle_expression"] else "direct"

    if traj_type in ("zoom", "zoom_calc"):
        messages.append(
            {
                "role": "assistant",
                "content": "Let me zoom into the relevant chart region to read the exact numbers.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "zoom_in",
                            "arguments": {"bbox_2d": thumb_box, "label": meta["chart_type"]},
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Cropped high-resolution region {meta['target_bbox']}."},
                ],
            }
        )

    if traj_type in ("calc", "zoom_calc") and meta["oracle_expression"]:
        expr = meta["oracle_expression"]
        val_clean = meta["answer"].rstrip("%")
        messages.append(
            {
                "role": "assistant",
                "content": "Now I will use the calculator to compute the exact answer.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "calculator", "arguments": {"expression": expr}},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": json.dumps({"expression": expr, "result": val_clean}, ensure_ascii=False),
            }
        )

    messages.append(
        {
            "role": "assistant",
            "content": f"FINAL ANSWER: {meta['answer']}. TERMINATE",
        }
    )

    return {
        "id": meta["id"],
        "chart_id": meta["chart_id"],
        "chart_type": meta["chart_type"],
        "traj_type": traj_type,
        "raw_image_path": meta["raw_image_path"],
        "target_bbox": meta["target_bbox"],
        "thumb_bbox": thumb_box,
        "messages": messages,
    }


def _generate_one_chart_item(args_tuple: tuple[Any, ...]) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    idx, split_name, img_dir_str, seed_val, tool_mode, thumb_scale, export_sft = args_tuple
    rng = random.Random(seed_val)
    renderers = [_render_grouped_bar, _render_multi_subplot, _render_dense_line]
    system_prompt = SYSTEM_PROMPT_ZOOM_CALC if tool_mode == "zoom_calc" else SYSTEM_PROMPT_CALC

    chart_id = f"syn_{split_name}_{idx:05d}"
    img_path = (Path(img_dir_str) / f"{chart_id}.png").resolve()
    renderer = renderers[idx % len(renderers)]
    meta = renderer(rng, img_path)
    meta["id"] = chart_id
    meta["chart_id"] = chart_id
    meta["raw_image_path"] = str(img_path)

    raw_bytes = img_path.read_bytes()
    orig_size = (int(meta["orig_size"][0]), int(meta["orig_size"][1]))
    thumb_bytes, thumb_size = downsample_image_bytes(raw_bytes, orig_size, thumb_scale=thumb_scale)

    extra_info: dict[str, Any] = {
        "split": split_name,
        "index": idx,
        "id": chart_id,
        "chart_id": chart_id,
        "source": f"synthetic_{meta['chart_type']}",
        "question": meta["question"],
        "answer": meta["answer"],
        "oracle_expression": meta["oracle_expression"],
        "target_bbox": meta["target_bbox"],
        "traj_type": meta["traj_type"],
        "orig_image_path": str(img_path),
        "orig_size": list(orig_size),
        "thumb_size": list(thumb_size),
    }

    if tool_mode == "zoom_calc":
        extra_info["need_tools_kwargs"] = True
        extra_info["tools_kwargs"] = {
            "zoom_in": {
                "create_kwargs": {
                    "raw_image_path": str(img_path),
                    "orig_size": list(orig_size),
                    "thumb_size": list(thumb_size),
                }
            }
        }
    else:
        extra_info["need_tools_kwargs"] = False

    rl_row = {
        "data_source": "chartqa_v2",
        "agent_name": "tool_agent",
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<image>\nQuestion: {meta['question']}"},
        ],
        "images": [{"bytes": thumb_bytes}],
        "ability": "chart_visual_reasoning",
        "reward_model": {"style": "rule", "ground_truth": meta["answer"]},
        "extra_info": extra_info,
    }
    sft_row = build_sft_trace(meta, thumb_size=thumb_size, tool_mode=tool_mode) if export_sft else None
    return rl_row, sft_row


def generate_split(
    split_name: str,
    count: int,
    *,
    out_dir: Path,
    seed: int,
    tool_mode: str,
    thumb_scale: float,
    export_sft: bool,
    num_workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    img_dir = out_dir / "images" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (idx, split_name, str(img_dir), seed + idx * 31 + 7, tool_mode, thumb_scale, export_sft)
        for idx in range(count)
    ]

    rl_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    if num_workers > 1 and count >= 8:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as pool:
            for rl_row, sft_row in pool.map(_generate_one_chart_item, tasks, chunksize=8):
                rl_rows.append(rl_row)
                if sft_row is not None:
                    sft_rows.append(sft_row)
    else:
        for task in tasks:
            rl_row, sft_row = _generate_one_chart_item(task)
            rl_rows.append(rl_row)
            if sft_row is not None:
                sft_rows.append(sft_row)

    return rl_rows, sft_rows


def main() -> None:
    import datasets

    parser = argparse.ArgumentParser(description="Generate synthetic high-res charts for VisTool-RL 2.0.")
    parser.add_argument("--output-dir", default="~/data/synthetic_charts_v2", help="Output folder.")
    parser.add_argument("--num-train", type=int, default=1200)
    parser.add_argument("--num-dev", type=int, default=600)
    parser.add_argument("--num-test", type=int, default=600)
    parser.add_argument("--tool-mode", choices=["calc", "zoom_calc"], default="zoom_calc")
    parser.add_argument("--thumb-scale", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--export-sft-trajectories", action="store_true")
    args = parser.parse_args()

    out_dir = Path(os.path.expanduser(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_offset, (split_name, n_rows) in enumerate(
        [("train", args.num_train), ("dev", args.num_dev), ("test", args.num_test)]
    ):
        if n_rows <= 0:
            continue
        rl_rows, sft_rows = generate_split(
            split_name,
            n_rows,
            out_dir=out_dir,
            seed=args.seed + split_offset * 100000,
            tool_mode=args.tool_mode,
            thumb_scale=args.thumb_scale,
            export_sft=args.export_sft_trajectories and split_name == "train",
            num_workers=args.num_workers,
        )
        out_parquet = out_dir / f"{split_name}.parquet"
        datasets.Dataset.from_list(rl_rows).to_parquet(str(out_parquet))
        if split_name == "dev":
            datasets.Dataset.from_list(rl_rows).to_parquet(str(out_dir / "val.parquet"))
        sample_orig = tuple(rl_rows[0]["extra_info"]["orig_size"])
        sample_thumb = tuple(rl_rows[0]["extra_info"]["thumb_size"])
        print(
            f"Wrote {len(rl_rows)} rows to {out_parquet} "
            f"(orig={sample_orig} ~{estimate_qwen_vl_tokens(sample_orig)} tok -> "
            f"thumb={sample_thumb} ~{estimate_qwen_vl_tokens(sample_thumb)} tok)"
        )
        if sft_rows:
            sft_jsonl = out_dir / "sft_trajectories.jsonl"
            with sft_jsonl.open("w", encoding="utf-8") as fp:
                for row in sft_rows:
                    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Wrote {len(sft_rows)} SFT trajectories to {sft_jsonl}")


if __name__ == "__main__":
    main()
