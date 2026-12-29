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

"""Visual manipulation tools for multi-turn multimodal RL ("Think with Images").

Provides two ``BaseTool`` implementations backed by a pure-function PIL sandbox:
- ``ChartFocusTool`` (``focus_chart_region``): highlights, boxes, or masks
  chart elements using original-image bounding boxes affinely aligned to
  ``qwen_vl_utils`` ``smart_resize`` dimensions.
- ``ImageCropZoomTool`` (``crop_and_zoom``): annotation-free crop-and-zoom over
  ``"pixel"`` (Qwen2.5-VL default, aligned with ``smart_resize`` input pixels),
  ``"norm_1000"`` (Qwen2-VL / Qwen3-VL), or ``"norm_01"`` coordinates.

Both tools enforce pixel-difference no-op interception (rejecting silent no-op
calls instead of returning duplicate images) and expose a counterfactual visual
perturbation switch (``"none"``, ``"raw_copy"``, ``"random_box"``) for ablation
and faithfulness evaluation.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from PIL import Image, ImageChops, ImageDraw, ImageStat

from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
    ToolResponse,
)

VALID_FOCUS_MODES = ("highlight", "draw", "mask")
VALID_PERTURBATIONS = ("none", "raw_copy", "random_box")
VALID_COORD_SPACES = ("norm_1000", "norm_01", "pixel")
RANDOM_BOX_DEGENERATE_IOU_THRESHOLD = 0.5
RANDOM_BOX_MAX_CANDIDATES = 32


def _derive_deterministic_rng(payload: bytes) -> random.Random:
    """Create a cross-run deterministic PRNG seeded from a SHA-256 content digest."""
    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union between two ``(x1, y1, x2, y2)`` pixel boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _compute_zoomed_size(
    size: tuple[int, int],
    min_output_side: int,
    max_size: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    """Compute the upscaled ``(width, height)`` target size for ``crop_and_zoom``.

    When ``max_size`` is provided (typically the source image dimensions), never
    upscales either dimension beyond ``max_size`` so skinny aspect-ratio strips
    cannot explode visual token counts beyond the full original image.
    """
    width, height = size
    min_side = min(width, height)
    if min_output_side > 0 and 0 < min_side < min_output_side:
        scale = min_output_side / float(min_side)
        if max_size is not None and max_size[0] > 0 and max_size[1] > 0:
            max_scale = min(max_size[0] / float(width), max_size[1] / float(height))
            scale = min(scale, max(1.0, max_scale))
        if scale > 1.0:
            out_w = max(28, int(round(width * scale)))
            out_h = max(28, int(round(height * scale)))
            if max_size is not None and max_size[0] > 0 and max_size[1] > 0:
                out_w = min(out_w, max_size[0])
                out_h = min(out_h, max_size[1])
            return (out_w, out_h)
    return (width, height)


def _pad_crop_bbox(
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    pad_ratio: float = 0.0,
    min_pad_px: int = 8,
) -> tuple[int, int, int, int]:
    """Expand a validated pixel bbox by a lightweight contextual margin clamped to image bounds."""
    if pad_ratio <= 0.0:
        return box
    x1, y1, x2, y2 = box
    w, h = image_size
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = max(min_pad_px, int(round(bw * pad_ratio)))
    py = max(min_pad_px, int(round(bh * pad_ratio)))
    return (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))


def _render_chart_focus(
    base_rgb: Image.Image,
    active_keys: list[str],
    bbox_map: dict[str, dict[str, Any]],
    *,
    mode: str,
    orig_size: Optional[tuple[int, int]],
) -> Optional[Image.Image]:
    """Render a focus overlay (``highlight``, ``draw``, or ``mask``) onto a copy of ``base_rgb``."""
    if mode == "mask":
        keys_to_mask = [k for k in bbox_map if k not in active_keys]
        if not keys_to_mask:
            return None
        edited = base_rgb.copy()
        draw = ImageDraw.Draw(edited)
        for key in keys_to_mask:
            box = scale_bbox_to_image(bbox_map[key], orig_size, edited.size)
            if box[2] > box[0] and box[3] > box[1]:
                draw.rectangle(box, fill="white")
        return edited
    if mode == "draw":
        edited = base_rgb.copy()
        draw = ImageDraw.Draw(edited)
        line_width = max(3, int(round(min(edited.size) * 0.008)))
        for key in active_keys:
            box = scale_bbox_to_image(bbox_map[key], orig_size, edited.size)
            if box[2] > box[0] and box[3] > box[1]:
                draw.rectangle(box, outline=(255, 0, 0), width=line_width)
        return edited
    base_rgba = base_rgb.convert("RGBA")
    overlay = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for key in active_keys:
        box = scale_bbox_to_image(bbox_map[key], orig_size, base_rgba.size)
        if box[2] > box[0] and box[3] > box[1]:
            draw.rectangle(box, fill=(255, 0, 0, 64), outline=(255, 0, 0, 180), width=2)
    return Image.alpha_composite(base_rgba, overlay).convert("RGB")


def scale_bbox_to_image(
    bbox: dict[str, Any],
    orig_size: Optional[tuple[int, int]],
    target_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Map an original-resolution pixel bounding box onto ``target_size``.

    When ``qwen_vl_utils.process_vision_info`` applies ``smart_resize`` before
    entering ``ToolAgentLoop``, ``agent_data.image_data[0]`` has dimensions
    ``target_size`` that may differ from the raw dataset image ``orig_size``.
    This helper performs exact affine scaling and clamps coordinates to bounds.

    Args:
        bbox: Dictionary with numeric keys ``x1``, ``y1``, ``x2``, ``y2``.
        orig_size: ``(orig_width, orig_height)`` of the raw image before
            ``smart_resize``. If ``None``, coordinates are assumed to already
            be in ``target_size`` pixel space.
        target_size: ``(width, height)`` of the PIL image being edited.

    Returns:
        Clamped integer pixel box ``(x1, y1, x2, y2)``.
    """
    target_w, target_h = target_size
    if orig_size is not None and orig_size[0] > 0 and orig_size[1] > 0:
        scale_x = target_w / float(orig_size[0])
        scale_y = target_h / float(orig_size[1])
    else:
        scale_x = 1.0
        scale_y = 1.0

    x1 = int(round(float(bbox["x1"]) * scale_x))
    y1 = int(round(float(bbox["y1"]) * scale_y))
    x2 = int(round(float(bbox["x2"]) * scale_x))
    y2 = int(round(float(bbox["y2"]) * scale_y))

    x1 = max(0, min(x1, target_w - 1))
    y1 = max(0, min(y1, target_h - 1))
    x2 = max(x1, min(x2, target_w))
    y2 = max(y1, min(y2, target_h))
    return (x1, y1, x2, y2)


def resolve_crop_bbox(
    bbox_2d: list[float] | tuple[float, ...],
    image_size: tuple[int, int],
    *,
    coord_space: str = "pixel",
    min_crop_side: int = 28,
) -> tuple[int, int, int, int]:
    """Convert a 4-element crop box into valid integer pixel coordinates.

    Args:
        bbox_2d: Sequence ``[x1, y1, x2, y2]``.
        image_size: ``(width, height)`` of the image to crop.
        coord_space: Coordinate convention: ``"pixel"`` (Qwen2.5-VL native
            absolute pixels on the ``smart_resize`` image), ``"norm_1000"``
            (Qwen2-VL / Qwen3-VL ``[0, 1000]`` scale), or ``"norm_01"``
            (``[0, 1]`` ratios).
        min_crop_side: Minimum width/height in pixels to prevent degenerate
            crops that fail VLM patch-merging.

    Returns:
        Validated pixel tuple ``(x1, y1, x2, y2)``.

    Raises:
        ValueError: If ``bbox_2d`` is malformed, inverted, or smaller than
            ``min_crop_side``.
    """
    if coord_space not in VALID_COORD_SPACES:
        raise ValueError(f"Unsupported coord_space={coord_space!r}; expected one of {VALID_COORD_SPACES}.")
    if not isinstance(bbox_2d, (list, tuple)) or len(bbox_2d) != 4:
        raise ValueError(f"bbox_2d must be a 4-element list [x1, y1, x2, y2], got {bbox_2d!r}.")

    try:
        rx1, ry1, rx2, ry2 = [float(v) for v in bbox_2d]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox_2d entries must be numeric, got {bbox_2d!r}.") from exc

    width, height = image_size
    if coord_space == "norm_01" or (coord_space == "norm_1000" and max(abs(rx1), abs(ry1), abs(rx2), abs(ry2)) <= 1.0):
        x1, x2 = int(round(rx1 * width)), int(round(rx2 * width))
        y1, y2 = int(round(ry1 * height)), int(round(ry2 * height))
    elif coord_space == "norm_1000":
        x1, x2 = int(round(rx1 / 1000.0 * width)), int(round(rx2 / 1000.0 * width))
        y1, y2 = int(round(ry1 / 1000.0 * height)), int(round(ry2 / 1000.0 * height))
    else:
        x1, y1, x2, y2 = int(round(rx1)), int(round(ry1)), int(round(rx2)), int(round(ry2))

    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate or inverted crop box after clamping: {(x1, y1, x2, y2)}.")

    min_w = min(min_crop_side, width)
    min_h = min(min_crop_side, height)
    if (x2 - x1) < min_w or (y2 - y1) < min_h:
        raise ValueError(
            f"Crop box {(x1, y1, x2, y2)} is smaller than minimum size ({min_w}x{min_h}) required for VLM patching."
        )
    return (x1, y1, x2, y2)


def images_pixels_changed(
    before: Image.Image,
    after: Image.Image,
    *,
    mean_diff_threshold: float = 0.05,
) -> bool:
    """Return True if ``after`` materially differs in size or RGB pixel values from ``before``.

    Args:
        before: Original PIL image.
        after: Edited PIL image.
        mean_diff_threshold: Minimum mean absolute RGB difference (0-255 scale)
            required to consider an equal-sized image edited.

    Returns:
        ``True`` if the image size changed or pixel content changed above threshold.
    """
    before_rgb = before.convert("RGB")
    after_rgb = after.convert("RGB")
    if before_rgb.size != after_rgb.size:
        return True
    diff = ImageChops.difference(before_rgb, after_rgb)
    mean_channels = ImageStat.Stat(diff).mean
    mean_diff = sum(mean_channels) / len(mean_channels)
    return mean_diff >= mean_diff_threshold


def _match_targets(targets: list[str], bbox_map: dict[str, dict[str, Any]]) -> list[str]:
    """Match requested target labels against ``bbox_map`` keys with case-insensitive fallback."""
    if not targets or not bbox_map:
        return []
    canonical = {str(k).strip().lower(): k for k in bbox_map}
    matched: list[str] = []
    seen: set[str] = set()
    for raw_target in targets:
        key = str(raw_target).strip()
        resolved = key if key in bbox_map else canonical.get(key.lower())
        if resolved is not None and resolved not in seen:
            seen.add(resolved)
            matched.append(resolved)
    return matched


def apply_chart_focus(
    image: Image.Image,
    targets: list[str],
    bbox_map: dict[str, dict[str, Any]],
    *,
    mode: str = "highlight",
    orig_size: Optional[tuple[int, int]] = None,
    perturbation: str = "none",
    rng: Optional[random.Random] = None,
    diagnostics_out: Optional[dict[str, Any]] = None,
) -> tuple[Optional[Image.Image], bool, str]:
    """Apply highlight, red-box draw, or background masking to selected chart elements.

    Args:
        image: Input PIL image (possibly resized by ``qwen_vl_utils``).
        targets: Axis labels to focus on (e.g. ``["Ferrari"]``).
        bbox_map: Mapping from axis label to ``{"x1", "y1", "x2", "y2"}`` in
            ``orig_size`` pixel coordinates.
        mode: Visual editing style: ``"highlight"``, ``"draw"``, or ``"mask"``.
        orig_size: Original ``(width, height)`` of the image before resizing.
        perturbation: Counterfactual evaluation mode: ``"none"`` (faithful edit),
            ``"raw_copy"`` (return unedited copy), or ``"random_box"`` (edit a
            distractor element instead of ``targets``).
        rng: Optional ``random.Random`` instance for deterministic ``"random_box"``.
            When omitted, a cross-run deterministic PRNG is derived via SHA-256
            from the chart bbox metadata and target request.
        diagnostics_out: Optional dict populated with counterfactual diagnostics
            (``perturbation``, ``perturbation_degenerate``, ``random_box_iou``).

    Returns:
        Tuple ``(edited_image, valid_edit, status_message)``. When ``valid_edit``
        is ``False``, ``edited_image`` is ``None`` to enforce no-op interception.
        Valid calls return an identical ``status_message`` across all
        ``perturbation`` modes to prevent text-channel leakage.
    """
    if mode not in VALID_FOCUS_MODES:
        return None, False, f"Invalid mode {mode!r}; expected one of {VALID_FOCUS_MODES}."
    if perturbation not in VALID_PERTURBATIONS:
        return None, False, f"Invalid perturbation {perturbation!r}; expected one of {VALID_PERTURBATIONS}."
    if not bbox_map:
        return None, False, "No bounding box metadata is available for the requested axis."

    matched_keys = _match_targets(targets, bbox_map)
    if not matched_keys:
        return None, False, f"None of targets {targets!r} matched available labels {list(bbox_map.keys())[:10]}."

    base_rgb = image.convert("RGB")
    if mode == "mask" and not [k for k in bbox_map if k not in matched_keys]:
        return None, False, "Masking requested with all available labels selected results in a no-op."

    # Validate against the faithful edit first so raw_copy and random_box share
    # the exact same validity/no-op rejection boundary as none.
    faithful_edited = _render_chart_focus(base_rgb, matched_keys, bbox_map, mode=mode, orig_size=orig_size)
    if faithful_edited is None or not images_pixels_changed(base_rgb, faithful_edited):
        return None, False, f"Visual edit ({mode}) on {matched_keys} produced no visible pixel change."

    canonical_msg = f"Focused on {matched_keys} using {mode}."

    if perturbation == "raw_copy":
        if diagnostics_out is not None:
            diagnostics_out.update(
                {
                    "perturbation": perturbation,
                    "perturbation_degenerate": False,
                    "random_box_iou": None,
                }
            )
        return base_rgb.copy(), True, canonical_msg

    if perturbation == "none":
        if diagnostics_out is not None:
            diagnostics_out.update(
                {
                    "perturbation": perturbation,
                    "perturbation_degenerate": False,
                    "random_box_iou": None,
                }
            )
        return faithful_edited, True, canonical_msg

    # Counterfactual random_box: focus a valid distractor label deterministically.
    target_boxes = [scale_bbox_to_image(bbox_map[k], orig_size, base_rgb.size) for k in matched_keys]
    valid_distractors: list[str] = []
    for key in sorted(bbox_map):
        if key in matched_keys:
            continue
        box = scale_bbox_to_image(bbox_map[key], orig_size, base_rgb.size)
        if box[2] > box[0] and box[3] > box[1]:
            valid_distractors.append(key)

    if rng is not None:
        chooser = rng
    else:
        seed_payload = json.dumps(
            {
                "tool": "focus_chart_region",
                "mode": mode,
                "matched": matched_keys,
                "bboxes": [(k, bbox_map[k]) for k in sorted(bbox_map)],
                "orig_size": list(orig_size) if orig_size is not None else None,
                "img_size": list(base_rgb.size),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        chooser = _derive_deterministic_rng(seed_payload)

    edited: Optional[Image.Image] = None
    degenerate = True
    random_box_iou = 1.0
    if valid_distractors:
        candidates = list(valid_distractors)
        chooser.shuffle(candidates)
        for cand_key in candidates:
            cand_edited = _render_chart_focus(base_rgb, [cand_key], bbox_map, mode=mode, orig_size=orig_size)
            if cand_edited is not None and images_pixels_changed(base_rgb, cand_edited):
                cand_box = scale_bbox_to_image(bbox_map[cand_key], orig_size, base_rgb.size)
                random_box_iou = max((_box_iou(tb, cand_box) for tb in target_boxes), default=0.0)
                degenerate = random_box_iou > RANDOM_BOX_DEGENERATE_IOU_THRESHOLD
                edited = cand_edited
                break

    if edited is None:
        edited = faithful_edited
        degenerate = True
        random_box_iou = 1.0

    if diagnostics_out is not None:
        diagnostics_out.update(
            {
                "perturbation": perturbation,
                "perturbation_degenerate": degenerate,
                "random_box_iou": float(random_box_iou),
            }
        )
    return edited, True, canonical_msg


def apply_crop_and_zoom(
    image: Image.Image,
    bbox_2d: list[float] | tuple[float, ...],
    *,
    coord_space: str = "pixel",
    min_output_side: int = 224,
    bbox_pad_ratio: float = 0.0,
    perturbation: str = "none",
    rng: Optional[random.Random] = None,
    diagnostics_out: Optional[dict[str, Any]] = None,
) -> tuple[Optional[Image.Image], bool, str]:
    """Crop a region from ``image`` and upscale small crops for legible reading.

    Args:
        image: Input PIL image.
        bbox_2d: 4-element box ``[x1, y1, x2, y2]``.
        coord_space: Coordinate convention (``"norm_1000"``, ``"norm_01"``, or ``"pixel"``).
        min_output_side: Upscale crops whose shorter side is below this threshold.
        perturbation: Counterfactual mode (``"none"``, ``"raw_copy"``, ``"random_box"``).
        rng: Optional ``random.Random`` for deterministic counterfactual crops.
            When omitted, a cross-run deterministic PRNG is derived via SHA-256
            from the image content and requested box.
        diagnostics_out: Optional dict populated with counterfactual diagnostics
            (``perturbation``, ``perturbation_degenerate``, ``random_box_iou``).

    Returns:
        Tuple ``(cropped_image, valid_edit, status_message)``. Valid calls
        return an identical ``status_message`` based on the requested box and
        expected zoomed size across all ``perturbation`` modes.
    """
    if perturbation not in VALID_PERTURBATIONS:
        return None, False, f"Invalid perturbation {perturbation!r}; expected one of {VALID_PERTURBATIONS}."

    base_rgb = image.convert("RGB")
    try:
        orig_box = resolve_crop_bbox(bbox_2d, base_rgb.size, coord_space=coord_space)
    except ValueError as exc:
        return None, False, str(exc)

    # Reject full-frame no-op crops (>= 98% area) before counterfactual branching
    # so raw_copy and random_box share the exact same validity boundary as none.
    orig_area = float(base_rgb.size[0] * base_rgb.size[1])
    crop_area = float((orig_box[2] - orig_box[0]) * (orig_box[3] - orig_box[1]))
    if orig_area > 0 and (crop_area / orig_area) >= 0.98:
        return None, False, f"Crop box {orig_box} covers nearly the entire image (no-op rejected)."

    padded_box = _pad_crop_bbox(orig_box, base_rgb.size, pad_ratio=bbox_pad_ratio)
    expected_size = _compute_zoomed_size(
        (padded_box[2] - padded_box[0], padded_box[3] - padded_box[1]),
        min_output_side,
        max_size=base_rgb.size,
    )
    canonical_msg = f"Cropped and zoomed region {padded_box} -> size {expected_size}."

    if perturbation == "raw_copy":
        if diagnostics_out is not None:
            diagnostics_out.update(
                {
                    "perturbation": perturbation,
                    "perturbation_degenerate": False,
                    "random_box_iou": None,
                }
            )
        return base_rgb.copy(), True, canonical_msg

    active_box = padded_box
    degenerate = False
    random_box_iou: Optional[float] = None

    if perturbation == "random_box":
        w, h = base_rgb.size
        crop_w = max(min(28, w), padded_box[2] - padded_box[0])
        crop_h = max(min(28, h), padded_box[3] - padded_box[1])
        max_x = max(0, w - crop_w)
        max_y = max(0, h - crop_h)

        if rng is not None:
            chooser = rng
        else:
            thumb = base_rgb.resize((16, 16), resample=Image.Resampling.BILINEAR).tobytes()
            seed_payload = f"crop_and_zoom|{w}x{h}|{padded_box}|".encode() + thumb
            chooser = _derive_deterministic_rng(seed_payload)

        best_box = padded_box
        best_iou = 2.0
        for _ in range(RANDOM_BOX_MAX_CANDIDATES):
            rx1 = chooser.randint(0, max_x)
            ry1 = chooser.randint(0, max_y)
            cand_box = (rx1, ry1, min(w, rx1 + crop_w), min(h, ry1 + crop_h))
            cand_iou = _box_iou(cand_box, padded_box)
            if cand_iou < best_iou:
                best_iou = cand_iou
                best_box = cand_box
                if best_iou == 0.0:
                    break

        if best_iou > RANDOM_BOX_DEGENERATE_IOU_THRESHOLD:
            corners = [(0, 0), (max_x, 0), (0, max_y), (max_x, max_y)]
            chooser.shuffle(corners)
            for cx, cy in corners:
                cand_box = (cx, cy, min(w, cx + crop_w), min(h, cy + crop_h))
                cand_iou = _box_iou(cand_box, padded_box)
                if cand_iou < best_iou:
                    best_iou = cand_iou
                    best_box = cand_box

        active_box = best_box
        random_box_iou = float(best_iou)
        degenerate = random_box_iou > RANDOM_BOX_DEGENERATE_IOU_THRESHOLD

    cropped = base_rgb.crop(active_box)
    target_size = _compute_zoomed_size(cropped.size, min_output_side, max_size=base_rgb.size)
    if target_size != cropped.size:
        cropped = cropped.resize(target_size, resample=Image.Resampling.BICUBIC)

    if diagnostics_out is not None:
        diagnostics_out.update(
            {
                "perturbation": perturbation,
                "perturbation_degenerate": degenerate,
                "random_box_iou": random_box_iou,
            }
        )
    return cropped, True, canonical_msg


def _record_agent_tool_state(
    agent_data: Any,
    *,
    tool_name: str,
    valid: bool,
    perturbation: str = "none",
    perturbation_degenerate: bool = False,
    random_box_iou: Optional[float] = None,
) -> None:
    """Record structured tool validity and perturbation diagnostics on ``agent_data.extra_fields``."""
    if agent_data is None or not hasattr(agent_data, "extra_fields"):
        return
    extra = agent_data.extra_fields
    extra["vistool_total_calls"] = int(extra.get("vistool_total_calls", 0)) + 1
    extra["vistool_perturbation"] = perturbation
    if valid:
        extra["vistool_valid_calls"] = int(extra.get("vistool_valid_calls", 0)) + 1
        extra["vistool_perturbation_degenerate"] = bool(extra.get("vistool_perturbation_degenerate", False)) or bool(
            perturbation_degenerate
        )
        if random_box_iou is not None:
            prev_iou = extra.get("vistool_random_box_iou")
            extra["vistool_random_box_iou"] = (
                float(random_box_iou) if prev_iou is None else max(float(prev_iou), float(random_box_iou))
            )
    history = extra.setdefault("vistool_history", [])
    history.append(
        {
            "tool": tool_name,
            "valid": valid,
            "perturbation": perturbation,
            "perturbation_degenerate": bool(perturbation_degenerate) if valid else False,
            "random_box_iou": float(random_box_iou) if (valid and random_box_iou is not None) else None,
        }
    )


def _extract_source_image(state: dict[str, Any], kwargs: dict[str, Any]) -> Optional[Image.Image]:
    """Retrieve the primary input image from ``agent_data.image_data`` or ``create_kwargs``."""
    agent_data = kwargs.get("agent_data")
    if agent_data is not None:
        image_data = getattr(agent_data, "image_data", None)
        if isinstance(image_data, list) and len(image_data) > 0 and isinstance(image_data[0], Image.Image):
            return image_data[0]
        if isinstance(image_data, Image.Image):
            return image_data
    raw_img = state.get("raw_image")
    if isinstance(raw_img, Image.Image):
        return raw_img
    return None


def _coerce_bbox_map(value: Any) -> dict[str, dict[str, Any]]:
    """Parse bbox metadata stored as a mapping or a Parquet-safe JSON-object string."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return {}
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in value.items() if isinstance(v, dict)}


class ChartFocusTool(BaseTool):
    """Stateful ``BaseTool`` that highlights, boxes, or masks labeled chart regions.

    Expects per-trajectory ``create_kwargs`` from ``extra_info.tools_kwargs``:
    - ``x_values_bbox`` / ``y_values_bbox``: mapping (or JSON-object string
      produced by the Parquet preprocessor) from label string to bbox dict.
    - ``orig_size``: ``[orig_width, orig_height]`` of the unresized image.
    """

    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None):
        if tool_schema is None:
            tool_schema = self._default_schema()
        super().__init__(config, tool_schema)
        self.perturbation: str = str(config.get("perturbation", "none"))
        self.valid_tool_reward: float = float(config.get("valid_tool_reward", 0.0))
        self._instance_dict: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _default_schema() -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name="focus_chart_region",
                description=(
                    "Visually focus on specific x-axis or y-axis elements in the chart image by "
                    "highlighting them in translucent red, drawing red boxes, or masking out other elements."
                ),
                parameters=OpenAIFunctionParametersSchema(
                    type="object",
                    properties={
                        "axis": OpenAIFunctionPropertySchema(
                            type="string",
                            description="Which chart axis to focus on.",
                            enum=["x", "y"],
                        ),
                        "targets": OpenAIFunctionPropertySchema(
                            type="array",
                            description="List of axis labels to focus on (must match labels from the prompt).",
                        ),
                        "mode": OpenAIFunctionPropertySchema(
                            type="string",
                            description="Visual edit mode: 'highlight', 'draw', or 'mask'.",
                            enum=list(VALID_FOCUS_MODES),
                        ),
                    },
                    required=["axis", "targets"],
                ),
            ),
        )

    async def create(
        self, instance_id: Optional[str] = None, create_kwargs: Optional[dict[str, Any]] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """Register per-trajectory bounding box metadata and original image size."""
        inst_id = instance_id or str(uuid4())
        payload = dict(create_kwargs or {})
        payload.update(kwargs)
        self._instance_dict[inst_id] = {
            "x_values_bbox": _coerce_bbox_map(payload.get("x_values_bbox")),
            "y_values_bbox": _coerce_bbox_map(payload.get("y_values_bbox")),
            "orig_size": tuple(payload["orig_size"]) if payload.get("orig_size") else None,
            "raw_image": payload.get("raw_image"),
        }
        return inst_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Execute chart region focus and return the edited image in ``ToolResponse``."""
        state = self._instance_dict.get(instance_id, {})
        agent_data = kwargs.get("agent_data")
        src_image = _extract_source_image(state, kwargs)
        if src_image is None:
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False, perturbation=self.perturbation)
            return (
                ToolResponse(text="Tool error: no input image available for visual focus."),
                0.0,
                {"tool_valid": False, "perturbation": self.perturbation},
            )

        axis = str(parameters.get("axis", "")).strip().lower()
        targets = parameters.get("targets")
        mode = str(parameters.get("mode", "highlight")).strip().lower()

        if axis not in ("x", "y"):
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False, perturbation=self.perturbation)
            return (
                ToolResponse(text=f"Tool error: axis must be 'x' or 'y', got {axis!r}."),
                0.0,
                {"tool_valid": False, "perturbation": self.perturbation},
            )
        if not isinstance(targets, list) or not targets:
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False, perturbation=self.perturbation)
            return (
                ToolResponse(text="Tool error: targets must be a non-empty list of axis labels."),
                0.0,
                {"tool_valid": False, "perturbation": self.perturbation},
            )

        bbox_map = state.get("x_values_bbox" if axis == "x" else "y_values_bbox") or {}
        diag: dict[str, Any] = {}
        edited, valid, message = apply_chart_focus(
            src_image,
            targets=[str(t) for t in targets],
            bbox_map=bbox_map,
            mode=mode,
            orig_size=state.get("orig_size"),
            perturbation=self.perturbation,
            diagnostics_out=diag,
        )
        _record_agent_tool_state(
            agent_data,
            tool_name=self.name,
            valid=valid,
            perturbation=self.perturbation,
            perturbation_degenerate=bool(diag.get("perturbation_degenerate", False)),
            random_box_iou=diag.get("random_box_iou"),
        )

        if not valid or edited is None:
            return (
                ToolResponse(text=f"Tool no-op rejected: {message}"),
                0.0,
                {
                    "tool_valid": False,
                    "perturbation": self.perturbation,
                },
            )

        return (
            ToolResponse(image=[edited], text=message),
            self.valid_tool_reward,
            {
                "tool_valid": True,
                "mode": mode,
                "perturbation": self.perturbation,
                "perturbation_degenerate": bool(diag.get("perturbation_degenerate", False)),
                "random_box_iou": diag.get("random_box_iou"),
            },
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release per-trajectory state."""
        self._instance_dict.pop(instance_id, None)


class ImageCropZoomTool(BaseTool):
    """Annotation-free ``BaseTool`` that crops and zooms arbitrary image regions.

    When ``crop_from_raw_image=True`` and high-resolution image metadata
    (``raw_image``, ``raw_image_path``, or ``raw_image_bytes``) is passed via
    ``tools_kwargs.<tool_name>.create_kwargs``, coordinates predicted on the
    downsampled turn-1 thumbnail are affinely mapped onto the original high-res
    image before cropping so the tool genuinely recovers missing visual detail.
    """

    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None):
        self.coord_space: str = str(config.get("coord_space", "pixel"))
        if tool_schema is None:
            tool_schema = self._default_schema(coord_space=self.coord_space)
        super().__init__(config, tool_schema)
        self.min_output_side: int = int(config.get("min_output_side", 224))
        self.bbox_pad_ratio: float = float(config.get("bbox_pad_ratio", 0.0))
        self.crop_from_raw_image: bool = bool(config.get("crop_from_raw_image", False))
        self.perturbation: str = str(config.get("perturbation", "none"))
        self.valid_tool_reward: float = float(config.get("valid_tool_reward", 0.0))
        self._instance_dict: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _default_schema(coord_space: str = "pixel") -> OpenAIFunctionToolSchema:
        if coord_space == "pixel":
            coord_desc = "pixel coordinates [x1, y1, x2, y2] on the current input image"
        elif coord_space == "norm_01":
            coord_desc = "normalized [0, 1] coordinates [x1, y1, x2, y2]"
        else:
            coord_desc = "normalized [0, 1000] coordinates [x1, y1, x2, y2]"
        return OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name="crop_and_zoom",
                description=(
                    "Crop and zoom into a specific rectangular region of the image without needing "
                    f"pre-annotated bounding boxes. Uses {coord_desc}."
                ),
                parameters=OpenAIFunctionParametersSchema(
                    type="object",
                    properties={
                        "bbox_2d": OpenAIFunctionPropertySchema(
                            type="array",
                            description=f"Bounding box in {coord_desc}.",
                        ),
                        "label": OpenAIFunctionPropertySchema(
                            type="string",
                            description="Short description of the chart element or number being zoomed in on.",
                        ),
                    },
                    required=["bbox_2d"],
                ),
            ),
        )

    async def create(
        self, instance_id: Optional[str] = None, create_kwargs: Optional[dict[str, Any]] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """Create per-trajectory tool state."""
        inst_id = instance_id or str(uuid4())
        payload = dict(create_kwargs or {})
        payload.update(kwargs)
        orig_sz = payload.get("orig_size")
        thumb_sz = payload.get("thumb_size")
        self._instance_dict[inst_id] = {
            "raw_image": payload.get("raw_image"),
            "raw_image_path": payload.get("raw_image_path"),
            "raw_image_bytes": payload.get("raw_image_bytes"),
            "orig_size": tuple(int(v) for v in orig_sz) if (orig_sz is not None and len(orig_sz) == 2) else None,
            "thumb_size": tuple(int(v) for v in thumb_sz) if (thumb_sz is not None and len(thumb_sz) == 2) else None,
        }
        return inst_id, ToolResponse()

    @staticmethod
    def _load_high_res_image(state: dict[str, Any]) -> Optional[Image.Image]:
        raw_img = state.get("raw_image")
        if isinstance(raw_img, Image.Image):
            return raw_img
        raw_bytes = state.get("raw_image_bytes")
        if isinstance(raw_bytes, bytes) and raw_bytes:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return img.convert("RGB")
        if isinstance(raw_bytes, str) and raw_bytes.strip():
            decoded = base64.b64decode(raw_bytes)
            with Image.open(io.BytesIO(decoded)) as img:
                return img.convert("RGB")
        raw_path = state.get("raw_image_path")
        if isinstance(raw_path, str) and raw_path.strip() and os.path.isfile(raw_path):
            with Image.open(Path(raw_path)) as img:
                return img.convert("RGB")
        return None

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Crop and zoom into ``bbox_2d`` and return the zoomed image in ``ToolResponse``."""
        state = self._instance_dict.get(instance_id, {})
        agent_data = kwargs.get("agent_data")
        input_image = _extract_source_image(state, kwargs)
        high_res_image = self._load_high_res_image(state) if self.crop_from_raw_image else None
        src_image = high_res_image if high_res_image is not None else input_image
        if src_image is None:
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False, perturbation=self.perturbation)
            return (
                ToolResponse(text=f"Tool error: no input image available for {self.name}."),
                0.0,
                {"tool_valid": False, "perturbation": self.perturbation},
            )

        bbox_2d = parameters.get("bbox_2d")
        effective_bbox = bbox_2d
        if (
            high_res_image is not None
            and self.coord_space == "pixel"
            and isinstance(bbox_2d, (list, tuple))
            and len(bbox_2d) == 4
        ):
            ref_size = input_image.size if input_image is not None else state.get("thumb_size")
            if ref_size is not None and ref_size[0] > 0 and ref_size[1] > 0 and ref_size != high_res_image.size:
                try:
                    sx = float(high_res_image.size[0]) / float(ref_size[0])
                    sy = float(high_res_image.size[1]) / float(ref_size[1])
                    rx1, ry1, rx2, ry2 = [float(v) for v in bbox_2d]
                    effective_bbox = [rx1 * sx, ry1 * sy, rx2 * sx, ry2 * sy]
                except (TypeError, ValueError):
                    effective_bbox = bbox_2d

        diag: dict[str, Any] = {}
        cropped, valid, message = apply_crop_and_zoom(
            src_image,
            effective_bbox,
            coord_space=self.coord_space,
            min_output_side=self.min_output_side,
            bbox_pad_ratio=self.bbox_pad_ratio,
            perturbation=self.perturbation,
            diagnostics_out=diag,
        )
        _record_agent_tool_state(
            agent_data,
            tool_name=self.name,
            valid=valid,
            perturbation=self.perturbation,
            perturbation_degenerate=bool(diag.get("perturbation_degenerate", False)),
            random_box_iou=diag.get("random_box_iou"),
        )

        if not valid or cropped is None:
            return (
                ToolResponse(text=f"Tool no-op rejected: {message}"),
                0.0,
                {
                    "tool_valid": False,
                    "perturbation": self.perturbation,
                },
            )

        label = str(parameters.get("label", "")).strip()
        text_msg = f"{message} (label={label})" if label else message
        return (
            ToolResponse(image=[cropped], text=text_msg),
            self.valid_tool_reward,
            {
                "tool_valid": True,
                "perturbation": self.perturbation,
                "perturbation_degenerate": bool(diag.get("perturbation_degenerate", False)),
                "random_box_iou": diag.get("random_box_iou"),
            },
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release per-trajectory state."""
        self._instance_dict.pop(instance_id, None)
