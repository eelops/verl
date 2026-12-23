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

import json
import random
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

    Returns:
        Tuple ``(edited_image, valid_edit, status_message)``. When ``valid_edit``
        is ``False``, ``edited_image`` is ``None`` to enforce no-op interception.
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
    if perturbation == "raw_copy":
        return base_rgb.copy(), True, f"Applied {mode} on {matched_keys} (counterfactual=raw_copy)."

    active_keys = matched_keys
    if perturbation == "random_box":
        distractors = [k for k in bbox_map if k not in matched_keys]
        if distractors:
            chooser = rng if rng is not None else random
            active_keys = [chooser.choice(distractors)]

    if mode == "mask":
        keys_to_mask = [k for k in bbox_map if k not in active_keys]
        if not keys_to_mask:
            return None, False, "Masking requested with all available labels selected results in a no-op."
        edited = base_rgb.copy()
        draw = ImageDraw.Draw(edited)
        for key in keys_to_mask:
            box = scale_bbox_to_image(bbox_map[key], orig_size, edited.size)
            if box[2] > box[0] and box[3] > box[1]:
                draw.rectangle(box, fill="white")
    elif mode == "draw":
        edited = base_rgb.copy()
        draw = ImageDraw.Draw(edited)
        line_width = max(3, int(round(min(edited.size) * 0.008)))
        for key in active_keys:
            box = scale_bbox_to_image(bbox_map[key], orig_size, edited.size)
            if box[2] > box[0] and box[3] > box[1]:
                draw.rectangle(box, outline=(255, 0, 0), width=line_width)
    else:  # highlight
        base_rgba = base_rgb.convert("RGBA")
        overlay = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for key in active_keys:
            box = scale_bbox_to_image(bbox_map[key], orig_size, base_rgba.size)
            if box[2] > box[0] and box[3] > box[1]:
                draw.rectangle(box, fill=(255, 0, 0, 64), outline=(255, 0, 0, 180), width=2)
        edited = Image.alpha_composite(base_rgba, overlay).convert("RGB")

    if not images_pixels_changed(base_rgb, edited):
        return None, False, f"Visual edit ({mode}) on {matched_keys} produced no visible pixel change."

    return edited, True, f"Focused on {matched_keys} using {mode}."


def apply_crop_and_zoom(
    image: Image.Image,
    bbox_2d: list[float] | tuple[float, ...],
    *,
    coord_space: str = "pixel",
    min_output_side: int = 224,
    perturbation: str = "none",
    rng: Optional[random.Random] = None,
) -> tuple[Optional[Image.Image], bool, str]:
    """Crop a region from ``image`` and upscale small crops for legible reading.

    Args:
        image: Input PIL image.
        bbox_2d: 4-element box ``[x1, y1, x2, y2]``.
        coord_space: Coordinate convention (``"norm_1000"``, ``"norm_01"``, or ``"pixel"``).
        min_output_side: Upscale crops whose shorter side is below this threshold.
        perturbation: Counterfactual mode (``"none"``, ``"raw_copy"``, ``"random_box"``).
        rng: Optional ``random.Random`` for deterministic counterfactual crops.

    Returns:
        Tuple ``(cropped_image, valid_edit, status_message)``.
    """
    if perturbation not in VALID_PERTURBATIONS:
        return None, False, f"Invalid perturbation {perturbation!r}; expected one of {VALID_PERTURBATIONS}."

    base_rgb = image.convert("RGB")
    try:
        box = resolve_crop_bbox(bbox_2d, base_rgb.size, coord_space=coord_space)
    except ValueError as exc:
        return None, False, str(exc)

    if perturbation == "raw_copy":
        return base_rgb.copy(), True, f"Cropped region {box} (counterfactual=raw_copy)."

    if perturbation == "random_box":
        chooser = rng if rng is not None else random
        w, h = base_rgb.size
        crop_w = max(min(28, w), box[2] - box[0])
        crop_h = max(min(28, h), box[3] - box[1])
        rx1 = chooser.randint(0, max(0, w - crop_w))
        ry1 = chooser.randint(0, max(0, h - crop_h))
        box = (rx1, ry1, min(w, rx1 + crop_w), min(h, ry1 + crop_h))

    # Reject full-frame no-op crops covering >= 98% of original image area.
    orig_area = float(base_rgb.size[0] * base_rgb.size[1])
    crop_area = float((box[2] - box[0]) * (box[3] - box[1]))
    if orig_area > 0 and (crop_area / orig_area) >= 0.98:
        return None, False, f"Crop box {box} covers nearly the entire image (no-op rejected)."

    cropped = base_rgb.crop(box)
    min_side = min(cropped.size)
    if min_output_side > 0 and 0 < min_side < min_output_side:
        scale = min_output_side / float(min_side)
        new_size = (max(28, int(round(cropped.size[0] * scale))), max(28, int(round(cropped.size[1] * scale))))
        cropped = cropped.resize(new_size, resample=Image.Resampling.BICUBIC)

    return cropped, True, f"Cropped and zoomed region {box} -> size {cropped.size}."


def _record_agent_tool_state(agent_data: Any, *, tool_name: str, valid: bool) -> None:
    """Record structured tool validity counters on ``agent_data.extra_fields`` for downstream RLVR/MR.DAPO."""
    if agent_data is None or not hasattr(agent_data, "extra_fields"):
        return
    extra = agent_data.extra_fields
    extra["vistool_total_calls"] = int(extra.get("vistool_total_calls", 0)) + 1
    if valid:
        extra["vistool_valid_calls"] = int(extra.get("vistool_valid_calls", 0)) + 1
    history = extra.setdefault("vistool_history", [])
    history.append({"tool": tool_name, "valid": valid})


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
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False)
            return (
                ToolResponse(text="Tool error: no input image available for visual focus."),
                0.0,
                {"tool_valid": False},
            )

        axis = str(parameters.get("axis", "")).strip().lower()
        targets = parameters.get("targets")
        mode = str(parameters.get("mode", "highlight")).strip().lower()

        if axis not in ("x", "y"):
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False)
            return ToolResponse(text=f"Tool error: axis must be 'x' or 'y', got {axis!r}."), 0.0, {"tool_valid": False}
        if not isinstance(targets, list) or not targets:
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False)
            return (
                ToolResponse(text="Tool error: targets must be a non-empty list of axis labels."),
                0.0,
                {"tool_valid": False},
            )

        bbox_map = state.get("x_values_bbox" if axis == "x" else "y_values_bbox") or {}
        edited, valid, message = apply_chart_focus(
            src_image,
            targets=[str(t) for t in targets],
            bbox_map=bbox_map,
            mode=mode,
            orig_size=state.get("orig_size"),
            perturbation=self.perturbation,
        )
        _record_agent_tool_state(agent_data, tool_name=self.name, valid=valid)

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
            {"tool_valid": True, "mode": mode, "perturbation": self.perturbation},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release per-trajectory state."""
        self._instance_dict.pop(instance_id, None)


class ImageCropZoomTool(BaseTool):
    """Annotation-free ``BaseTool`` that crops and zooms arbitrary image regions."""

    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None):
        self.coord_space: str = str(config.get("coord_space", "pixel"))
        if tool_schema is None:
            tool_schema = self._default_schema(coord_space=self.coord_space)
        super().__init__(config, tool_schema)
        self.min_output_side: int = int(config.get("min_output_side", 224))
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
        self._instance_dict[inst_id] = {"raw_image": payload.get("raw_image")}
        return inst_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Crop and zoom into ``bbox_2d`` and return the zoomed image in ``ToolResponse``."""
        state = self._instance_dict.get(instance_id, {})
        agent_data = kwargs.get("agent_data")
        src_image = _extract_source_image(state, kwargs)
        if src_image is None:
            _record_agent_tool_state(agent_data, tool_name=self.name, valid=False)
            return (
                ToolResponse(text="Tool error: no input image available for crop_and_zoom."),
                0.0,
                {"tool_valid": False},
            )

        bbox_2d = parameters.get("bbox_2d")
        cropped, valid, message = apply_crop_and_zoom(
            src_image,
            bbox_2d,
            coord_space=self.coord_space,
            min_output_side=self.min_output_side,
            perturbation=self.perturbation,
        )
        _record_agent_tool_state(agent_data, tool_name=self.name, valid=valid)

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
            {"tool_valid": True, "perturbation": self.perturbation},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release per-trajectory state."""
        self._instance_dict.pop(instance_id, None)
