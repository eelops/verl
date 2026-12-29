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

"""CPU unit tests for ``ChartFocusTool`` and ``ImageCropZoomTool``."""

import json
import random
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image, ImageDraw

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tools.chart_vision_tool import (
    ChartFocusTool,
    ImageCropZoomTool,
    apply_chart_focus,
    apply_crop_and_zoom,
    images_pixels_changed,
    scale_bbox_to_image,
)
from verl.experimental.agent_loop.tools.tool_registry import initialize_tools_from_config

# Mirrors Sample 0 ("two_col_103562", Ferrari horizontal bar chart) from chartqa_vcot/train.jsonl.
ORIG_CHART_SIZE = (800, 660)
SAMPLE_Y_BBOXES = {
    "Ferrari": {"x1": 5, "y1": 38, "x2": 795, "y2": 72},
    "Williams": {"x1": 5, "y1": 78, "x2": 795, "y2": 112},
    "McLaren": {"x1": 5, "y1": 117, "x2": 795, "y2": 152},
}


def _make_synthetic_bar_chart(size: tuple[int, int] = ORIG_CHART_SIZE) -> Image.Image:
    """Create a white-background horizontal bar chart with blue bars at SAMPLE_Y_BBOXES."""
    img = Image.new("RGB", ORIG_CHART_SIZE, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    bar_lengths = {"Ferrari": 640, "Williams": 420, "McLaren": 380}
    for name, box in SAMPLE_Y_BBOXES.items():
        draw.rectangle(
            (130, box["y1"] + 6, 130 + bar_lengths[name], box["y2"] - 6),
            fill=(40, 120, 210),
        )
    if size != ORIG_CHART_SIZE:
        img = img.resize(size, resample=Image.Resampling.BICUBIC)
    return img


@dataclass
class _FakeFunctionCall:
    name: str
    arguments: str


@dataclass
class _FakeAgentData:
    image_data: list[Image.Image] = field(default_factory=list)
    tools_kwargs: dict = field(default_factory=dict)
    extra_fields: dict = field(default_factory=dict)


class TestChartVisionToolOnCPU(unittest.IsolatedAsyncioTestCase):
    """Verify affine alignment, pixel-diff no-op guard, crop_and_zoom, and perturbation modes."""

    def test_affine_scaling_under_smart_resize_prevents_bbox_drift(self):
        """Resizing an 800x660 chart to 560x448 must still highlight Ferrari's row, not Williams's."""
        resized_size = (560, 448)  # Multiples of 28, mimicking qwen_vl_utils.smart_resize
        resized_img = _make_synthetic_bar_chart(resized_size)

        scaled_ferrari = scale_bbox_to_image(SAMPLE_Y_BBOXES["Ferrari"], ORIG_CHART_SIZE, resized_size)
        scaled_williams = scale_bbox_to_image(SAMPLE_Y_BBOXES["Williams"], ORIG_CHART_SIZE, resized_size)

        edited, valid, msg = apply_chart_focus(
            resized_img,
            targets=["Ferrari"],
            bbox_map=SAMPLE_Y_BBOXES,
            mode="highlight",
            orig_size=ORIG_CHART_SIZE,
        )
        self.assertTrue(valid, msg)
        self.assertIsNotNone(edited)

        # Center pixel inside Ferrari's scaled row must gain red tint relative to original.
        fx = (scaled_ferrari[0] + scaled_ferrari[2]) // 2
        fy = (scaled_ferrari[1] + scaled_ferrari[3]) // 2
        self.assertGreater(edited.getpixel((fx, fy))[0], resized_img.getpixel((fx, fy))[0])

        # Center pixel inside Williams's scaled row must remain completely unchanged.
        wx = (scaled_williams[0] + scaled_williams[2]) // 2
        wy = (scaled_williams[1] + scaled_williams[3]) // 2
        self.assertEqual(edited.getpixel((wx, wy)), resized_img.getpixel((wx, wy)))

    def test_all_focus_modes_modify_pixels(self):
        """Highlight, draw, and mask modes must all produce genuine pixel edits."""
        chart = _make_synthetic_bar_chart()
        for mode in ("highlight", "draw", "mask"):
            edited, valid, msg = apply_chart_focus(
                chart,
                targets=["ferrari"],  # Case-insensitive matching
                bbox_map=SAMPLE_Y_BBOXES,
                mode=mode,
                orig_size=ORIG_CHART_SIZE,
            )
            self.assertTrue(valid, f"{mode} failed: {msg}")
            self.assertIsNotNone(edited)
            self.assertTrue(images_pixels_changed(chart, edited))

    def test_noop_interception_rejects_unknown_or_full_mask_calls(self):
        """Unknown targets or masking all rows must be intercepted with valid=False and image=None."""
        chart = _make_synthetic_bar_chart()

        edited, valid, _ = apply_chart_focus(chart, targets=["NonExistentTeam"], bbox_map=SAMPLE_Y_BBOXES)
        self.assertFalse(valid)
        self.assertIsNone(edited)

        edited_all, valid_all, _ = apply_chart_focus(
            chart,
            targets=list(SAMPLE_Y_BBOXES.keys()),
            bbox_map=SAMPLE_Y_BBOXES,
            mode="mask",
        )
        self.assertFalse(valid_all)
        self.assertIsNone(edited_all)

    def test_annotation_free_crop_and_zoom_and_guardrails(self):
        """crop_and_zoom must support pixel (Qwen2.5-VL default) and norm_1000 (Qwen3-VL) and reject bad boxes."""
        chart = _make_synthetic_bar_chart()
        # 1. Default pixel mode (Qwen2.5-VL): skinny bar strip must NOT upscale beyond original image size.
        cropped_px, valid_px, msg_px = apply_crop_and_zoom(chart, [5, 38, 795, 72], min_output_side=224)
        self.assertTrue(valid_px, msg_px)
        self.assertIsNotNone(cropped_px)
        self.assertLessEqual(cropped_px.size[0], chart.size[0])
        self.assertLessEqual(cropped_px.size[1], chart.size[1])

        # 1b. Small compact crop (< 224 on both sides) upscales to >= 224 while staying within original bounds.
        cropped_small, valid_small, msg_small = apply_crop_and_zoom(chart, [50, 50, 170, 150], min_output_side=224)
        self.assertTrue(valid_small, msg_small)
        self.assertIsNotNone(cropped_small)
        self.assertGreaterEqual(min(cropped_small.size), 224)
        self.assertLessEqual(cropped_small.size[0], chart.size[0])
        self.assertLessEqual(cropped_small.size[1], chart.size[1])

        # 2. norm_1000 mode (Qwen3-VL): compact region in [0, 1000] relative coordinates.
        cropped_norm, valid_norm, msg_norm = apply_crop_and_zoom(
            chart, [100, 100, 300, 260], coord_space="norm_1000", min_output_side=224
        )
        self.assertTrue(valid_norm, msg_norm)
        self.assertIsNotNone(cropped_norm)
        self.assertGreaterEqual(min(cropped_norm.size), 224)
        self.assertLessEqual(cropped_norm.size[0], chart.size[0])
        self.assertLessEqual(cropped_norm.size[1], chart.size[1])

        # 3. Full-frame crop (>= 98% area) must be rejected as a no-op.
        noop_crop, noop_valid, _ = apply_crop_and_zoom(chart, [0, 0, 800, 660], coord_space="pixel")
        self.assertFalse(noop_valid)
        self.assertIsNone(noop_crop)

        # 4. Inverted box must be rejected.
        bad_crop, bad_valid, _ = apply_crop_and_zoom(chart, [500, 500, 200, 100], coord_space="pixel")
        self.assertFalse(bad_valid)
        self.assertIsNone(bad_crop)

    def test_counterfactual_visual_perturbations(self):
        """raw_copy must leave pixels identical; random_box must highlight a distractor row instead."""
        chart = _make_synthetic_bar_chart()

        none_img, none_valid, none_msg = apply_chart_focus(
            chart,
            targets=["Ferrari"],
            bbox_map=SAMPLE_Y_BBOXES,
            mode="highlight",
            perturbation="none",
        )
        raw_diag: dict = {}
        raw_img, raw_valid, raw_msg = apply_chart_focus(
            chart,
            targets=["Ferrari"],
            bbox_map=SAMPLE_Y_BBOXES,
            mode="highlight",
            perturbation="raw_copy",
            diagnostics_out=raw_diag,
        )
        self.assertTrue(none_valid)
        self.assertTrue(raw_valid)
        self.assertFalse(images_pixels_changed(chart, raw_img))
        self.assertEqual(raw_msg, none_msg)
        self.assertNotIn("counterfactual", raw_msg)
        self.assertFalse(raw_diag["perturbation_degenerate"])
        self.assertIsNone(raw_diag["random_box_iou"])

        rand_diag: dict = {}
        rand_img, rand_valid, rand_msg = apply_chart_focus(
            chart,
            targets=["Ferrari"],
            bbox_map=SAMPLE_Y_BBOXES,
            mode="highlight",
            perturbation="random_box",
            rng=random.Random(0),
            diagnostics_out=rand_diag,
        )
        self.assertTrue(rand_valid)
        self.assertEqual(rand_msg, none_msg)
        self.assertFalse(rand_diag["perturbation_degenerate"])
        self.assertEqual(rand_diag["random_box_iou"], 0.0)
        # Ferrari center pixel must stay unedited because random_box chose a distractor.
        ferrari = SAMPLE_Y_BBOXES["Ferrari"]
        fx, fy = (ferrari["x1"] + ferrari["x2"]) // 2, (ferrari["y1"] + ferrari["y2"]) // 2
        self.assertEqual(rand_img.getpixel((fx, fy)), chart.getpixel((fx, fy)))
        self.assertTrue(images_pixels_changed(chart, rand_img))
        self.assertIsNotNone(none_img)

    def test_counterfactual_text_parity_and_noop_boundary_parity(self):
        """All perturbation modes must share identical messages and no-op rejection boundaries."""
        chart = _make_synthetic_bar_chart()

        # 1. Focus mode message parity for highlight / draw / mask.
        for mode in ("highlight", "draw", "mask"):
            msgs = []
            for pert in ("none", "raw_copy", "random_box"):
                img, valid, msg = apply_chart_focus(
                    chart,
                    targets=["Ferrari"],
                    bbox_map=SAMPLE_Y_BBOXES,
                    mode=mode,
                    perturbation=pert,
                )
                self.assertTrue(valid, f"{mode}/{pert}: {msg}")
                self.assertIsNotNone(img)
                msgs.append(msg)
            self.assertEqual(msgs[0], msgs[1])
            self.assertEqual(msgs[0], msgs[2])

        # 2. Mask all labels must be rejected identically under raw_copy and random_box too.
        for pert in ("none", "raw_copy", "random_box"):
            img, valid, _ = apply_chart_focus(
                chart,
                targets=list(SAMPLE_Y_BBOXES.keys()),
                bbox_map=SAMPLE_Y_BBOXES,
                mode="mask",
                perturbation=pert,
            )
            self.assertFalse(valid)
            self.assertIsNone(img)

        # 3. Zero-area bbox producing no pixel change must be rejected under raw_copy too.
        zero_bboxes = {"Zero": {"x1": 10, "y1": 10, "x2": 10, "y2": 10}}
        for pert in ("none", "raw_copy", "random_box"):
            img, valid, _ = apply_chart_focus(chart, targets=["Zero"], bbox_map=zero_bboxes, perturbation=pert)
            self.assertFalse(valid)
            self.assertIsNone(img)

        # 4. Crop message parity (requested orig_box + expected zoomed size) and full-frame no-op parity.
        crop_msgs = []
        for pert in ("none", "raw_copy", "random_box"):
            cropped, valid, msg = apply_crop_and_zoom(
                chart, [5, 38, 795, 72], coord_space="pixel", min_output_side=224, perturbation=pert
            )
            self.assertTrue(valid, f"crop/{pert}: {msg}")
            self.assertIsNotNone(cropped)
            self.assertNotIn("counterfactual", msg)
            crop_msgs.append(msg)
        self.assertEqual(crop_msgs[0], crop_msgs[1])
        self.assertEqual(crop_msgs[0], crop_msgs[2])

        for pert in ("none", "raw_copy", "random_box"):
            noop_img, noop_valid, _ = apply_crop_and_zoom(chart, [0, 0, 800, 660], perturbation=pert)
            self.assertFalse(noop_valid)
            self.assertIsNone(noop_img)

    async def test_random_box_determinism_and_degeneracy_extra_fields(self):
        """random_box must be deterministic across calls/workers and log degeneracy + IoU on extra_fields."""
        chart = _make_synthetic_bar_chart()

        # 1. Focus random_box determinism independent of global random state and dict key order.
        reversed_bboxes = dict(reversed(list(SAMPLE_Y_BBOXES.items())))
        random.seed(1)
        img_a, ok_a, _ = apply_chart_focus(
            chart, targets=["Ferrari"], bbox_map=SAMPLE_Y_BBOXES, perturbation="random_box"
        )
        random.seed(99999)
        img_b, ok_b, _ = apply_chart_focus(
            chart, targets=["Ferrari"], bbox_map=reversed_bboxes, perturbation="random_box"
        )
        self.assertTrue(ok_a and ok_b)
        self.assertEqual(img_a.tobytes(), img_b.tobytes())

        # 2. Single-label bbox_map triggers focus random_box degeneracy -> recorded on agent_data.extra_fields.
        focus_tool = ChartFocusTool({"perturbation": "random_box"})
        single_bbox = {"Ferrari": SAMPLE_Y_BBOXES["Ferrari"]}
        inst_id, _ = await focus_tool.create(
            create_kwargs={"y_values_bbox": json.dumps(single_bbox), "orig_size": list(ORIG_CHART_SIZE)}
        )
        agent_focus = _FakeAgentData(image_data=[chart])
        resp, _, metrics = await focus_tool.execute(
            inst_id, {"axis": "y", "targets": ["Ferrari"], "mode": "highlight"}, agent_data=agent_focus
        )
        await focus_tool.release(inst_id)
        self.assertTrue(metrics["tool_valid"])
        self.assertTrue(metrics["perturbation_degenerate"])
        self.assertEqual(metrics["random_box_iou"], 1.0)
        self.assertTrue(agent_focus.extra_fields["vistool_perturbation_degenerate"])
        self.assertEqual(agent_focus.extra_fields["vistool_random_box_iou"], 1.0)
        self.assertEqual(resp.text, "Focused on ['Ferrari'] using highlight.")

        # 3. Crop random_box determinism and min-IoU placement for a wide bar strip.
        random.seed(7)
        diag_strip_a: dict = {}
        crop_a, ok_ca, msg_ca = apply_crop_and_zoom(
            chart, [5, 38, 795, 72], perturbation="random_box", diagnostics_out=diag_strip_a
        )
        random.seed(123456)
        diag_strip_b: dict = {}
        crop_b, ok_cb, msg_cb = apply_crop_and_zoom(
            chart, [5, 38, 795, 72], perturbation="random_box", diagnostics_out=diag_strip_b
        )
        self.assertTrue(ok_ca and ok_cb)
        self.assertEqual(crop_a.tobytes(), crop_b.tobytes())
        self.assertEqual(msg_ca, msg_cb)
        self.assertEqual(diag_strip_a["random_box_iou"], 0.0)
        self.assertFalse(diag_strip_a["perturbation_degenerate"])

        # 4. Huge crop box unavoidably overlaps -> flagged as degenerate with recorded IoU > 0.5.
        crop_tool = ImageCropZoomTool({"perturbation": "random_box", "coord_space": "pixel"})
        crop_inst, _ = await crop_tool.create()
        agent_crop = _FakeAgentData(image_data=[chart])
        _, _, crop_metrics = await crop_tool.execute(crop_inst, {"bbox_2d": [0, 0, 750, 600]}, agent_data=agent_crop)
        await crop_tool.release(crop_inst)
        self.assertTrue(crop_metrics["tool_valid"])
        self.assertTrue(crop_metrics["perturbation_degenerate"])
        self.assertGreater(crop_metrics["random_box_iou"], 0.5)
        self.assertTrue(agent_crop.extra_fields["vistool_perturbation_degenerate"])
        self.assertGreater(agent_crop.extra_fields["vistool_random_box_iou"], 0.5)

    async def test_create_parses_json_string_bbox_metadata(self):
        """Parquet stores bbox maps as JSON strings; create() must parse strings and still accept dicts."""
        tool = ChartFocusTool({})
        inst_id, _ = await tool.create(
            create_kwargs={
                "x_values_bbox": "{}",
                "y_values_bbox": json.dumps(SAMPLE_Y_BBOXES),
                "orig_size": list(ORIG_CHART_SIZE),
            }
        )
        state = tool._instance_dict[inst_id]
        self.assertEqual(state["x_values_bbox"], {})
        self.assertEqual(state["y_values_bbox"], SAMPLE_Y_BBOXES)

        inst_id_dict, _ = await tool.create(
            create_kwargs={"y_values_bbox": SAMPLE_Y_BBOXES, "orig_size": list(ORIG_CHART_SIZE)}
        )
        self.assertEqual(tool._instance_dict[inst_id_dict]["y_values_bbox"], SAMPLE_Y_BBOXES)

        inst_id_bad, _ = await tool.create(create_kwargs={"y_values_bbox": "{not valid json"})
        self.assertEqual(tool._instance_dict[inst_id_bad]["y_values_bbox"], {})
        for inst in (inst_id, inst_id_dict, inst_id_bad):
            await tool.release(inst)

    async def test_yaml_registry_and_tool_agent_loop_integration(self):
        """Tools loaded from YAML must execute cleanly via ToolAgentLoop._call_tool and track extra_fields."""
        repo_root = Path(__file__).resolve().parents[4]
        yaml_path = repo_root / "examples" / "vistool_trainer" / "configs" / "chart_vision_tools.yaml"
        loaded_tools = initialize_tools_from_config(str(yaml_path))
        tools_by_name = {tool.name: tool for tool in loaded_tools}

        self.assertIn("focus_chart_region", tools_by_name)
        self.assertIn("crop_and_zoom", tools_by_name)
        self.assertIsInstance(tools_by_name["focus_chart_region"], ChartFocusTool)
        self.assertIsInstance(tools_by_name["crop_and_zoom"], ImageCropZoomTool)

        mock_loop = MagicMock(spec=ToolAgentLoop)
        mock_loop.tools = tools_by_name
        mock_loop.max_tool_response_length = 1024
        mock_loop.tool_response_truncate_side = "middle"
        mock_loop._call_tool = ToolAgentLoop._call_tool.__get__(mock_loop, ToolAgentLoop)

        resized_chart = _make_synthetic_bar_chart((560, 448))
        tools_kwargs = {
            "focus_chart_region": {
                "create_kwargs": {
                    "y_values_bbox": json.dumps(SAMPLE_Y_BBOXES),
                    "orig_size": list(ORIG_CHART_SIZE),
                }
            }
        }
        agent_data = _FakeAgentData(image_data=[resized_chart], tools_kwargs=tools_kwargs)

        # 1. Valid focus call returns ToolResponse(image=[edited_img]) and increments vistool_valid_calls.
        valid_call = _FakeFunctionCall(
            name="focus_chart_region",
            arguments=json.dumps({"axis": "y", "targets": ["Ferrari"], "mode": "highlight"}),
        )
        resp, reward, metrics = await mock_loop._call_tool(valid_call, tools_kwargs, agent_data)
        self.assertEqual(reward, 0.0)
        self.assertTrue(metrics["tool_valid"])
        self.assertIsNotNone(resp.image)
        self.assertEqual(len(resp.image), 1)
        self.assertEqual(agent_data.extra_fields["vistool_valid_calls"], 1)

        # 2. Invalid target triggers no-op guard: image=None and vistool_valid_calls stays 1.
        bad_call = _FakeFunctionCall(
            name="focus_chart_region",
            arguments=json.dumps({"axis": "y", "targets": ["UnknownBar"], "mode": "highlight"}),
        )
        bad_resp, _, bad_metrics = await mock_loop._call_tool(bad_call, tools_kwargs, agent_data)
        self.assertFalse(bad_metrics["tool_valid"])
        self.assertIsNone(bad_resp.image)
        self.assertEqual(agent_data.extra_fields["vistool_total_calls"], 2)
        self.assertEqual(agent_data.extra_fields["vistool_valid_calls"], 1)

        # 3. Annotation-free crop_and_zoom uses pixel coords of the 560x448 input image (Qwen2.5-VL native).
        crop_call = _FakeFunctionCall(
            name="crop_and_zoom",
            arguments=json.dumps({"bbox_2d": [0, 20, 560, 55], "label": "Ferrari bar"}),
        )
        crop_resp, _, crop_metrics = await mock_loop._call_tool(crop_call, {}, agent_data)
        self.assertTrue(crop_metrics["tool_valid"])
        self.assertIsNotNone(crop_resp.image)
        self.assertEqual(len(crop_resp.image), 1)
        self.assertEqual(agent_data.extra_fields["vistool_valid_calls"], 2)


if __name__ == "__main__":
    unittest.main()
