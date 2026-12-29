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

"""CPU unit tests for VisTool-RL 2.0 (CalculatorTool, high-res zoom_in, v2 reward, data isolation)."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from examples.data_preprocess.chartqa_v2_multiturn_w_tool import (
    build_v2_record,
    downsample_image_bytes,
    extract_chart_id,
    isolate_train_dev_by_chart,
)
from verl.experimental.agent_loop.tools.calculator_tool import CalculatorTool, evaluate_math_expression
from verl.experimental.agent_loop.tools.chart_vision_tool import ImageCropZoomTool
from verl.experimental.reward_loop.reward_score import default_compute_score
from verl.experimental.reward_loop.reward_score.chartqa_vcot import compute_score


@dataclass
class _FakeAgentData:
    image_data: list[Image.Image] = field(default_factory=list)
    extra_fields: dict = field(default_factory=dict)


class TestVisToolV2OnCPU(unittest.IsolatedAsyncioTestCase):
    """Verify VisTool-RL 2.0 tools, high-res zoom mapping, reward penalties, and chart isolation."""

    def test_calculator_safe_evaluator(self):
        val, ok, msg = evaluate_math_expression("(358.2 - 271.6) / 271.6 * 100")
        self.assertTrue(ok)
        self.assertAlmostEqual(val, 31.885125184, places=5)
        payload = json.loads(msg)
        self.assertEqual(payload["result"], "31.885125")

        # Supports safe functions & unicode operators
        val2, ok2, _ = evaluate_math_expression("round(mean([10, 20, 30]) × 1.5, 2)")
        self.assertTrue(ok2)
        self.assertAlmostEqual(val2, 30.0)

        # Rejects division by zero, arbitrary code execution, attribute traversal, and huge powers
        for bad in [
            "1 / 0",
            "__import__('os').system('echo pwn')",
            "(1).__class__.__bases__",
            "2 ** 50000",
            "",
            "import math",
        ]:
            _, ok_bad, _ = evaluate_math_expression(bad)
            self.assertFalse(ok_bad, f"Expected failure for {bad!r}")

    async def test_calculator_tool_records_agent_data_state(self):
        tool = CalculatorTool(config={"type": "native", "max_expr_len": 256, "valid_tool_reward": 0.0})
        agent_data = _FakeAgentData()
        inst_id, _ = await tool.create()

        resp_ok, rew_ok, meta_ok = await tool.execute(inst_id, {"expression": "120 + 45.5"}, agent_data=agent_data)
        self.assertTrue(meta_ok["tool_valid"])
        self.assertEqual(rew_ok, 0.0)
        self.assertIn("165.5", resp_ok.text)

        _, _, meta_bad = await tool.execute(inst_id, {"expression": "1 / 0"}, agent_data=agent_data)
        self.assertFalse(meta_bad["tool_valid"])

        # Double-encoded JSON string arguments from VLM should record invalid cleanly instead of raising AttributeError.
        _, _, meta_str = await tool.execute(inst_id, '{"expression": "10"}', agent_data=agent_data)  # type: ignore[arg-type]
        self.assertFalse(meta_str["tool_valid"])
        await tool.release(inst_id)

        self.assertEqual(agent_data.extra_fields["vistool_total_calls"], 3)
        self.assertEqual(agent_data.extra_fields["vistool_valid_calls"], 1)
        self.assertEqual(len(agent_data.extra_fields["vistool_history"]), 3)

    async def test_zoom_in_maps_thumbnail_coords_to_high_res_raw_image(self):
        # Create a 1200x900 high-res image with a distinct red marker in the top-left quadrant [120, 90, 480, 360].
        hi_res = Image.new("RGB", (1200, 900), color=(255, 255, 255))
        draw = ImageDraw.Draw(hi_res)
        # Draw fine 1px alternating green/red stripes inside the target region that blur away at low resolution.
        for x in range(180, 420, 4):
            draw.line([(x, 120), (x, 330)], fill=(220, 20, 20), width=2)
            draw.line([(x + 2, 120), (x + 2, 330)], fill=(20, 200, 20), width=2)

        thumb = hi_res.resize((400, 300), resample=Image.Resampling.BICUBIC)
        agent_data = _FakeAgentData(image_data=[thumb])

        with tempfile.TemporaryDirectory() as tmpdir:
            hi_path = Path(tmpdir) / "hi.png"
            hi_res.save(hi_path, format="PNG")

            tool = ImageCropZoomTool(
                config={"type": "native", "coord_space": "pixel", "crop_from_raw_image": True, "min_output_side": 224}
            )
            inst_id, _ = await tool.create(
                create_kwargs={
                    "raw_image_path": str(hi_path),
                    "orig_size": [1200, 900],
                    "thumb_size": [400, 300],
                }
            )
            # Predict pixel coordinates in THUMBNAIL space (400x300): [40, 30, 160, 120] -> maps to [120, 90, 480, 360]
            resp, _, meta = await tool.execute(inst_id, {"bbox_2d": [40, 30, 160, 120]}, agent_data=agent_data)
            await tool.release(inst_id)

        self.assertTrue(meta["tool_valid"])
        self.assertIsNotNone(resp.image)
        cropped = resp.image[0]
        # Mapped crop is 360x270 on the high-res image (larger than 224, so exact native high-res crop!).
        self.assertEqual(cropped.size, (360, 270))
        arr = np.asarray(cropped)
        # Verify sharp unblurred red/green pixels from the original high-res image survived!
        self.assertGreater(int((arr[:, :, 0] > 200).sum()), 1000)
        self.assertGreater(int((arr[:, :, 1] > 180).sum()), 1000)

    def test_v2_reward_penalizes_invalid_calls_and_tracks_chaining(self):
        extra = {
            "vistool_total_calls": 3,
            "vistool_valid_calls": 2,
            "vistool_history": [
                {"tool": "zoom_in", "valid": True},
                {"tool": "calculator", "valid": False},
                {"tool": "calculator", "valid": True},
            ],
            "num_turns": 3,
        }
        # v1 default preset keeps invalid_tool_penalty=0.0
        res_v1 = default_compute_score("chartqa_vcot", "FINAL ANSWER: 31.89%. TERMINATE", "31.89%", extra_info=extra)
        self.assertAlmostEqual(res_v1["score"], 1.0)
        self.assertEqual(res_v1["multi_tool_chain"], 1.0)

        # v2 preset applies -0.10 per invalid tool call and 0.0 per valid call
        res_v2 = default_compute_score("chartqa_v2", "FINAL ANSWER: 31.89%. TERMINATE", "31.89%", extra_info=extra)
        self.assertAlmostEqual(res_v2["acc"], 1.0)
        self.assertAlmostEqual(res_v2["score"], 0.90)
        self.assertEqual(res_v2["tool_invalid_calls"], 1.0)
        self.assertEqual(res_v2["calc_valid_calls"], 1.0)
        self.assertEqual(res_v2["zoom_valid_calls"], 1.0)
        self.assertEqual(res_v2["multi_tool_chain"], 1.0)

        # Clean direct answer has zero penalty
        res_direct = compute_score(
            "FINAL ANSWER: 2023. TERMINATE", "2023", extra_info={}, invalid_tool_penalty=0.10, tool_cost_penalty=0.0
        )
        self.assertAlmostEqual(res_direct["score"], 1.0)

    def test_chart_id_isolation_and_no_axis_leak_in_v2_preprocessor(self):
        train = [{"id": f"t{i}", "image": f"ChartQA/train/png/chart_{i // 2}.png", "question": "q", "answer": "1"} for i in range(40)]
        val = [{"id": f"v{i}", "image": f"ChartQA/val/png/chart_val_{i}.png", "question": "q", "answer": "1"} for i in range(6)]
        test = [{"id": "x0", "image": "ChartQA/test/png/chart_0.png", "question": "q", "answer": "1"}]

        new_train, new_dev = isolate_train_dev_by_chart(train, val, test, target_dev_size=14, seed=42)
        train_c = {extract_chart_id(r) for r in new_train}
        dev_c = {extract_chart_id(r) for r in new_dev}
        test_c = {extract_chart_id(r) for r in test}
        self.assertTrue(train_c.isdisjoint(dev_c))
        self.assertTrue(train_c.isdisjoint(test_c))
        self.assertTrue(dev_c.isdisjoint(test_c))
        self.assertGreaterEqual(len(new_dev), 14)

        # Verify no axis label leak in prompt and proper downsampling
        buf = Image.new("RGB", (840, 560), color=(255, 255, 255))
        import io as _io

        raw_io = _io.BytesIO()
        buf.save(raw_io, format="PNG")
        thumb_bytes, thumb_size = downsample_image_bytes(raw_io.getvalue(), (840, 560), thumb_scale=0.5)
        self.assertEqual(thumb_size, (420, 280))

        row = build_v2_record(
            {"id": "1", "image": "c.png", "question": "What is A+B?", "answer": "5", "x_values": ["A", "B"]},
            image_bytes=thumb_bytes,
            orig_size=(840, 560),
            thumb_size=thumb_size,
            raw_image_path="/tmp/c.png",
            split="train",
            idx=0,
            tool_mode="zoom_calc",
        )
        self.assertEqual(row["data_source"], "chartqa_v2")
        self.assertNotIn("Available x-axis labels", row["prompt"][1]["content"])
        self.assertIn("zoom_in", row["extra_info"]["tools_kwargs"])

    def test_synthetic_chart_generator_produces_valid_rl_and_sft(self):
        try:
            from examples.data_preprocess.generate_synthetic_charts import generate_split
        except ImportError as exc:
            self.skipTest(f"Optional synthetic generator dependency missing: {exc}")
        with tempfile.TemporaryDirectory() as tmpdir:
            rl_rows, sft_rows = generate_split(
                "train",
                6,
                out_dir=Path(tmpdir),
                seed=123,
                tool_mode="zoom_calc",
                thumb_scale=0.35,
                export_sft=True,
            )
            self.assertEqual(len(rl_rows), 6)
            self.assertEqual(len(sft_rows), 6)
            for row in rl_rows:
                self.assertEqual(row["data_source"], "chartqa_v2")
                self.assertTrue(Path(row["extra_info"]["orig_image_path"]).is_file())
                expr = row["extra_info"]["oracle_expression"]
                if expr:
                    val, ok, _ = evaluate_math_expression(expr)
                    self.assertTrue(ok, f"Oracle expression failed: {expr}")
                    res = compute_score(f"FINAL ANSWER: {val}. TERMINATE", row["reward_model"]["ground_truth"])
                    self.assertEqual(res["acc"], 1.0, f"Oracle expr mismatch: {val} vs {row['reward_model']['ground_truth']}")

    def test_sft_assistant_only_loss_masking_and_hermes_parser(self):
        from examples.vistool_trainer.eval_v2_benchmark import parse_hermes_tool_call
        from examples.vistool_trainer.train_sft_v2 import mask_assistant_only_labels

        # Simulate: <|im_start|> user ... <|im_end|> <|im_start|> assistant \n A1 A2 <|im_end|> <|im_start|> user tool <|im_end|> <|im_start|> assistant \n B1 <|im_end|>
        IM_START, IM_END, USER, ASST, NL = 151644, 151645, 872, 77091, 198
        seq = [
            IM_START, USER, NL, 10, 11, IM_END,
            IM_START, ASST, NL, 20, 21, IM_END,
            IM_START, USER, NL, 30, 31, IM_END,
            IM_START, ASST, NL, 40, IM_END,
        ]
        labels = mask_assistant_only_labels(
            seq, im_start_id=IM_START, im_end_id=IM_END, assistant_prefix_ids=[ASST, NL]
        )
        expected = [
            -100, -100, -100, -100, -100, -100,
            -100, -100, -100, 20, 21, IM_END,
            -100, -100, -100, -100, -100, -100,
            -100, -100, -100, 40, IM_END,
        ]
        self.assertEqual(labels, expected)

        parsed = parse_hermes_tool_call(
            'Let me compute.\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "10 + 5"}}\n</tool_call>'
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed[0], "calculator")
        self.assertEqual(parsed[1], {"expression": "10 + 5"})
        self.assertIsNone(parsed[2])
        self.assertIsNone(parse_hermes_tool_call("FINAL ANSWER: 15. TERMINATE"))

    def test_v3_zoom_cap_padding_and_clean_ablation_prompts(self):
        from examples.vistool_trainer.eval_v2_benchmark import select_system_prompt
        from verl.experimental.agent_loop.tools.chart_vision_tool import _compute_zoomed_size, apply_crop_and_zoom

        # 1. _compute_zoomed_size must never upscale a skinny bar strip past original dimensions.
        self.assertEqual(_compute_zoomed_size((790, 34), 224, max_size=(800, 660)), (800, 34))
        self.assertEqual(_compute_zoomed_size((100, 80), 224, max_size=(800, 660)), (280, 224))

        # 2. Lightweight bbox padding expands crop context while staying clamped to image bounds.
        img = Image.new("RGB", (1000, 800), color=(255, 255, 255))
        cropped, ok, _ = apply_crop_and_zoom(
            img, [200, 200, 500, 400], coord_space="pixel", min_output_side=224, bbox_pad_ratio=0.08
        )
        self.assertTrue(ok and cropped is not None)
        # 300x200 padded by 8% -> 24px each side horizontally (348) and 16px each side vertically (232).
        self.assertEqual(cropped.size, (348, 232))

        # 3. Clean ablation prompt must scrub disabled tools completely.
        p_no_calc = select_system_prompt("agent", {"calculator"})
        self.assertIn("zoom_in", p_no_calc)
        self.assertNotIn("calculator", p_no_calc)

        p_no_zoom = select_system_prompt("agent", {"zoom_in"})
        self.assertIn("calculator", p_no_zoom)
        self.assertNotIn("zoom_in", p_no_zoom)

        p_none = select_system_prompt("agent", {"zoom_in", "calculator"})
        self.assertNotIn("zoom_in", p_none)
        self.assertNotIn("calculator", p_none)


if __name__ == "__main__":
    unittest.main()
