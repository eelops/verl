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

"""CPU unit tests for GAPO, MR.DAPO advantage estimators, and ChartQA V1 preprocessing."""

import io
import json
import os
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image
from tensordict import TensorDict

from examples.data_preprocess.chartqa_vcot_multiturn_w_tool import build_verl_record
from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.trainer_utils import compute_advantage


def _make_batch(
    rewards: list[float],
    uids: list[str],
    response_masks: list[list[int]],
    tool_valid: list[float],
    tool_total_calls: list[float],
) -> DataProto:
    bsz = len(rewards)
    resp_len = len(response_masks[0])
    token_rewards = torch.zeros((bsz, resp_len), dtype=torch.float32)
    mask_t = torch.tensor(response_masks, dtype=torch.long)
    for i, r in enumerate(rewards):
        # Put scalar outcome reward on the last active action token.
        active = torch.nonzero(mask_t[i], as_tuple=False)
        last_idx = int(active[-1].item()) if active.numel() > 0 else resp_len - 1
        token_rewards[i, last_idx] = r

    return DataProto(
        batch=TensorDict(
            {
                "token_level_rewards": token_rewards,
                "response_mask": mask_t,
            },
            batch_size=[bsz],
        ),
        non_tensor_batch={
            "uid": np.array(uids, dtype=object),
            "tool_valid": np.array(tool_valid, dtype=object),
            "tool_total_calls": np.array(tool_total_calls, dtype=object),
        },
    )


class TestVisToolAlgosOnCPU(unittest.TestCase):
    """Verify GAPO, MR.DAPO credit assignment cases, and ChartQA V1 record preprocessing."""

    def test_gapo_avoids_per_group_std_amplification_and_respects_action_mask(self):
        """GAPO must center without dividing by tiny group std and zero out response_mask=0 tokens."""
        # Group A (near-unanimous easy): [1.0, 1.0, 1.0, 0.9] -> tiny std (~0.05)
        # Group B (balanced hard):       [1.0, 1.0, 0.0, 0.0] -> large std (~0.577)
        masks = [
            [1, 0, 0, 1],  # Middle 2 tokens simulate tool observation / inserted image pads!
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
        ]
        data = _make_batch(
            rewards=[1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 0.0, 0.0],
            uids=["easy"] * 4 + ["hard"] * 4,
            response_masks=masks,
            tool_valid=[0.0] * 8,
            tool_total_calls=[0.0] * 8,
        )

        # Standard GRPO inflates easy-group outlier (-0.1 / 0.05 = -2.0) far above hard-group (-0.5 / 0.577 = -0.87).
        grpo_out = compute_advantage(data, adv_estimator=core_algos.AdvantageEstimator.GRPO)
        grpo_easy_outlier = abs(float(grpo_out.batch["advantages"][3, 0].item()))
        grpo_hard_miss = abs(float(grpo_out.batch["advantages"][6, 0].item()))
        self.assertGreater(grpo_easy_outlier, grpo_hard_miss)

        # GAPO keeps raw centered gaps: easy outlier |-0.075| < hard miss |-0.5|.
        gapo_out = compute_advantage(data, adv_estimator="gapo")
        gapo_adv = gapo_out.batch["advantages"]
        self.assertAlmostEqual(float(gapo_adv[3, 0].item()), -0.075, places=5)
        self.assertAlmostEqual(float(gapo_adv[6, 0].item()), -0.5, places=5)
        # Middle tool/image observation tokens (mask == 0) must receive exact 0.0 advantage.
        self.assertEqual(float(gapo_adv[0, 1].item()), 0.0)
        self.assertEqual(float(gapo_adv[0, 2].item()), 0.0)

    def test_mr_dapo_hard_chart_rewards_necessary_tool_use(self):
        """Case A: When tool rollouts succeed (1.0) and direct rollouts fail (0.0), tool winners get extra boost."""
        # 2 valid-tool rollouts -> 1.0; 2 direct rollouts -> 0.0 (empirical tool_gain = +1.0)
        masks = [[1, 0, 1, 1], [1, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]]
        data = _make_batch(
            rewards=[1.0, 1.0, 0.0, 0.0],
            uids=["hard_q"] * 4,
            response_masks=masks,
            tool_valid=[1.0, 1.0, 0.0, 0.0],
            tool_total_calls=[1.0, 1.0, 0.0, 0.0],
        )

        gapo_adv = compute_advantage(data, adv_estimator="gapo").batch["advantages"]
        mr_adv = compute_advantage(data, adv_estimator="mr_dapo").batch["advantages"]

        # Base centered advantage for winners is +0.5; MR.DAPO adds tool_necessity_weight * 1.0 = +0.5 -> +1.0.
        self.assertAlmostEqual(float(gapo_adv[0, 0].item()), 0.5, places=5)
        self.assertAlmostEqual(float(mr_adv[0, 0].item()), 1.0, places=5)
        # Observation token (index 1) remains strictly masked at 0.0.
        self.assertEqual(float(mr_adv[0, 1].item()), 0.0)

    def test_mr_dapo_easy_chart_prefers_concise_direct_answers(self):
        """Case B: When all rollouts score 1.0, MR.DAPO breaks ties in favor of direct answers over redundant tools."""
        masks = [[1, 0, 1, 1], [1, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]]
        data = _make_batch(
            rewards=[1.0, 1.0, 1.0, 1.0],
            uids=["easy_q"] * 4,
            response_masks=masks,
            tool_valid=[1.0, 1.0, 0.0, 0.0],
            tool_total_calls=[1.0, 1.0, 0.0, 0.0],
        )

        mr_adv = compute_advantage(data, adv_estimator="mr_dapo").batch["advantages"]
        tool_adv = float(mr_adv[0, 0].item())
        direct_adv = float(mr_adv[2, 0].item())

        # Direct answers get positive advantage; redundant tool calls get equal-opposite negative advantage.
        self.assertGreater(direct_adv, 0.0)
        self.assertLess(tool_adv, 0.0)
        self.assertAlmostEqual(direct_adv + tool_adv, 0.0, places=5)

    def test_mr_dapo_penalizes_broken_noop_tool_calls(self):
        """Case C: Broken/no-op tool calls (tool_total_calls>0, tool_valid==0) must be penalized."""
        masks = [[1, 1, 1, 0], [1, 1, 0, 0]]
        data = _make_batch(
            rewards=[1.0, 1.0],
            uids=["lucky_q"] * 2,
            response_masks=masks,
            tool_valid=[0.0, 0.0],
            tool_total_calls=[1.0, 0.0],
        )

        mr_adv = compute_advantage(data, adv_estimator="mr_dapo").batch["advantages"]
        # Row 0 attempted a broken/no-op tool call; row 1 answered cleanly without broken calls.
        self.assertLess(float(mr_adv[0, 0].item()), float(mr_adv[1, 0].item()))
        self.assertAlmostEqual(float(mr_adv[0, 0].item()), -0.1, places=5)
        self.assertAlmostEqual(float(mr_adv[1, 0].item()), 0.0, places=5)

    def test_chartqa_preprocess_record_schema_aligns_with_verl_v1(self):
        """Data preprocess record must match ToolAgentLoop schema and carry orig_size for smart_resize."""
        buf = io.BytesIO()
        Image.new("RGB", (800, 660), color=(255, 255, 255)).save(buf, format="PNG")
        sample = {
            "id": "two_col_103562",
            "question": "As of 2021, how many championship titles had Ferrari won?",
            "answer": "16",
            "source": "chartqa_h_bar",
            "x_values": [],
            "y_values": ["Ferrari", "Williams"],
            "x_values_bbox": [],
            "y_values_bbox": [
                {"x1": 5, "y1": 38, "x2": 795, "y2": 72},
                {"x1": 5, "y1": 78, "x2": 795, "y2": 112},
            ],
        }
        row = build_verl_record(sample, image_bytes=buf.getvalue(), orig_size=(800, 660), split="train", idx=0)

        self.assertEqual(row["data_source"], "chartqa_vcot")
        self.assertEqual(row["agent_name"], "tool_agent")
        self.assertEqual(row["reward_model"]["ground_truth"], "16")
        focus_kwargs = row["extra_info"]["tools_kwargs"]["focus_chart_region"]["create_kwargs"]
        self.assertEqual(focus_kwargs["orig_size"], [800, 660])
        self.assertIsInstance(focus_kwargs["y_values_bbox"], str)
        self.assertEqual(json.loads(focus_kwargs["x_values_bbox"]), {})
        self.assertIn("Ferrari", json.loads(focus_kwargs["y_values_bbox"]))
        self.assertNotIn("crop_and_zoom", row["extra_info"]["tools_kwargs"])
        self.assertIn("Available y-axis labels", row["prompt"][1]["content"])

        # Regression: heterogeneous labels and empty bbox maps must serialize to Parquet without PyArrow struct errors.
        from datasets import Dataset

        x_sample = dict(
            sample, x_values=["Q1", "Q2"], y_values=[], x_values_bbox=[{"x1": 0, "y1": 0, "x2": 10, "y2": 10}] * 2
        )
        x_sample["y_values_bbox"] = []
        row_x = build_verl_record(x_sample, image_bytes=buf.getvalue(), orig_size=(800, 660), split="train", idx=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "train.parquet")
            Dataset.from_list([row, row_x]).to_parquet(out_path)
            self.assertTrue(os.path.isfile(out_path))


if __name__ == "__main__":
    unittest.main()
