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

import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from tensordict import NonTensorStack, TensorDict

from examples.data_preprocess.chartqa_vcot_multiturn_w_tool import build_verl_record
from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.trainer_utils import compute_advantage
from verl.trainer.ppo.vistool_algos import (
    compute_mr_dapo_diagnostics,
    compute_vistool_step_metrics,
    extract_reward_extra_info_batch,
    normalize_extra_fields_rows,
)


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


def _import_trainer_base_with_stubs():
    """Import V1 ``trainer_base`` even when optional runtime deps are absent locally."""
    if "transfer_queue" not in sys.modules and importlib.util.find_spec("transfer_queue") is None:
        tq_mod = types.ModuleType("transfer_queue")

        class _StubKVBatchMeta:
            def __init__(self, keys=None, partition_id="train", tags=None):
                self.keys = keys or []
                self.partition_id = partition_id
                self.tags = tags or []

        tq_mod.KVBatchMeta = _StubKVBatchMeta
        sys.modules["transfer_queue"] = tq_mod
    if "torchdata" not in sys.modules and importlib.util.find_spec("torchdata") is None:
        td_mod = types.ModuleType("torchdata")
        sd_mod = types.ModuleType("torchdata.stateful_dataloader")

        class _StubStatefulDataLoader:
            pass

        sd_mod.StatefulDataLoader = _StubStatefulDataLoader
        td_mod.stateful_dataloader = sd_mod
        sys.modules["torchdata"] = td_mod
        sys.modules["torchdata.stateful_dataloader"] = sd_mod
    from verl.trainer.ppo.v1 import trainer_base

    return trainer_base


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

    def test_mr_dapo_excludes_invalid_tool_calls_from_direct_group(self):
        """Broken tool calls (N) must not count as direct answers (D) in the tool-gain baseline."""
        # 2 valid-tool rollouts (reward 1.0), 1 broken/no-op tool call (reward 0.0),
        # 1 direct answer (reward 1.0). Correct direct mean is 1.0 -> tool_gain = 0
        # (conciseness tie-break). Contaminating D with N would give direct_mean=0.5,
        # fake tool_gain=+0.5, and wrongly reward tool use.
        data = _make_batch(
            rewards=[1.0, 1.0, 0.0, 1.0],
            uids=["q"] * 4,
            response_masks=[[1, 1], [1, 1], [1, 1], [1, 1]],
            tool_valid=[1.0, 1.0, 0.0, 0.0],
            tool_total_calls=[1.0, 1.0, 1.0, 0.0],
        )
        mr_adv = compute_advantage(data, adv_estimator="mr_dapo").batch["advantages"][:, 0]

        # Exact expected values: base = [0.25, 0.25, -0.75, 0.25];
        # conciseness shaping centered over T and D only = [-0.10, -0.10, 0.0, +0.20];
        # N row 2 stays at base -0.75 and receives only its standalone -0.1 penalty.
        expected = torch.tensor([0.15, 0.15, -0.85, 0.45])
        self.assertTrue(torch.allclose(mr_adv, expected, atol=1e-5, rtol=0.0))
        self.assertAlmostEqual(float(mr_adv[2].item()), -0.85, places=5)
        self.assertGreater(float(mr_adv[3].item()), float(mr_adv[0].item()))
        self.assertLess(float(mr_adv[2].item()), 0.0)

    def test_mr_dapo_fails_closed_when_tool_metadata_missing_or_malformed(self):
        """MR.DAPO must raise on missing/non-numeric required metadata instead of degrading silently."""
        data = _make_batch(
            rewards=[1.0, 0.0],
            uids=["q"] * 2,
            response_masks=[[1, 1], [1, 1]],
            tool_valid=[1.0, 0.0],
            tool_total_calls=[1.0, 0.0],
        )
        missing_valid = DataProto(
            batch=data.batch,
            non_tensor_batch={
                "uid": data.non_tensor_batch["uid"],
                "tool_total_calls": np.array([1.0, 0.0], dtype=object),
            },
        )
        with self.assertRaisesRegex(ValueError, "tool_valid"):
            compute_advantage(missing_valid, adv_estimator="mr_dapo")

        missing_total = DataProto(
            batch=data.batch,
            non_tensor_batch={"uid": data.non_tensor_batch["uid"], "tool_valid": np.array([1.0, 0.0], dtype=object)},
        )
        with self.assertRaisesRegex(ValueError, "tool_total_calls"):
            compute_advantage(missing_total, adv_estimator="mr_dapo")

        malformed = _make_batch(
            rewards=[1.0, 0.0],
            uids=["q"] * 2,
            response_masks=[[1, 1], [1, 1]],
            tool_valid=[None, 0.0],
            tool_total_calls=[1.0, 0.0],
        )
        with self.assertRaisesRegex(ValueError, "tool_valid"):
            compute_advantage(malformed, adv_estimator="mr_dapo")

        # GAPO does not consume tool metadata and must remain unaffected.
        gapo_adv = compute_advantage(missing_valid, adv_estimator="gapo").batch["advantages"]
        self.assertEqual(gapo_adv.shape, data.batch["response_mask"].shape)

    def test_mr_dapo_diagnostics_report_mixed_groups_and_shaping(self):
        """Diagnostics must measure mixed T/D groups, non-zero shaping share, and mean |shaping|."""
        data = _make_batch(
            rewards=[1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            uids=["mixed"] * 4 + ["direct_only"] * 4,
            response_masks=[[1, 1]] * 8,
            tool_valid=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            tool_total_calls=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        diagnostics = compute_mr_dapo_diagnostics(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            non_tensor_batch=data.non_tensor_batch,
        )
        self.assertAlmostEqual(diagnostics["train/mr_dapo/mixed_group_rate"], 0.5, places=6)
        self.assertAlmostEqual(diagnostics["train/mr_dapo/nonzero_shaping_rate"], 0.25, places=6)
        self.assertAlmostEqual(diagnostics["train/mr_dapo/abs_shaping_mean"], 0.125, places=6)

    def test_extra_fields_normalization_and_step_metrics(self):
        """V1 extra_fields extraction must handle TQ containers and honor non-padding masks."""
        rows = [
            {"reward_extra_info": {"tool_valid": 1.0, "tool_total_calls": 1.0, "acc": 1.0}},
            {"reward_extra_info": {"tool_valid": 0.0, "tool_total_calls": 1.0, "acc": 0.0}},
            {"reward_extra_info": {"tool_valid": 0.0, "tool_total_calls": 0.0, "acc": 1.0}},
            {"reward_extra_info": {"tool_valid": 0.0, "tool_total_calls": 0.0, "acc": 0.0}},
        ]

        class _LinkedListLike(list):
            pass

        containers = [
            rows,
            np.array(rows, dtype=object),
            NonTensorStack(*rows),
            _LinkedListLike(rows),
        ]
        for container in containers:
            normalized = normalize_extra_fields_rows(container)
            self.assertEqual(normalized, rows)
            extracted = extract_reward_extra_info_batch(container)
            self.assertEqual(list(extracted["tool_valid"]), [1.0, 0.0, 0.0, 0.0])
            self.assertEqual(list(extracted["tool_total_calls"]), [1.0, 1.0, 0.0, 0.0])

        metrics = compute_vistool_step_metrics(
            NonTensorStack(*rows),
            non_padding_mask=np.array([True, True, True, False]),
            response_lengths=np.array([10, 3, 2, 1]),
        )
        self.assertAlmostEqual(metrics["train/filtered_tool_valid_rate"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["train/filtered_tool_calls_mean"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["train/filtered_noop_tool_rate"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["train/filtered_direct_rate"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["train/filtered_acc"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["train/filtered_short_response_rate"], 2.0 / 3.0, places=6)

    def test_v1_compute_advantage_unpacks_extra_fields_for_mr_dapo(self):
        """Regression: V1 _compute_advantage must unpack reward_extra_info so MR.DAPO shaping activates."""
        trainer_base = _import_trainer_base_with_stubs()
        bsz, resp_len = 4, 3
        rewards = [1.0, 1.0, 0.0, 0.0]
        rm_scores = torch.zeros((bsz, resp_len), dtype=torch.float32)
        for i, reward in enumerate(rewards):
            rm_scores[i, -1] = reward
        extra_rows = [
            {"reward_extra_info": {"tool_valid": 1.0, "tool_total_calls": 1.0, "acc": 1.0}},
            {"reward_extra_info": {"tool_valid": 1.0, "tool_total_calls": 1.0, "acc": 1.0}},
            {"reward_extra_info": {"tool_valid": 0.0, "tool_total_calls": 0.0, "acc": 0.0}},
            {"reward_extra_info": {"tool_valid": 0.0, "tool_total_calls": 0.0, "acc": 0.0}},
        ]
        tq_data = TensorDict(
            {
                "uid": NonTensorStack("q", "q", "q", "q"),
                "response_mask": torch.nested.as_nested_tensor(
                    [torch.ones(resp_len, dtype=torch.long) for _ in range(bsz)],
                    layout=torch.jagged,
                ),
                "rm_scores": rm_scores,
                "rollout_log_probs": torch.zeros((bsz, resp_len), dtype=torch.float32),
                "old_log_probs": torch.zeros((bsz, resp_len), dtype=torch.float32),
                "ref_log_prob": torch.zeros((bsz, resp_len), dtype=torch.float32),
                "extra_fields": NonTensorStack(*extra_rows),
            },
            batch_size=[bsz],
        )

        class _StubPPOTrainer(trainer_base.PPOTrainer):
            def on_step_end(self):
                pass

            def on_sample_end(self):
                pass

        def _make_trainer(adv_estimator):
            trainer = _StubPPOTrainer.__new__(_StubPPOTrainer)
            trainer.use_critic = False
            trainer.config = OmegaConf.create(
                {
                    "algorithm": {
                        "adv_estimator": adv_estimator,
                        "use_kl_in_reward": False,
                        "gamma": 1.0,
                        "lam": 1.0,
                        "norm_adv_by_std_in_grpo": True,
                    },
                    "actor_rollout_ref": {"rollout": {"n": 1}},
                }
            )
            return trainer

        class _BatchMeta:
            def __init__(self, keys):
                self.keys = keys
                self.partition_id = "train"
                self.tags = []

            def __len__(self):
                return len(self.keys)

        batch = _BatchMeta([f"q_{i}_0" for i in range(bsz)])
        captured = {}

        def _fake_get(keys, partition_id, select_fields):
            captured["requested_fields"] = list(select_fields)
            return tq_data.clone()

        def _fake_put(keys, partition_id, fields):
            captured["written_fields"] = fields
            return batch

        with (
            patch.object(trainer_base.tq, "kv_batch_get", side_effect=_fake_get, create=True),
            patch.object(trainer_base.tq, "kv_batch_put", side_effect=_fake_put, create=True),
        ):
            mr_metrics = {}
            _make_trainer("mr_dapo")._compute_advantage(batch, mr_metrics)
            mr_adv = captured["written_fields"]["advantages"].to_padded_tensor(0.0)[:, 0]

            gapo_metrics = {}
            _make_trainer("gapo")._compute_advantage(batch, gapo_metrics)
            gapo_adv = captured["written_fields"]["advantages"].to_padded_tensor(0.0)[:, 0]

        self.assertIn("extra_fields", captured["requested_fields"])
        self.assertTrue(torch.allclose(mr_adv, torch.tensor([1.0, 1.0, -0.5, -0.5]), atol=1e-5, rtol=0.0))
        self.assertTrue(torch.allclose(gapo_adv, torch.tensor([0.5, 0.5, -0.5, -0.5]), atol=1e-5, rtol=0.0))
        self.assertGreater(float(mr_adv[0].item()), float(gapo_adv[0].item()))
        self.assertAlmostEqual(mr_metrics["train/mr_dapo/mixed_group_rate"], 1.0, places=6)
        self.assertAlmostEqual(mr_metrics["train/mr_dapo/nonzero_shaping_rate"], 0.5, places=6)
        self.assertAlmostEqual(mr_metrics["train/mr_dapo/abs_shaping_mean"], 0.25, places=6)
        self.assertEqual(gapo_metrics, {})

    def test_v1_fetch_metric_data_collects_extra_fields_once(self):
        """_fetch_metric_data must request extra_fields once and return normalized rows for metrics."""
        trainer_base = _import_trainer_base_with_stubs()

        class _StubPPOTrainer(trainer_base.PPOTrainer):
            def on_step_end(self):
                pass

            def on_sample_end(self):
                pass

        trainer = _StubPPOTrainer.__new__(_StubPPOTrainer)
        trainer.use_critic = False
        trainer.global_steps = 1
        trainer._rollout_moe_lb_metrics_accumulator = None
        trainer.config = OmegaConf.create(
            {
                "algorithm": {"use_kl_in_reward": False},
                "actor_rollout_ref": {
                    "rollout": {"moe_load_balance_metrics_interval": 0},
                    "model": {"mtp": None},
                },
            }
        )

        class _BatchMeta:
            keys = ["q_0_0", "q_1_0"]
            partition_id = "train"
            tags = []

        rows = [
            {"reward_extra_info": {"tool_valid": 1.0, "tool_total_calls": 1.0, "acc": 1.0}},
            {"reward_extra_info": {"tool_valid": 0.0, "tool_total_calls": 0.0, "acc": 0.0}},
        ]
        requested_fields = []

        def _fake_get(keys, partition_id, select_fields):
            requested_fields.append(list(select_fields))
            return {"extra_fields": NonTensorStack(*rows), "dummy": 1}

        with patch.object(trainer_base.tq, "kv_batch_get", side_effect=_fake_get, create=True):
            result = trainer._fetch_metric_data(_BatchMeta())

        self.assertEqual(len(requested_fields), 1)
        self.assertEqual(requested_fields[0].count("extra_fields"), 1)
        self.assertEqual(result["extra_fields"], rows)
        self.assertEqual(result["spec_decode"], (None, None, None))
        self.assertNotIn("extra_fields", result["data"])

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
