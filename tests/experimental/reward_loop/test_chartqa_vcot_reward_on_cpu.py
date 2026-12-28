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

"""CPU unit tests for ChartQA anti-hacking RLVR reward and DAPORewardManager multi-turn forwarding."""

import unittest

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager
from verl.experimental.reward_loop.reward_score import default_compute_score
from verl.experimental.reward_loop.reward_score.chartqa_vcot import (
    compute_score,
    extract_final_answer,
    is_item_match,
    score_multi_item_answer,
)


class _WordTokenizer:
    """Minimal deterministic tokenizer mapping integer token IDs to word chunks."""

    def __init__(self, vocab: dict[int, str]):
        self.vocab = vocab

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        return "".join(self.vocab.get(int(tid), "") for tid in ids)


class TestChartQAVCoTRewardOnCPU(unittest.IsolatedAsyncioTestCase):
    """Verify anti-hacking matching, 5% numeric tolerance, and multi-turn DAPORewardManager wiring."""

    def test_numeric_relaxed_accuracy_five_percent_boundary(self):
        """Numbers within 5% relative error must score 1.0; >5% or bad zero matches must score 0.0."""
        self.assertTrue(is_item_match("16", "16"))
        self.assertTrue(is_item_match("16.8", "16"))  # exactly 5.0%
        self.assertFalse(is_item_match("15", "16"))  # 6.25% > 5% (legacy continuous scorer gave 0.9375!)
        self.assertTrue(is_item_match("1,200", "1200"))
        self.assertTrue(is_item_match("45%", "45.0"))
        self.assertTrue(is_item_match("$512.3", "512.3"))
        self.assertTrue(is_item_match("0.0", "0"))
        self.assertFalse(is_item_match("0.01", "0"))
        self.assertTrue(is_item_match("  ferrari ", "Ferrari"))

    def test_anti_hacking_blocks_spamming_and_duplicate_exploitation(self):
        """Legacy refocus.py allowed 16||16||16 -> 3.0 and Alice||Alice -> 1.0; both must be 0.0."""
        # Spamming multiple copies for a single ground truth -> cardinality mismatch -> 0.0
        self.assertEqual(score_multi_item_answer(["16", "16", "16"], ["16"]), 0.0)
        res_spam = compute_score("FINAL ANSWER: 16||16||16. TERMINATE", "16")
        self.assertEqual(res_spam["acc"], 0.0)
        self.assertEqual(res_spam["score"], 0.0)

        # Duplicate answer exploiting multi-item GT ("Alice|||Bob") -> bipartite match size 1 < 2 -> 0.0
        self.assertEqual(score_multi_item_answer(["Alice", "Alice"], ["Alice", "Bob"]), 0.0)

        # Order-invariant 1-to-1 match ("Bob||Alice" vs "Alice|||Bob") -> 1.0
        res_swap = compute_score("FINAL ANSWER: Bob||Alice. TERMINATE", "Alice|||Bob")
        self.assertEqual(res_swap["acc"], 1.0)
        self.assertEqual(res_swap["score"], 1.0)

        # Ambiguous numeric overlap: pred [10.0, 10.4] vs gt [10.0, 10.8]
        # 10.0 only matches 10.0 (|10.0-10.8|/10.8 = 7.4% > 5%), while 10.4 matches both -> unique 1-to-1 exists!
        self.assertEqual(score_multi_item_answer(["10.4", "10.0"], ["10.0", "10.8"]), 1.0)

    def test_multiturn_extraction_prefers_last_answer_and_supports_boxed(self):
        """Multi-turn extraction should take the final turn's answer and support \\boxed fallback."""
        multi_turn_text = (
            "THOUGHT 0: Maybe 15? Let me highlight Ferrari first.\n"
            "OBSERVATION: Focused on ['Ferrari'] using highlight.\n"
            "THOUGHT 1: Clearly the bar reaches 16.\n"
            "ANSWER: Ferrari won 16 titles. FINAL ANSWER: 16. TERMINATE"
        )
        ans, ok = extract_final_answer(multi_turn_text)
        self.assertTrue(ok)
        self.assertEqual(ans, "16")

        boxed_ans, boxed_ok = extract_final_answer("Therefore the answer is \\boxed{512.3}.")
        self.assertTrue(boxed_ok)
        self.assertEqual(boxed_ans, "512.3")

        missing_ans, missing_ok = extract_final_answer("I think it is around sixteen.")
        self.assertFalse(missing_ok)
        self.assertIsNone(missing_ans)

    def test_default_compute_score_routes_chartqa_vcot_with_extra_info(self):
        """Preset router should dispatch chartqa_vcot and preserve tool diagnostic counters."""
        result = default_compute_score(
            data_source="chartqa_vcot",
            solution_str="FINAL ANSWER: 16. TERMINATE",
            ground_truth="16",
            extra_info={"vistool_valid_calls": 1, "vistool_total_calls": 2, "num_turns": 3},
        )
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["acc"], 1.0)
        self.assertEqual(result["format_reward"], 1.0)
        self.assertEqual(result["tool_valid"], 1.0)
        self.assertEqual(result["tool_valid_calls"], 1.0)
        self.assertEqual(result["tool_total_calls"], 2.0)
        self.assertEqual(result["num_turns"], 3.0)

    async def test_dapo_reward_manager_decodes_multiturn_past_zero_mask_and_forwards_tool_fields(self):
        """DAPORewardManager must decode past response_mask=0 tool tokens and merge tool_extra_fields."""
        vocab = {
            1: "Prompt ",
            2: "<tool_call>focus</tool_call>",
            3: "<|image_pad|>",  # Simulated visual observation tokens inserted between Turn 1 and Turn 2
            4: "FINAL ANSWER: 16. TERMINATE",
        }
        tokenizer = _WordTokenizer(vocab)
        cfg = OmegaConf.create({"reward": {"reward_kwargs": {}}})
        manager = DAPORewardManager(config=cfg, tokenizer=tokenizer, compute_score=default_compute_score)

        # Prompt (len=2) + Response (len=8):
        #   Turn 1: [2] (response_mask=1)
        #   Tool Obs + Image Pads: [3, 3, 3, 3] (response_mask=0, attention_mask=1!)
        #   Turn 2: [4] (response_mask=1)
        #   Right padding: [0, 0] (response_mask=0, attention_mask=0)
        prompts = torch.tensor([[1, 1]], dtype=torch.long)
        responses = torch.tensor([[2, 3, 3, 3, 3, 4, 0, 0]], dtype=torch.long)
        attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        response_mask = torch.tensor([[1, 0, 0, 0, 0, 1, 0, 0]], dtype=torch.long)

        # Note: response_mask.sum() == 2 (would truncate at index 2 and miss token 4!),
        # whereas attention_mask[-8:].sum() == 6 preserves Turn 2's FINAL ANSWER.
        data = DataProto(
            batch=TensorDict(
                {
                    "prompts": prompts,
                    "responses": responses,
                    "attention_mask": attention_mask,
                    "response_mask": response_mask,
                },
                batch_size=[1],
            ),
            non_tensor_batch={
                "data_source": np.array(["chartqa_vcot"], dtype=object),
                "reward_model": np.array([{"style": "rule", "ground_truth": "16"}], dtype=object),
                "extra_info": np.array([{"split": "train"}], dtype=object),
                "tool_extra_fields": np.array([{"vistool_valid_calls": 1, "vistool_total_calls": 1}], dtype=object),
                "__num_turns__": np.array([3], dtype=object),
            },
        )

        out = await manager.run_single(data)
        self.assertEqual(out["reward_score"], 1.0)
        self.assertEqual(out["reward_extra_info"]["acc"], 1.0)
        self.assertEqual(out["reward_extra_info"]["tool_valid"], 1.0)
        self.assertEqual(out["reward_extra_info"]["num_turns"], 3.0)
        # Ensure caller's original extra_info dict was not mutated in place.
        self.assertNotIn("vistool_valid_calls", data.non_tensor_batch["extra_info"][0])

    def test_sample_id_and_counterfactual_diagnostics_forwarding_and_metric_aggregation(self):
        """sample_id/tool_names must survive into reward_extra_info while process_validation_metrics skips strings."""
        from verl.trainer.ppo.metric_utils import process_validation_metrics

        res_tool = compute_score(
            "FINAL ANSWER: 16. TERMINATE",
            "16",
            extra_info={
                "split": "test",
                "index": 7,
                "id": "two_col_103562",
                "vistool_valid_calls": 1,
                "vistool_total_calls": 1,
                "vistool_perturbation_degenerate": True,
                "vistool_random_box_iou": 0.72,
                "vistool_history": [{"tool": "crop_and_zoom", "valid": True}],
                "num_turns": 3,
            },
        )
        self.assertEqual(res_tool["sample_id"], "test:7:two_col_103562")
        self.assertEqual(res_tool["perturbation_degenerate"], 1.0)
        self.assertAlmostEqual(res_tool["random_box_iou"], 0.72)
        self.assertEqual(res_tool["tool_names"], "crop_and_zoom")
        self.assertEqual(res_tool["called_tool_names"], "crop_and_zoom")

        res_direct = compute_score(
            "FINAL ANSWER: 10. TERMINATE",
            "10",
            extra_info={"split": "test", "index": 8, "id": "two_col_103563", "num_turns": 2},
        )
        self.assertEqual(res_direct["sample_id"], "test:8:two_col_103563")
        self.assertEqual(res_direct["perturbation_degenerate"], 0.0)
        self.assertIsNone(res_direct["random_box_iou"])
        self.assertEqual(res_direct["tool_names"], "")

        infos = {k: [res_tool[k], res_direct[k]] for k in res_tool}
        agg = process_validation_metrics(["chartqa_vcot", "chartqa_vcot"], ["uid-a", "uid-b"], infos)
        src_metrics = agg["chartqa_vcot"]
        # String identifiers must be skipped by numeric metric aggregation.
        self.assertNotIn("sample_id", src_metrics)
        self.assertNotIn("tool_names", src_metrics)
        self.assertNotIn("called_tool_names", src_metrics)
        # Numeric counterfactual diagnostics aggregate cleanly (None skipped on direct answers).
        self.assertAlmostEqual(src_metrics["perturbation_degenerate"]["mean@1"], 0.5)
        self.assertAlmostEqual(src_metrics["random_box_iou"]["mean@1"], 0.72)


if __name__ == "__main__":
    unittest.main()
