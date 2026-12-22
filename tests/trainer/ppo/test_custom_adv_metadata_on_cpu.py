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

"""CPU unit tests for custom advantage estimator metadata forwarding in ``compute_advantage``."""

import unittest

import numpy as np
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.trainer_utils import compute_advantage


def _make_sample_dataproto() -> DataProto:
    batch = TensorDict(
        {
            "token_level_rewards": torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float32),
            "response_mask": torch.tensor([[1, 1], [1, 1]], dtype=torch.long),
        },
        batch_size=[2],
    )
    non_tensor_batch = {
        "uid": np.array(["q1", "q1"], dtype=object),
        "tool_valid": np.array([True, False], dtype=object),
    }
    return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)


class TestCustomAdvMetadataOnCPU(unittest.TestCase):
    """Verify signature-driven ``non_tensor_batch`` and ``batch`` forwarding."""

    def test_custom_estimator_receives_declared_metadata(self):
        """A custom registered estimator declaring ``non_tensor_batch`` should receive it."""
        captured = {}
        name = "_test_custom_adv_with_meta"

        @core_algos.register_adv_est(name)
        def _estimator(token_level_rewards, response_mask, index=None, non_tensor_batch=None, batch=None, config=None):
            captured["index"] = index
            captured["non_tensor_batch"] = non_tensor_batch
            captured["batch"] = batch
            adv = token_level_rewards * response_mask.float()
            return adv, adv

        try:
            data = _make_sample_dataproto()
            out = compute_advantage(data, adv_estimator=name)
            self.assertIn("advantages", out.batch.keys())
            self.assertIsNotNone(captured["non_tensor_batch"])
            self.assertEqual(list(captured["non_tensor_batch"]["tool_valid"]), [True, False])
            self.assertIsNotNone(captured["batch"])
        finally:
            core_algos.ADV_ESTIMATOR_REGISTRY.pop(name, None)

    def test_legacy_custom_estimator_without_metadata_params_is_unaffected(self):
        """Estimators that do not declare ``non_tensor_batch``/``batch`` should not receive them."""
        captured = {}
        name = "_test_custom_adv_legacy"

        @core_algos.register_adv_est(name)
        def _estimator(token_level_rewards, response_mask, index=None, config=None, **kwargs):
            captured["extra_keys"] = set(kwargs.keys())
            adv = token_level_rewards * response_mask.float()
            return adv, adv

        try:
            data = _make_sample_dataproto()
            compute_advantage(data, adv_estimator=name)
            self.assertNotIn("non_tensor_batch", captured["extra_keys"])
            self.assertNotIn("batch", captured["extra_keys"])
        finally:
            core_algos.ADV_ESTIMATOR_REGISTRY.pop(name, None)


if __name__ == "__main__":
    unittest.main()
