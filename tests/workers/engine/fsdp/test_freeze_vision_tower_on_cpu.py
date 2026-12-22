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

"""CPU unit tests for vision tower freezing in FSDPEngine."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from verl.workers.config.engine import EngineConfig
from verl.workers.config.optimizer import FSDPOptimizerConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine, freeze_vision_tower_params


class _ToyV4VLM(nn.Module):
    """Toy VLM mirroring top-level ``module.visual`` layout (Transformers v4)."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(4, 4)
        self.language_model = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.language_model(self.visual(x))


class _ToyV5QwenVL(nn.Module):
    """Toy VLM mirroring nested ``module.model.visual`` layout (Transformers v5 Qwen2.5-VL/Qwen3-VL)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Linear(4, 4)
        self.model.language_model = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model.language_model(self.model.visual(x)))


class _ToyTextOnlyLM(nn.Module):
    """Toy text-only LM with no vision encoder submodule."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 2)


class TestFreezeVisionTowerOnCPU(unittest.TestCase):
    """Verify vision tower freezing and trainable-only optimizer construction on CPU."""

    def test_engine_config_freeze_vision_tower_mutable_default(self):
        """EngineConfig should default freeze_vision_tower to False and allow worker mutation."""
        cfg = EngineConfig()
        self.assertFalse(cfg.freeze_vision_tower)
        cfg.freeze_vision_tower = True
        self.assertTrue(cfg.freeze_vision_tower)

    def test_freeze_top_level_visual_module(self):
        """Top-level ``module.visual`` should be frozen while language parameters remain trainable."""
        model = _ToyV4VLM()
        frozen_paths = freeze_vision_tower_params(model)

        self.assertEqual(frozen_paths, ["visual"])
        self.assertTrue(all(not p.requires_grad for p in model.visual.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.language_model.parameters()))

    def test_freeze_nested_v5_visual_module_and_optimizer_isolation(self):
        """Nested ``module.model.visual`` should be frozen and excluded from AdamW param groups."""
        torch.manual_seed(0)
        model = _ToyV5QwenVL()
        visual_weight_before = model.model.visual.weight.detach().clone()
        lm_weight_before = model.model.language_model.weight.detach().clone()

        frozen_paths = freeze_vision_tower_params(model)
        self.assertEqual(frozen_paths, ["model.visual"])

        fake_engine = SimpleNamespace(
            optimizer_config=FSDPOptimizerConfig(lr=1e-2, weight_decay=0.1, total_training_steps=10)
        )
        optimizer = FSDPEngine._build_optimizer(fake_engine, model)

        opt_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        for param in model.model.visual.parameters():
            self.assertNotIn(id(param), opt_param_ids)
        for param in model.model.language_model.parameters():
            self.assertIn(id(param), opt_param_ids)
        for param in model.lm_head.parameters():
            self.assertIn(id(param), opt_param_ids)

        loss = model(torch.randn(2, 4)).pow(2).mean()
        loss.backward()
        optimizer.step()

        # Frozen vision weights receive no gradient and suffer zero weight-decay drift.
        self.assertIsNone(model.model.visual.weight.grad)
        self.assertTrue(torch.equal(model.model.visual.weight, visual_weight_before))
        # Language weights receive gradients and update normally.
        self.assertIsNotNone(model.model.language_model.weight.grad)
        self.assertFalse(torch.equal(model.model.language_model.weight, lm_weight_before))

    def test_text_only_model_is_noop(self):
        """Text-only models without a vision tower should return an empty list and remain trainable."""
        model = _ToyTextOnlyLM()
        frozen_paths = freeze_vision_tower_params(model)
        self.assertEqual(frozen_paths, [])
        self.assertTrue(all(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
