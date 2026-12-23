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

"""Advantage estimators for multi-turn visual tool RL (``gapo`` and ``mr_dapo``).

Registers two estimators via ``verl.trainer.ppo.core_algos.register_adv_est``:
- ``gapo``: difficulty-unbiased group-centered advantage (avoids per-group std
  amplification on near-unanimous groups, with optional batch-level scale
  stabilization).
- ``mr_dapo``: multi-round tool-necessity counterfactual credit assignment that
  prevents both tool collapse on hard visual questions and redundant tool
  overuse on easy direct-answer questions.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch

from verl.trainer.config import AlgoConfig
from verl.trainer.ppo.core_algos import register_adv_est


def _extract_1d_float_field(
    non_tensor_batch: Optional[dict[str, Any]],
    key: str,
    batch_size: int,
    device: torch.device,
    default: float = 0.0,
) -> torch.Tensor:
    """Extract a 1-D float tensor of length ``batch_size`` from ``non_tensor_batch``."""
    if not non_tensor_batch or key not in non_tensor_batch:
        return torch.full((batch_size,), default, dtype=torch.float32, device=device)

    raw = non_tensor_batch[key]
    values: list[float] = []
    for item in raw:
        try:
            values.append(float(item))
        except (TypeError, ValueError):
            values.append(default)
    if len(values) != batch_size:
        return torch.full((batch_size,), default, dtype=torch.float32, device=device)
    return torch.tensor(values, dtype=torch.float32, device=device)


def _group_indices_by_uid(index: Optional[np.ndarray], batch_size: int) -> dict[Any, list[int]]:
    """Group trajectory row indices by prompt ``uid``."""
    groups: dict[Any, list[int]] = defaultdict(list)
    if index is None:
        groups["__all__"] = list(range(batch_size))
        return groups
    for i in range(batch_size):
        groups[index[i]].append(i)
    return groups


@register_adv_est("gapo")
def compute_gapo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Optional[np.ndarray] = None,
    epsilon: float = 1e-6,
    norm_by_global_std: bool = False,
    config: Optional[AlgoConfig] = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute difficulty-unbiased group-centered advantage (GAPO / Dr.GRPO style).

    Unlike standard GRPO which divides each prompt group by its noisy local std
    ``sigma_g`` (inflating gradients on near-unanimous easy/hard questions),
    GAPO centers rewards around the prompt group mean ``r_i - mu_g`` without
    per-group std division, optionally normalizing once by batch-global std.

    Args:
        token_level_rewards: Token-level rewards ``(bs, response_length)``.
        response_mask: Action-only mask ``(bs, response_length)`` (1 for model
            tokens, 0 for tool observations, inserted image tokens, and padding).
        index: Prompt ``uid`` array ``(bs,)`` grouping sibling rollouts.
        epsilon: Numerical stability constant.
        norm_by_global_std: If ``True``, divide centered advantages by the
            batch-global standard deviation (when > 0) for scale stability.
        config: Optional ``AlgoConfig``.

    Returns:
        Tuple ``(advantages, returns)``, both shaped ``(bs, response_length)``.
    """
    del config, kwargs
    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1).float()
        bsz = scores.shape[0]
        groups = _group_indices_by_uid(index, bsz)

        centered = torch.zeros_like(scores)
        for row_idxs in groups.values():
            if len(row_idxs) <= 1:
                continue
            idx_t = torch.tensor(row_idxs, dtype=torch.long, device=scores.device)
            group_scores = scores[idx_t]
            centered[idx_t] = group_scores - group_scores.mean()

        if norm_by_global_std and bsz > 1:
            global_std = centered.std(unbiased=False)
            if global_std > epsilon:
                centered = centered / (global_std + epsilon)

        advantages = centered.unsqueeze(-1) * response_mask.to(centered.dtype)
        return advantages, advantages


@register_adv_est("mr_dapo")
def compute_mr_dapo_tool_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Optional[np.ndarray] = None,
    epsilon: float = 1e-6,
    norm_adv_by_std: bool = False,
    tool_necessity_weight: float = 0.5,
    conciseness_tie_weight: float = 0.15,
    noop_tool_penalty: float = 0.1,
    config: Optional[AlgoConfig] = None,
    non_tensor_batch: Optional[dict[str, Any]] = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute multi-round tool-necessity advantage (MR.DAPO) for visual-tool RL.

    Within each prompt group ``g`` (trajectories sharing the same ``uid``):
    1. Starts from group-relative advantage ``r_i - mu_g`` (optionally divided
       by ``sigma_g`` when ``norm_adv_by_std=True``).
    2. When a group mixes valid-tool rollouts ``T_g`` and direct-answer rollouts
       ``D_g``, estimates empirical tool necessity ``delta_g = mean(r_{T_g}) - mean(r_{D_g})``:
       - If ``delta_g > 0`` (hard visual question where the tool genuinely
         helped): boosts correct valid-tool rollouts by ``+tool_necessity_weight * delta_g``
         and applies an equal-mass counterweight to the remaining rollouts so
         group advantages remain well-centered.
       - If ``delta_g <= 0`` (easy question where direct answering already
         matches or beats tool use): applies a zero-sum conciseness tie-breaker
         favoring correct direct answers (``+conciseness_tie_weight``) over
         redundant tool calls (``-conciseness_tie_weight``).
    3. Penalizes trajectories that attempted a broken/no-op tool call
       (``tool_total_calls > 0`` and ``tool_valid == 0``) by ``-noop_tool_penalty``.

    Args:
        token_level_rewards: Token-level rewards ``(bs, response_length)``.
        response_mask: Action-only mask ``(bs, response_length)``.
        index: Prompt ``uid`` array ``(bs,)``.
        epsilon: Numerical stability constant.
        norm_adv_by_std: Whether to divide base advantage by per-group std.
        tool_necessity_weight: Scaling factor for positive empirical tool gain.
        conciseness_tie_weight: Magnitude of zero-sum tie-breaker on easy groups.
        noop_tool_penalty: Penalty applied to invalid/no-op tool attempts.
        config: Optional ``AlgoConfig``.
        non_tensor_batch: Non-tensor metadata containing ``tool_valid`` and
            ``tool_total_calls`` (populated by ``chartqa_vcot`` reward scorer).

    Returns:
        Tuple ``(advantages, returns)``, both shaped ``(bs, response_length)``.
    """
    del config, kwargs
    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1).float()
        bsz = scores.shape[0]
        device = scores.device

        tool_valid = _extract_1d_float_field(non_tensor_batch, "tool_valid", bsz, device, default=0.0) > 0.5
        tool_total = _extract_1d_float_field(non_tensor_batch, "tool_total_calls", bsz, device, default=0.0)
        noop_tool = (tool_total > 0.5) & (~tool_valid)

        groups = _group_indices_by_uid(index, bsz)
        adv_scalar = torch.zeros_like(scores)

        for row_idxs in groups.values():
            if len(row_idxs) <= 1:
                continue
            idx_t = torch.tensor(row_idxs, dtype=torch.long, device=device)
            g_scores = scores[idx_t]
            g_mean = g_scores.mean()

            # 1. Base group-relative advantage.
            if norm_adv_by_std:
                g_std = g_scores.std()
                base_adv = (g_scores - g_mean) / (g_std + epsilon)
            else:
                base_adv = g_scores - g_mean

            g_tool = tool_valid[idx_t]
            g_direct = ~g_tool
            has_tool = bool(g_tool.any().item())
            has_direct = bool(g_direct.any().item())

            shaping = torch.zeros_like(base_adv)

            # 2. Mixed-strategy counterfactual tool-necessity / conciseness credit assignment.
            if has_tool and has_direct:
                tool_mean = g_scores[g_tool].mean()
                direct_mean = g_scores[g_direct].mean()
                tool_gain = float((tool_mean - direct_mean).item())

                if tool_gain > 0.0 and tool_necessity_weight > 0.0:
                    # Hard chart: reward trajectories where valid tool use beat the group mean.
                    winners = g_tool & (g_scores > g_mean)
                    if bool(winners.any().item()):
                        shaping[winners] += tool_necessity_weight * tool_gain
                elif tool_gain <= 0.0 and conciseness_tie_weight > 0.0:
                    # Easy chart: direct answering matched/beat tool use -> prefer concise direct answers.
                    direct_ok = g_direct & (g_scores >= direct_mean - 1e-6)
                    if bool(direct_ok.any().item()):
                        shaping[direct_ok] += conciseness_tie_weight
                        shaping[g_tool] -= conciseness_tie_weight
                        # Keep tie-breaker zero-mean over the group so baseline stays unbiased.
                        shaping = shaping - shaping.mean()

            # 3. Discourage broken/no-op tool calls even if Turn 2 guessed correctly.
            g_noop = noop_tool[idx_t]
            if bool(g_noop.any().item()) and noop_tool_penalty > 0.0:
                shaping[g_noop] -= noop_tool_penalty

            adv_scalar[idx_t] = base_adv + shaping

        advantages = adv_scalar.unsqueeze(-1) * response_mask.to(adv_scalar.dtype)
        return advantages, advantages
