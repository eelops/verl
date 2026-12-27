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


def _normalize_object_list(value: Any) -> list[Any]:
    """Normalize TransferQueue/tensordict/numpy containers into a plain Python list."""
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return list(tolist())
    return list(value)


def _row_to_dict(item: Any) -> dict[str, Any]:
    """Return the dict payload for one ``extra_fields`` row."""
    if isinstance(item, dict):
        return item
    data = getattr(item, "data", None)
    return data if isinstance(data, dict) else {}


def normalize_extra_fields_rows(extra_fields: Any) -> list[dict[str, Any]]:
    """Normalize per-row TransferQueue ``extra_fields`` to a list of plain dicts.

    Args:
        extra_fields: Per-row ``extra_fields`` batch value returned by TransferQueue
            (``NonTensorStack``, numpy object array, list, or tensordict ``LinkedList``).

    Returns:
        List of per-row dicts aligned with the batch rows.
    """
    return [_row_to_dict(item) for item in _normalize_object_list(extra_fields)]


def extract_reward_extra_info_batch(extra_fields: Any) -> dict[str, np.ndarray]:
    """Extract per-row ``reward_extra_info`` entries from TransferQueue ``extra_fields``.

    Args:
        extra_fields: Per-row ``extra_fields`` batch value returned by TransferQueue.

    Returns:
        Mapping from reward extra-info key to a 1-D object array aligned with the
        batch rows. Rows missing a key hold ``None`` so downstream consumers can
        fail loudly instead of silently defaulting to zero.
    """
    rows = normalize_extra_fields_rows(extra_fields)
    if not rows:
        return {}

    keys: list[str] = []
    seen: set[str] = set()
    infos: list[dict[str, Any]] = []
    for row in rows:
        info = row.get("reward_extra_info", {})
        if not isinstance(info, dict):
            info = {}
        infos.append(info)
        for key in info:
            if key not in seen:
                seen.add(key)
                keys.append(key)

    result: dict[str, np.ndarray] = {}
    for key in keys:
        values = np.empty(len(infos), dtype=object)
        for i, info in enumerate(infos):
            values[i] = info.get(key)
        result[key] = values
    return result


def compute_vistool_step_metrics(
    extra_fields: Any,
    *,
    non_padding_mask: Optional[np.ndarray] = None,
    response_lengths: Optional[np.ndarray] = None,
    short_response_max_tokens: int = 4,
) -> dict[str, float]:
    """Aggregate filtered-batch tool and response diagnostics for training logs.

    All metrics are computed over ``non_padding_mask`` rows only and are prefixed
    with ``train/filtered_`` because the DAPO trainer batch is conditioned on
    ``filter_groups``; unbiased metrics live on the validation split.

    Args:
        extra_fields: Per-row ``extra_fields`` batch value returned by TransferQueue.
        non_padding_mask: Boolean mask selecting non-padding rows.
        response_lengths: Per-row response lengths aligned with ``extra_fields``.
        short_response_max_tokens: Threshold under which a response is counted as short.

    Returns:
        Dictionary of aggregated metric values (empty when no rows/metadata exist).
    """
    rows = normalize_extra_fields_rows(extra_fields)
    if not rows:
        return {}

    batch_size = len(rows)
    if non_padding_mask is None:
        mask = np.ones(batch_size, dtype=bool)
    else:
        mask = np.asarray(non_padding_mask, dtype=bool)
        if mask.shape[0] != batch_size:
            raise ValueError(f"non_padding_mask length {mask.shape[0]} does not match extra_fields length {batch_size}")
    if not mask.any():
        return {}

    infos = []
    for row, keep in zip(rows, mask, strict=True):
        if not keep:
            continue
        info = row.get("reward_extra_info", {})
        infos.append(info if isinstance(info, dict) else {})

    metrics: dict[str, float] = {}
    if any("tool_valid" in info or "tool_total_calls" in info for info in infos):
        valid = np.array([float(info.get("tool_valid", 0.0) or 0.0) > 0.5 for info in infos], dtype=bool)
        total = np.array([float(info.get("tool_total_calls", 0.0) or 0.0) for info in infos], dtype=np.float64)
        noop = (total > 0.5) & (~valid)
        direct = (total <= 0.5) & (~valid)
        metrics.update(
            {
                "train/filtered_tool_valid_rate": float(valid.mean()),
                "train/filtered_tool_calls_mean": float(total.mean()),
                "train/filtered_noop_tool_rate": float(noop.mean()),
                "train/filtered_direct_rate": float(direct.mean()),
            }
        )

    if any("acc" in info for info in infos):
        accs = np.array(
            [np.nan if info.get("acc") is None else float(info["acc"]) for info in infos],
            dtype=np.float64,
        )
        finite_accs = accs[np.isfinite(accs)]
        if finite_accs.size > 0:
            metrics["train/filtered_acc"] = float(finite_accs.mean())

    if response_lengths is not None:
        lengths = np.asarray(response_lengths, dtype=np.float64)
        if lengths.shape[0] != batch_size:
            raise ValueError(
                f"response_lengths length {lengths.shape[0]} does not match extra_fields length {batch_size}"
            )
        metrics["train/filtered_short_response_rate"] = float((lengths[mask] <= short_response_max_tokens).mean())

    return metrics


def _require_1d_float_field(
    non_tensor_batch: Optional[dict[str, Any]],
    key: str,
    batch_size: int,
    device: torch.device,
    *,
    estimator: str,
) -> torch.Tensor:
    """Extract a required 1-D float field, failing loudly when absent or malformed."""
    if not non_tensor_batch or key not in non_tensor_batch:
        raise ValueError(
            f"`{estimator}` requires non_tensor_batch['{key}'], but it is missing. "
            "Forward reward_extra_info from rollout metadata (V1 `_compute_advantage` must unpack "
            "extra_fields into non_tensor_batch); refusing to silently degrade."
        )
    raw = non_tensor_batch[key]
    try:
        items = list(raw)
    except TypeError as exc:
        raise ValueError(f"`{estimator}` field '{key}' is not iterable: {type(raw)!r}") from exc
    if len(items) != batch_size:
        raise ValueError(f"`{estimator}` field '{key}' has length {len(items)}, expected batch_size {batch_size}")

    values: list[float] = []
    for idx, item in enumerate(items):
        if item is None:
            raise ValueError(f"`{estimator}` field '{key}' is missing for sample index {idx}")
        try:
            values.append(float(item))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"`{estimator}` field '{key}' has non-numeric value {item!r} at sample index {idx}"
            ) from exc
    tensor = torch.tensor(values, dtype=torch.float32, device=device)
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"`{estimator}` field '{key}' contains non-finite values")
    return tensor


def _prepare_mr_dapo_metadata(
    non_tensor_batch: Optional[dict[str, Any]], batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and extract the tool metadata required by MR.DAPO."""
    tool_valid = _require_1d_float_field(non_tensor_batch, "tool_valid", batch_size, device, estimator="mr_dapo") > 0.5
    tool_total = _require_1d_float_field(non_tensor_batch, "tool_total_calls", batch_size, device, estimator="mr_dapo")
    return tool_valid, tool_total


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


def _compute_mr_dapo_scalar_advantages(
    scores: torch.Tensor,
    tool_valid: torch.Tensor,
    tool_total: torch.Tensor,
    index: Optional[np.ndarray],
    *,
    epsilon: float,
    norm_adv_by_std: bool,
    tool_necessity_weight: float,
    conciseness_tie_weight: float,
    noop_tool_penalty: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute scalar MR.DAPO advantages, shaping terms, and batch diagnostics.

    Within each prompt group ``g`` (trajectories sharing the same ``uid``),
    trajectories are partitioned into three disjoint roles:
    - ``T``: valid tool call (``tool_valid == 1``).
    - ``D``: direct answer with no tool call (``tool_valid == 0`` and
      ``tool_total_calls == 0``).
    - ``N``: attempted tool call that was not valid (``tool_total_calls > 0``
      and ``tool_valid == 0``). ``N`` rows are penalized separately and are
      excluded from the tool-vs-direct counterfactual gain
      ``delta_g = mean(r_T) - mean(r_D)``.
    """
    bsz = scores.shape[0]
    device = scores.device
    noop_tool = (tool_total > 0.5) & (~tool_valid)

    groups = _group_indices_by_uid(index, bsz)
    adv_scalar = torch.zeros_like(scores)
    shaping_all = torch.zeros_like(scores)
    valid_group_count = 0
    mixed_group_count = 0

    for row_idxs in groups.values():
        if len(row_idxs) <= 1:
            continue
        valid_group_count += 1
        idx_t = torch.tensor(row_idxs, dtype=torch.long, device=device)
        g_scores = scores[idx_t]
        g_mean = g_scores.mean()

        # 1. Base group-relative advantage.
        if norm_adv_by_std:
            g_std = g_scores.std()
            base_adv = (g_scores - g_mean) / (g_std + epsilon)
        else:
            base_adv = g_scores - g_mean

        # Disjoint T / D / N partition. Invalid tool calls must never enter D,
        # otherwise a failed tool rollout that scores 0 drags down direct_mean
        # and artificially inflates the estimated tool gain delta_g.
        g_tool = tool_valid[idx_t]
        g_noop = noop_tool[idx_t]
        g_direct = (~g_tool) & (~g_noop)
        has_tool = bool(g_tool.any().item())
        has_direct = bool(g_direct.any().item())

        shaping = torch.zeros_like(base_adv)

        # 2. Mixed-strategy counterfactual tool-necessity / conciseness credit assignment.
        if has_tool and has_direct:
            mixed_group_count += 1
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
                    # Keep the tie-breaker zero-mean over T and D only so N rows
                    # receive the no-op penalty without any re-centering bonus.
                    td_mask = g_tool | g_direct
                    shaping[td_mask] = shaping[td_mask] - shaping[td_mask].mean()

        # 3. Discourage broken/no-op tool calls even if Turn 2 guessed correctly.
        if bool(g_noop.any().item()) and noop_tool_penalty > 0.0:
            shaping[g_noop] -= noop_tool_penalty

        adv_scalar[idx_t] = base_adv + shaping
        shaping_all[idx_t] = shaping

    diagnostics: dict[str, float] = {}
    if valid_group_count > 0:
        diagnostics = {
            "train/mr_dapo/mixed_group_rate": float(mixed_group_count / valid_group_count),
            "train/mr_dapo/nonzero_shaping_rate": float((shaping_all.abs() > 1e-8).float().mean().item()),
            "train/mr_dapo/abs_shaping_mean": float(shaping_all.abs().mean().item()),
        }
    return adv_scalar, shaping_all, diagnostics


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
    2. Partitions trajectories into valid-tool ``T``, direct-answer ``D``, and
       invalid/no-op tool ``N`` sets. When a group mixes ``T`` and ``D``,
       estimates empirical tool necessity ``delta_g = mean(r_T) - mean(r_D)``
       (``N`` is excluded from both sides):
       - If ``delta_g > 0`` (hard visual question where the tool genuinely
         helped): boosts correct valid-tool rollouts by ``+tool_necessity_weight * delta_g``.
       - If ``delta_g <= 0`` (easy question where direct answering already
         matches or beats tool use): applies a zero-sum conciseness tie-breaker
         over ``T`` and ``D`` only (``+conciseness_tie_weight`` for correct direct
         answers, ``-conciseness_tie_weight`` for redundant tool calls), leaving
         ``N`` unaffected before its standalone penalty.
    3. Penalizes ``N`` trajectories (``tool_total_calls > 0`` and
       ``tool_valid == 0``) by ``-noop_tool_penalty``.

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
        non_tensor_batch: Non-tensor metadata containing required ``tool_valid``
            and ``tool_total_calls`` fields (populated by the ``chartqa_vcot``
            reward scorer and forwarded from reward metadata).

    Returns:
        Tuple ``(advantages, returns)``, both shaped ``(bs, response_length)``.

    Raises:
        ValueError: If ``tool_valid`` or ``tool_total_calls`` is missing or malformed.
    """
    del config, kwargs
    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1).float()
        bsz = scores.shape[0]
        device = scores.device

        tool_valid, tool_total = _prepare_mr_dapo_metadata(non_tensor_batch, bsz, device)
        adv_scalar, _, _ = _compute_mr_dapo_scalar_advantages(
            scores,
            tool_valid,
            tool_total,
            index,
            epsilon=epsilon,
            norm_adv_by_std=norm_adv_by_std,
            tool_necessity_weight=tool_necessity_weight,
            conciseness_tie_weight=conciseness_tie_weight,
            noop_tool_penalty=noop_tool_penalty,
        )

        advantages = adv_scalar.unsqueeze(-1) * response_mask.to(adv_scalar.dtype)
        return advantages, advantages


def compute_mr_dapo_diagnostics(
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
) -> dict[str, float]:
    """Return MR.DAPO shaping diagnostics for the current training batch.

    Computes the same scalar advantages and shaping terms as
    :func:`compute_mr_dapo_tool_advantage` and reports:
    - ``train/mr_dapo/mixed_group_rate``: fraction of multi-sample prompt groups
      containing both valid-tool ``T`` and direct ``D`` trajectories (i.e. groups
      where the counterfactual tool gain can be estimated).
    - ``train/mr_dapo/nonzero_shaping_rate``: fraction of trajectories with a
      non-zero shaping term.
    - ``train/mr_dapo/abs_shaping_mean``: mean absolute shaping magnitude over
      all trajectories.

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
        non_tensor_batch: Non-tensor metadata containing required ``tool_valid``
            and ``tool_total_calls`` fields.

    Returns:
        Dictionary with aggregate MR.DAPO shaping diagnostics.
    """
    del response_mask, config, kwargs
    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1).float()
        bsz = scores.shape[0]
        tool_valid, tool_total = _prepare_mr_dapo_metadata(non_tensor_batch, bsz, scores.device)
        _, _, diagnostics = _compute_mr_dapo_scalar_advantages(
            scores,
            tool_valid,
            tool_total,
            index,
            epsilon=epsilon,
            norm_adv_by_std=norm_adv_by_std,
            tool_necessity_weight=tool_necessity_weight,
            conciseness_tie_weight=conciseness_tie_weight,
            noop_tool_penalty=noop_tool_penalty,
        )
        return diagnostics
