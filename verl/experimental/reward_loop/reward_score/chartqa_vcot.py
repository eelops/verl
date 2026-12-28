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

"""Anti-hacking verifiable reward (RLVR) scorer for ChartQA multi-turn visual reasoning.

Fixes two reward-hacking and metric-alignment bugs in legacy ReFocus ChartQA scoring:
1. Strict cardinality check + 1-to-1 bipartite matching blocks multi-candidate
   spamming (e.g. predicting ``16||16||16`` for ground truth ``16`` or
   ``Alice||Alice`` for ``Alice|||Bob``).
2. Binary 5% relative tolerance (official ChartQA Relaxed Accuracy) replaces
   continuous similarity scores that caused near-miss pseudo-rewards and
   zero-variance dead groups under DAPO dynamic sampling.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

_FINAL_ANSWER_RE = re.compile(
    r"FINAL\s+ANSWER\s*:\s*(.*?)(?:\s*TERMINATE\b|\.\s*$|\.$|\n|$)",
    re.IGNORECASE,
)


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last balanced ``\\boxed{...}`` expression, if any."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def extract_final_answer(solution_str: str) -> tuple[Optional[str], bool]:
    """Extract the final answer from a single- or multi-turn trajectory string.

    Prefers the last ``FINAL ANSWER: ...`` match so earlier reasoning drafts or
    tool outputs do not shadow the final turn's conclusion; falls back to the
    last balanced ``\\boxed{...}`` expression.

    Args:
        solution_str: Decoded trajectory text.

    Returns:
        Tuple ``(answer_text, format_ok)``. ``format_ok`` is ``True`` when a
        non-empty answer was cleanly extracted via one of the expected formats.
    """
    if not isinstance(solution_str, str) or not solution_str.strip():
        return None, False

    matches = _FINAL_ANSWER_RE.findall(solution_str)
    if matches:
        ans = matches[-1].strip().rstrip(".").strip()
        if ans:
            return ans, True

    boxed = _extract_last_boxed(solution_str)
    if boxed:
        ans = boxed.strip().rstrip(".").strip()
        if ans:
            return ans, True

    return None, False


def _normalize_text(value: str) -> str:
    """Normalize whitespace, surrounding quotes, and casing for string matching."""
    cleaned = value.strip().strip("\"'`").strip()
    return re.sub(r"\s+", " ", cleaned).lower()


def _try_parse_number(value: str) -> Optional[float]:
    """Parse common chart number formats (commas, currency symbols, percent signs)."""
    cleaned = _normalize_text(value)
    if not cleaned:
        return None
    # Strip leading currency symbols and trailing percent sign.
    cleaned = re.sub(r"^[$€£¥]\s*", "", cleaned)
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    cleaned = cleaned.replace(",", "")
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def is_item_match(pred: str, gt: str, *, rel_tol: float = 0.05) -> bool:
    """Return True if a single predicted item matches a single ground-truth item.

    Uses official ChartQA Relaxed Accuracy (``<= 5%`` relative tolerance) when
    both sides parse as numbers, and case-insensitive normalized exact match
    otherwise.

    Args:
        pred: Predicted answer item string.
        gt: Ground-truth answer item string.
        rel_tol: Maximum allowed relative error for numeric answers.

    Returns:
        ``True`` if matched, ``False`` otherwise.
    """
    pred_num = _try_parse_number(pred)
    gt_num = _try_parse_number(gt)
    if pred_num is not None and gt_num is not None:
        if gt_num == 0.0:
            return abs(pred_num) <= 1e-6
        return abs(pred_num - gt_num) / abs(gt_num) <= rel_tol + 1e-12
    return _normalize_text(pred) == _normalize_text(gt)


def score_multi_item_answer(
    pred_items: list[str],
    gt_items: list[str],
    *,
    rel_tol: float = 0.05,
) -> float:
    """Score multi-item answers via strict cardinality check and 1-to-1 bipartite matching.

    Args:
        pred_items: List of predicted sub-answers (split on ``||``).
        gt_items: List of ground-truth sub-answers (split on ``|||``).
        rel_tol: Relative numeric tolerance (default ``0.05``).

    Returns:
        ``1.0`` iff ``len(pred_items) == len(gt_items) > 0`` and there exists a
        perfect 1-to-1 matching between predicted and ground-truth items;
        otherwise ``0.0``.
    """
    n = len(gt_items)
    if n == 0 or len(pred_items) != n:
        return 0.0

    adj: list[list[int]] = [
        [j for j in range(n) if is_item_match(pred_items[i], gt_items[j], rel_tol=rel_tol)] for i in range(n)
    ]

    # Kuhn's augmenting-path algorithm for maximum bipartite matching.
    match_gt: list[int] = [-1] * n

    def _try_match(pred_idx: int, visited: list[bool]) -> bool:
        for gt_idx in adj[pred_idx]:
            if visited[gt_idx]:
                continue
            visited[gt_idx] = True
            if match_gt[gt_idx] == -1 or _try_match(match_gt[gt_idx], visited):
                match_gt[gt_idx] = pred_idx
                return True
        return False

    matched_count = 0
    for pred_idx in range(n):
        if _try_match(pred_idx, [False] * n):
            matched_count += 1

    return 1.0 if matched_count == n else 0.0


def _split_ground_truth(ground_truth: Any) -> list[str]:
    """Normalize ground-truth representation (string with ``|||`` or list) into items."""
    if isinstance(ground_truth, (list, tuple)):
        return [str(x).strip() for x in ground_truth if str(x).strip()]
    gt_str = str(ground_truth or "").strip()
    if not gt_str:
        return []
    return [part.strip() for part in gt_str.split("|||") if part.strip()]


def _build_sample_id(info: dict[str, Any]) -> str:
    """Build a stable per-sample identifier for paired evaluation dumps."""
    split = info.get("split")
    index = info.get("index")
    rec_id = info.get("id")
    if split is None and index is None and rec_id is None:
        return ""
    return f"{'' if split is None else split}:{'' if index is None else index}:{'' if rec_id is None else rec_id}"


def _extract_tool_names(info: dict[str, Any]) -> tuple[str, str]:
    """Return comma-separated ``(valid_tool_names, called_tool_names)`` from ``vistool_history``."""
    history = info.get("vistool_history")
    if not isinstance(history, list):
        return "", ""
    valid_names: list[str] = []
    called_names: list[str] = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("tool", "")).strip()
        if not name:
            continue
        called_names.append(name)
        if entry.get("valid"):
            valid_names.append(name)
    return ",".join(valid_names), ",".join(called_names)


def _extract_tool_breakdown(info: dict[str, Any]) -> tuple[int, int, float]:
    """Return ``(calc_valid_calls, zoom_valid_calls, multi_tool_chain)`` from ``vistool_history``."""
    history = info.get("vistool_history")
    if not isinstance(history, list):
        return 0, 0, 0.0
    calc_valid = 0
    zoom_valid = 0
    for entry in history:
        if not isinstance(entry, dict) or not entry.get("valid"):
            continue
        name = str(entry.get("tool", "")).strip().lower()
        if name == "calculator":
            calc_valid += 1
        elif name in ("zoom_in", "crop_and_zoom"):
            zoom_valid += 1
    chained = 1.0 if (calc_valid > 0 and zoom_valid > 0) else 0.0
    return calc_valid, zoom_valid, chained


def compute_score(
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict[str, Any]] = None,
    *,
    rel_tol: float = 0.05,
    format_weight: float = 0.0,
    invalid_tool_penalty: float = 0.0,
    tool_cost_penalty: float = 0.0,
) -> dict[str, Any]:
    """Compute anti-hacking verifiable reward and tool diagnostics for ChartQA trajectories.

    Args:
        solution_str: Full decoded assistant trajectory text.
        ground_truth: Ground-truth answer string (multi-answer separated by ``|||``)
            or list of answer strings.
        extra_info: Optional metadata dictionary (including ``vistool_valid_calls``,
            ``vistool_total_calls``, ``vistool_perturbation_degenerate``,
            ``vistool_random_box_iou``, ``vistool_history``, ``num_turns``, and
            dataset identifiers ``split``/``index``/``id`` forwarded from
            ``AgentLoop``).
        rel_tol: Numeric relative error tolerance (default ``0.05`` = 5%).
        format_weight: Optional blend weight for ``format_reward`` in ``score``.
            Defaults to ``0.0`` (pure binary accuracy) to keep RLVR clean and
            compatible with DAPO ``filter_groups`` and GDPO decoupled normalization.
        invalid_tool_penalty: Penalty subtracted per invalid tool call
            (``N_total - N_valid``). Defaults to ``0.0`` for v1 compatibility;
            ``chartqa_v2`` preset uses ``0.10``.
        tool_cost_penalty: Optional penalty subtracted per tool call
            (``N_total``). Defaults to ``0.0`` so early RL does not accelerate
            tool collapse; enable only for efficiency ablations after convergence.

    Returns:
        Dictionary with keys ``score``, ``acc``, ``format_reward``, ``tool_valid``,
        ``tool_valid_calls``, ``tool_total_calls``, ``tool_invalid_calls``,
        ``calc_valid_calls``, ``zoom_valid_calls``, ``multi_tool_chain``,
        ``num_turns``, ``perturbation_degenerate``, ``random_box_iou``,
        ``sample_id``, ``tool_names``, and ``called_tool_names``.
    """
    extracted, format_ok = extract_final_answer(solution_str)
    gt_items = _split_ground_truth(ground_truth)

    if extracted is not None and gt_items:
        pred_items = [part.strip() for part in extracted.split("||") if part.strip()]
        acc = score_multi_item_answer(pred_items, gt_items, rel_tol=rel_tol)
    else:
        acc = 0.0

    format_score = 1.0 if format_ok else 0.0

    info = extra_info if isinstance(extra_info, dict) else {}
    valid_calls = int(info.get("vistool_valid_calls", 0) or 0)
    total_calls = int(info.get("vistool_total_calls", 0) or 0)
    invalid_calls = max(0, total_calls - valid_calls)
    num_turns = int(info.get("num_turns", 1) or 1)
    perturbation_degenerate = 1.0 if bool(info.get("vistool_perturbation_degenerate", False)) else 0.0
    raw_iou = info.get("vistool_random_box_iou")
    random_box_iou = float(raw_iou) if raw_iou is not None else None
    valid_tool_names, called_tool_names = _extract_tool_names(info)
    calc_valid_calls, zoom_valid_calls, multi_tool_chain = _extract_tool_breakdown(info)

    overall = (
        (1.0 - format_weight) * acc
        + format_weight * format_score
        - float(invalid_tool_penalty) * invalid_calls
        - float(tool_cost_penalty) * total_calls
    )

    return {
        "score": float(overall),
        "acc": float(acc),
        "format_reward": float(format_score),
        "tool_valid": 1.0 if valid_calls > 0 else 0.0,
        "tool_valid_calls": float(valid_calls),
        "tool_total_calls": float(total_calls),
        "tool_invalid_calls": float(invalid_calls),
        "calc_valid_calls": float(calc_valid_calls),
        "zoom_valid_calls": float(zoom_valid_calls),
        "multi_tool_chain": float(multi_tool_chain),
        "num_turns": float(num_turns),
        "perturbation_degenerate": perturbation_degenerate,
        "random_box_iou": random_box_iou,
        "sample_id": _build_sample_id(info),
        "tool_names": valid_tool_names,
        "called_tool_names": called_tool_names,
    }
