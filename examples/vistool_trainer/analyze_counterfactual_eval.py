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

"""Paired statistical analysis for 1x3 and 2x3 counterfactual visual-tool evaluations.

Reads per-sample validation JSONL dumps produced via ``trainer.validation_data_dir``
for ``none``, ``raw_copy``, and ``random_box`` perturbations (optionally for both
a base model and a trained RL model), pairs trajectories strictly by ``sample_id``,
and reports:
- Per-condition ``acc``, ``format_ok``, ``acc | format_ok``, auxiliary unformatted
  relaxed-extraction accuracy, tool-use rates, degeneracy counts, and
  ``random_box_iou`` quantiles.
- Stratified paired deltas (``all``, ``tool_valid``, ``tool_valid_non_degenerate``,
  ``both_format_ok``, ``focus_chart_region``, ``crop_and_zoom``) with paired
  bootstrap 95% CIs and exact two-sided McNemar p-values.
- Turn-1 greedy tool-call parity checks across perturbation modes.
- 2x3 Difference-in-Differences (``Delta(Model) - Delta(Base)``) with paired
  bootstrap 95% CIs when both base and trained evaluations are supplied.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from verl.experimental.reward_loop.reward_score.chartqa_vcot import (
    _split_ground_truth,
    extract_final_answer,
    score_multi_item_answer,
)

PERTURBATION_MODES = ("none", "raw_copy", "random_box")

_TOOL_RESPONSE_SPLIT_RE = re.compile(r"</tool_response>\s*", re.IGNORECASE)
_TOOL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>|<tool_response>.*?</tool_response>", re.IGNORECASE | re.DOTALL)
_ANSWER_PHRASE_RE = re.compile(
    r"(?:the\s+(?:final\s+)?answer\s+is|answer\s*:|therefore[^:\n]*?:)\s*([^\n.?!]+)",
    re.IGNORECASE,
)


def resolve_jsonl_path(path_or_dir: Path) -> Path:
    """Resolve a JSONL file path or pick the latest ``<step>.jsonl`` inside a directory.

    Args:
        path_or_dir: Path to a JSONL file or a ``validation_data_dir`` directory.

    Returns:
        Resolved JSONL file path.

    Raises:
        FileNotFoundError: If no matching JSONL file exists.
    """
    if path_or_dir.is_file():
        return path_or_dir
    if not path_or_dir.is_dir():
        raise FileNotFoundError(f"Evaluation dump path does not exist: {path_or_dir}")

    candidates = sorted(path_or_dir.glob("*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No .jsonl validation dumps found in {path_or_dir}")

    def _sort_key(path: Path) -> tuple[int, int, str]:
        try:
            return (1, int(path.stem), path.name)
        except ValueError:
            return (0, 0, path.name)

    return max(candidates, key=_sort_key)


def load_eval_records(path_or_dir: Path) -> dict[str, dict[str, Any]]:
    """Load validation dump rows keyed by unique ``sample_id``.

    Args:
        path_or_dir: Path to a ``<step>.jsonl`` file or its parent directory.

    Returns:
        Mapping from ``sample_id`` to row dictionary.

    Raises:
        ValueError: If any row is missing ``sample_id`` or has duplicate ``sample_id``.
    """
    jsonl_path = resolve_jsonl_path(path_or_dir)
    records: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "").strip()
            if not sample_id:
                raise ValueError(
                    f"Row {line_no} in {jsonl_path} is missing a non-empty 'sample_id'; "
                    "re-run evaluation with the updated chartqa_vcot scorer so paired analysis is exact."
                )
            if sample_id in records:
                raise ValueError(
                    f"Duplicate sample_id={sample_id!r} in {jsonl_path} (row {line_no}); "
                    "paired analysis requires val_kwargs.n=1 (one trajectory per sample)."
                )
            records[sample_id] = row
    return records


def extract_relaxed_fallback_answer(solution_str: str) -> Optional[str]:
    """Extract an answer even when the model omitted ``FINAL ANSWER:`` or ``\\boxed{}``.

    Used solely as an offline auxiliary diagnostic to separate base chart-reading
    ability from strict format compliance on unformatted zero-shot trajectories.

    Args:
        solution_str: Decoded trajectory string.

    Returns:
        Best-effort extracted answer string, or ``None`` if empty.
    """
    strict, ok = extract_final_answer(solution_str)
    if ok and strict is not None:
        return strict
    if not isinstance(solution_str, str) or not solution_str.strip():
        return None

    # Focus on the final turn after any tool response blocks.
    tail = _TOOL_RESPONSE_SPLIT_RE.split(solution_str)[-1]
    tail = _TOOL_BLOCK_RE.sub(" ", tail).strip()
    if not tail:
        return None

    phrase_matches = _ANSWER_PHRASE_RE.findall(tail)
    if phrase_matches:
        cand = phrase_matches[-1].strip().rstrip(".").strip()
        if cand:
            return cand

    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = lines[-1].rstrip(".").strip()
    if last_line.lower().startswith("assistant"):
        last_line = last_line[len("assistant") :].lstrip(": ").strip()
    return last_line or None


def compute_relaxed_fallback_acc(row: dict[str, Any], *, rel_tol: float = 0.05) -> float:
    """Compute auxiliary relaxed-extraction accuracy for one dumped validation row."""
    if _as_bool_flag(row.get("format_reward")):
        return float(row.get("acc", 0.0) or 0.0)
    gt_items = _split_ground_truth(row.get("gts"))
    cand = extract_relaxed_fallback_answer(str(row.get("output") or ""))
    if cand is None or not gt_items:
        return 0.0
    pred_items = [part.strip() for part in cand.split("||") if part.strip()]
    return float(score_multi_item_answer(pred_items, gt_items, rel_tol=rel_tol))


def _as_bool_flag(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    try:
        return float(value) > 0.5
    except (TypeError, ValueError):
        return bool(value)


def _tool_name_set(row: dict[str, Any]) -> set[str]:
    raw = str(row.get("tool_names") or "").strip()
    if not raw:
        return set()
    return {part.strip() for part in raw.split(",") if part.strip()}


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Compute the exact two-sided McNemar binomial p-value for discordant pairs.

    Args:
        n10: Count of paired samples where condition A succeeded and B failed.
        n01: Count of paired samples where condition A failed and B succeeded.

    Returns:
        Two-sided exact p-value in ``[0.0, 1.0]``.
    """
    m = int(n10) + int(n01)
    if m <= 0:
        return 1.0
    k = min(int(n10), int(n01))
    log2 = math.log(2.0)
    if m <= 1000:
        tail = sum(math.comb(m, i) for i in range(k + 1)) / float(1 << m)
    else:
        log_fact_m = math.lgamma(m + 1)
        tail = sum(math.exp(log_fact_m - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * log2) for i in range(k + 1))
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[Optional[float], Optional[float]]:
    """Compute a percentile paired bootstrap confidence interval over per-sample differences.

    Args:
        diffs: 1-D array of per-sample paired differences ``a_i - b_i``.
        n_bootstrap: Number of bootstrap resamples.
        seed: Deterministic RNG seed.
        alpha: Two-sided significance level (default ``0.05`` for 95% CI).

    Returns:
        Tuple ``(ci_low, ci_high)``, or ``(None, None)`` when ``diffs`` is empty.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return None, None
    if n == 1:
        val = float(arr[0])
        return val, val

    rng = np.random.default_rng(seed)
    # Chunk bootstrap indexing to keep peak memory tiny even for large N.
    chunk_size = max(1, min(n_bootstrap, 2000))
    means = np.empty(n_bootstrap, dtype=np.float64)
    offset = 0
    while offset < n_bootstrap:
        step = min(chunk_size, n_bootstrap - offset)
        idx = rng.integers(0, n, size=(step, n))
        means[offset : offset + step] = arr[idx].mean(axis=1)
        offset += step

    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return low, high


def summarize_condition(records: dict[str, dict[str, Any]], sample_ids: list[str]) -> dict[str, Any]:
    """Compute per-condition accuracy, format, tool-use, and perturbation diagnostics."""
    n = len(sample_ids)
    if n == 0:
        return {"n": 0}

    accs = np.array([float(records[sid].get("acc", 0.0) or 0.0) for sid in sample_ids], dtype=np.float64)
    fmts = np.array([1.0 if _as_bool_flag(records[sid].get("format_reward")) else 0.0 for sid in sample_ids])
    relaxed = np.array([compute_relaxed_fallback_acc(records[sid]) for sid in sample_ids], dtype=np.float64)
    tool_valid = np.array([_as_bool_flag(records[sid].get("tool_valid")) for sid in sample_ids], dtype=bool)
    tool_total = np.array([float(records[sid].get("tool_total_calls", 0.0) or 0.0) for sid in sample_ids])
    noop = (tool_total > 0.5) & (~tool_valid)
    direct = (tool_total <= 0.5) & (~tool_valid)

    focus_valid = np.array(["focus_chart_region" in _tool_name_set(records[sid]) for sid in sample_ids], dtype=bool)
    crop_valid = np.array(["crop_and_zoom" in _tool_name_set(records[sid]) for sid in sample_ids], dtype=bool)
    degen = np.array(
        [_as_bool_flag(records[sid].get("perturbation_degenerate")) for sid in sample_ids],
        dtype=bool,
    )
    ious = [
        float(records[sid]["random_box_iou"]) for sid in sample_ids if records[sid].get("random_box_iou") is not None
    ]

    fmt_mask = fmts > 0.5
    n_fmt = int(fmt_mask.sum())
    n_tool_valid = int(tool_valid.sum())
    n_degen_tool = int((tool_valid & degen).sum())

    return {
        "n": n,
        "acc": float(accs.mean()),
        "format_ok": float(fmts.mean()),
        "n_format_ok": n_fmt,
        "acc_given_format_ok": float(accs[fmt_mask].mean()) if n_fmt > 0 else None,
        "acc_relaxed_fallback": float(relaxed.mean()),
        "tool_valid_rate": float(tool_valid.mean()),
        "n_tool_valid": n_tool_valid,
        "tool_total_calls_mean": float(tool_total.mean()),
        "noop_tool_rate": float(noop.mean()),
        "direct_rate": float(direct.mean()),
        "focus_valid_rate": float(focus_valid.mean()),
        "crop_valid_rate": float(crop_valid.mean()),
        "degenerate_count": n_degen_tool,
        "degenerate_rate_among_tool_valid": float(n_degen_tool / n_tool_valid) if n_tool_valid > 0 else 0.0,
        "random_box_iou_count": len(ious),
        "random_box_iou_mean": float(np.mean(ious)) if ious else None,
        "random_box_iou_median": float(np.median(ious)) if ious else None,
        "random_box_iou_p90": float(np.quantile(ious, 0.9)) if ious else None,
    }


def compare_pair_on_subset(
    rec_a: dict[str, dict[str, Any]],
    rec_b: dict[str, dict[str, Any]],
    sample_ids: list[str],
    *,
    metric: str = "acc",
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare condition A vs condition B on a paired list of ``sample_id``s."""
    n = len(sample_ids)
    if n == 0:
        return {
            "n": 0,
            "mean_a": None,
            "mean_b": None,
            "delta": None,
            "ci95": [None, None],
            "n10": 0,
            "n01": 0,
            "mcnemar_p": 1.0,
        }

    def _extract(rec: dict[str, dict[str, Any]], sid: str) -> float:
        if metric == "format_ok":
            return 1.0 if _as_bool_flag(rec[sid].get("format_reward")) else 0.0
        if metric == "acc_relaxed_fallback":
            return compute_relaxed_fallback_acc(rec[sid])
        return float(rec[sid].get("acc", 0.0) or 0.0)

    vals_a = np.array([_extract(rec_a, sid) for sid in sample_ids], dtype=np.float64)
    vals_b = np.array([_extract(rec_b, sid) for sid in sample_ids], dtype=np.float64)
    diffs = vals_a - vals_b
    ci_low, ci_high = paired_bootstrap_ci(diffs, n_bootstrap=n_bootstrap, seed=seed)

    a_bin = vals_a > 0.5
    b_bin = vals_b > 0.5
    n10 = int((a_bin & (~b_bin)).sum())
    n01 = int(((~a_bin) & b_bin).sum())

    return {
        "n": n,
        "mean_a": float(vals_a.mean()),
        "mean_b": float(vals_b.mean()),
        "delta": float(diffs.mean()),
        "ci95": [ci_low, ci_high],
        "n10": n10,
        "n01": n01,
        "mcnemar_p": exact_mcnemar_pvalue(n10, n01),
    }


def analyze_single_model(
    mode_records: dict[str, dict[str, dict[str, Any]]],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Analyze a 1x3 counterfactual suite (``none`` / ``raw_copy`` / ``random_box``)."""
    missing_modes = [m for m in PERTURBATION_MODES if m not in mode_records]
    if missing_modes:
        raise ValueError(f"Missing perturbation modes: {missing_modes}")

    id_sets = {m: set(mode_records[m].keys()) for m in PERTURBATION_MODES}
    common_ids = sorted(set.intersection(*id_sets.values()))
    warnings: list[str] = []
    for mode in PERTURBATION_MODES:
        extra = len(id_sets[mode] - set(common_ids))
        if extra > 0:
            warnings.append(f"Mode '{mode}' has {extra} unpaired sample_id(s) excluded from paired comparison.")

    summaries = {mode: summarize_condition(mode_records[mode], common_ids) for mode in PERTURBATION_MODES}

    none_rec = mode_records["none"]
    paired: dict[str, Any] = {}
    turn1_parity: dict[str, Any] = {}

    for pert in ("raw_copy", "random_box"):
        pert_rec = mode_records[pert]
        tool_valid_ids = [sid for sid in common_ids if _as_bool_flag(none_rec[sid].get("tool_valid"))]
        non_degen_ids = [
            sid for sid in tool_valid_ids if not _as_bool_flag(pert_rec[sid].get("perturbation_degenerate"))
        ]
        both_fmt_ids = [
            sid
            for sid in common_ids
            if _as_bool_flag(none_rec[sid].get("format_reward")) and _as_bool_flag(pert_rec[sid].get("format_reward"))
        ]
        non_degen_both_fmt_ids = [
            sid
            for sid in non_degen_ids
            if _as_bool_flag(none_rec[sid].get("format_reward")) and _as_bool_flag(pert_rec[sid].get("format_reward"))
        ]
        focus_ids = [sid for sid in non_degen_ids if "focus_chart_region" in _tool_name_set(none_rec[sid])]
        crop_ids = [sid for sid in non_degen_ids if "crop_and_zoom" in _tool_name_set(none_rec[sid])]

        strata = {
            "all": common_ids,
            "tool_valid": tool_valid_ids,
            "tool_valid_non_degenerate": non_degen_ids,
            "both_format_ok": both_fmt_ids,
            "tool_valid_non_degenerate_both_format_ok": non_degen_both_fmt_ids,
            "focus_non_degenerate": focus_ids,
            "crop_non_degenerate": crop_ids,
        }
        paired[pert] = {
            stratum: {
                metric: compare_pair_on_subset(
                    none_rec,
                    pert_rec,
                    sids,
                    metric=metric,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )
                for metric in ("acc", "format_ok", "acc_relaxed_fallback")
            }
            for stratum, sids in strata.items()
        }

        if common_ids:
            tv_match = np.mean(
                [
                    _as_bool_flag(none_rec[sid].get("tool_valid")) == _as_bool_flag(pert_rec[sid].get("tool_valid"))
                    for sid in common_ids
                ]
            )
            tn_match = np.mean([_tool_name_set(none_rec[sid]) == _tool_name_set(pert_rec[sid]) for sid in common_ids])
        else:
            tv_match, tn_match = 0.0, 0.0
        turn1_parity[pert] = {
            "tool_valid_agreement": float(tv_match),
            "tool_names_agreement": float(tn_match),
        }

    return {
        "n_paired": len(common_ids),
        "warnings": warnings,
        "conditions": summaries,
        "paired_vs_none": paired,
        "turn1_parity": turn1_parity,
    }


def analyze_2x3_did(
    base_records: dict[str, dict[str, dict[str, Any]]],
    model_records: dict[str, dict[str, dict[str, Any]]],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 2x3 Difference-in-Differences ``Delta(Model) - Delta(Base)`` with paired bootstrap CIs."""
    all_sets = [set(base_records[m].keys()) for m in PERTURBATION_MODES] + [
        set(model_records[m].keys()) for m in PERTURBATION_MODES
    ]
    common_ids = sorted(set.intersection(*all_sets))

    def _metric_val(rec: dict[str, dict[str, Any]], sid: str, metric: str) -> float:
        if metric == "format_ok":
            return 1.0 if _as_bool_flag(rec[sid].get("format_reward")) else 0.0
        if metric == "acc_relaxed_fallback":
            return compute_relaxed_fallback_acc(rec[sid])
        return float(rec[sid].get("acc", 0.0) or 0.0)

    did_results: dict[str, Any] = {"n_paired": len(common_ids), "comparisons": {}}
    for pert in ("raw_copy", "random_box"):
        model_tv_non_degen = [
            sid
            for sid in common_ids
            if _as_bool_flag(model_records["none"][sid].get("tool_valid"))
            and not _as_bool_flag(model_records[pert][sid].get("perturbation_degenerate"))
        ]
        both_tv_non_degen = [
            sid
            for sid in model_tv_non_degen
            if _as_bool_flag(base_records["none"][sid].get("tool_valid"))
            and not _as_bool_flag(base_records[pert][sid].get("perturbation_degenerate"))
        ]
        strata = {
            "all": common_ids,
            "model_tool_valid_non_degenerate": model_tv_non_degen,
            "both_tool_valid_non_degenerate": both_tv_non_degen,
        }
        did_results["comparisons"][pert] = {}
        for stratum, sids in strata.items():
            did_results["comparisons"][pert][stratum] = {}
            for metric in ("acc", "format_ok", "acc_relaxed_fallback"):
                if not sids:
                    did_results["comparisons"][pert][stratum][metric] = {
                        "n": 0,
                        "delta_base": None,
                        "delta_model": None,
                        "did": None,
                        "ci95": [None, None],
                    }
                    continue
                d_base = np.array(
                    [
                        _metric_val(base_records["none"], sid, metric) - _metric_val(base_records[pert], sid, metric)
                        for sid in sids
                    ],
                    dtype=np.float64,
                )
                d_model = np.array(
                    [
                        _metric_val(model_records["none"], sid, metric) - _metric_val(model_records[pert], sid, metric)
                        for sid in sids
                    ],
                    dtype=np.float64,
                )
                did_arr = d_model - d_base
                ci_low, ci_high = paired_bootstrap_ci(did_arr, n_bootstrap=n_bootstrap, seed=seed)
                did_results["comparisons"][pert][stratum][metric] = {
                    "n": len(sids),
                    "delta_base": float(d_base.mean()),
                    "delta_model": float(d_model.mean()),
                    "did": float(did_arr.mean()),
                    "ci95": [ci_low, ci_high],
                }
    return did_results


def _fmt_pct(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value * 100.0:.2f}%"


def _fmt_pp(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value * 100.0:+.2f}pp"


def _fmt_ci_pp(ci: list[Optional[float]]) -> str:
    if ci[0] is None or ci[1] is None:
        return "N/A"
    return f"[{ci[0] * 100.0:+.2f}, {ci[1] * 100.0:+.2f}]pp"


def format_markdown_report(
    *,
    model_name: str,
    model_analysis: dict[str, Any],
    base_name: Optional[str] = None,
    base_analysis: Optional[dict[str, Any]] = None,
    did_analysis: Optional[dict[str, Any]] = None,
) -> str:
    """Format single-model or 2x3 counterfactual analysis results as Markdown tables."""
    lines: list[str] = ["# Counterfactual Visual-Tool Evaluation Report", ""]

    panels: list[tuple[str, dict[str, Any]]] = []
    if base_name and base_analysis is not None:
        panels.append((base_name, base_analysis))
    panels.append((model_name, model_analysis))

    for label, analysis in panels:
        lines.append(f"## {label} (Paired N={analysis['n_paired']})")
        for warn in analysis.get("warnings", []):
            lines.append(f"> WARNING: {warn}")
        lines.append("")
        lines.append(
            "| Mode | Acc | Format OK | Acc \\| Format OK (n) | Aux Relaxed Acc | "
            "Tool Valid | Focus / Crop | Degenerate (of Valid) | Rand-Box IoU (mean / med / p90) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mode in PERTURBATION_MODES:
            c = analysis["conditions"][mode]
            iou_str = (
                "N/A"
                if c["random_box_iou_mean"] is None
                else (
                    f"{c['random_box_iou_mean']:.3f} / {c['random_box_iou_median']:.3f} / {c['random_box_iou_p90']:.3f}"
                )
            )
            lines.append(
                f"| `{mode}` | {_fmt_pct(c['acc'])} | {_fmt_pct(c['format_ok'])} | "
                f"{_fmt_pct(c['acc_given_format_ok'])} ({c['n_format_ok']}) | {_fmt_pct(c['acc_relaxed_fallback'])} | "
                f"{_fmt_pct(c['tool_valid_rate'])} ({c['n_tool_valid']}) | "
                f"{_fmt_pct(c['focus_valid_rate'])} / {_fmt_pct(c['crop_valid_rate'])} | "
                f"{c['degenerate_count']} ({_fmt_pct(c['degenerate_rate_among_tool_valid'])}) | {iou_str} |"
            )
        lines.append("")
        lines.append("### Paired Deltas vs `none` (`Δ = none − perturbed`)")
        lines.append(
            "| Contrast | Stratum | N | `none` Acc | Pert Acc | Δ Acc | 95% Bootstrap CI | "
            "Discordant (10/01) | McNemar p | Δ Format OK |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pert, delta_label in (("raw_copy", "Δ_visual"), ("random_box", "Δ_grounding")):
            for stratum in (
                "all",
                "tool_valid",
                "tool_valid_non_degenerate",
                "both_format_ok",
                "tool_valid_non_degenerate_both_format_ok",
                "focus_non_degenerate",
                "crop_non_degenerate",
            ):
                acc_stats = analysis["paired_vs_none"][pert][stratum]["acc"]
                fmt_stats = analysis["paired_vs_none"][pert][stratum]["format_ok"]
                lines.append(
                    f"| `{delta_label}` (`{pert}`) | `{stratum}` | {acc_stats['n']} | "
                    f"{_fmt_pct(acc_stats['mean_a'])} | {_fmt_pct(acc_stats['mean_b'])} | "
                    f"{_fmt_pp(acc_stats['delta'])} | {_fmt_ci_pp(acc_stats['ci95'])} | "
                    f"{acc_stats['n10']}/{acc_stats['n01']} | {acc_stats['mcnemar_p']:.4g} | "
                    f"{_fmt_pp(fmt_stats['delta'])} |"
                )
        lines.append("")
        lines.append(
            "Turn-1 Parity vs `none`: "
            + ", ".join(
                f"`{p}` tool_valid={_fmt_pct(analysis['turn1_parity'][p]['tool_valid_agreement'])} "
                f"tool_names={_fmt_pct(analysis['turn1_parity'][p]['tool_names_agreement'])}"
                for p in ("raw_copy", "random_box")
            )
        )
        lines.append("")

    if did_analysis is not None:
        lines.append(
            f"## 2x3 Difference-in-Differences "
            f"(`Δ({model_name}) − Δ({base_name})`, Paired N={did_analysis['n_paired']})"
        )
        lines.append("")
        lines.append("| Contrast | Stratum | Metric | N | Δ(Base) | Δ(Model) | DiD | 95% Bootstrap CI |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for pert, label in (("raw_copy", "DiD_visual"), ("random_box", "DiD_grounding")):
            for stratum in ("all", "model_tool_valid_non_degenerate", "both_tool_valid_non_degenerate"):
                for metric in ("acc", "format_ok", "acc_relaxed_fallback"):
                    entry = did_analysis["comparisons"][pert][stratum][metric]
                    lines.append(
                        f"| `{label}` | `{stratum}` | `{metric}` | {entry['n']} | "
                        f"{_fmt_pp(entry['delta_base'])} | {_fmt_pp(entry['delta_model'])} | "
                        f"{_fmt_pp(entry['did'])} | {_fmt_ci_pp(entry['ci95'])} |"
                    )
        lines.append("")

    return "\n".join(lines)


def _load_mode_group(paths: dict[str, Path]) -> dict[str, dict[str, dict[str, Any]]]:
    return {mode: load_eval_records(path) for mode, path in paths.items()}


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for paired 1x3 or 2x3 counterfactual evaluation analysis."""
    parser = argparse.ArgumentParser(description="Analyze paired counterfactual visual-tool evaluation dumps.")
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=None,
        help=(
            "Root directory containing subdirectories `<model-prefix>_{none,raw_copy,random_box}` "
            "and optionally `<base-prefix>_{none,raw_copy,random_box}`."
        ),
    )
    parser.add_argument(
        "--model-prefix", default="g4_step5", help="Directory prefix under --eval-root for trained model."
    )
    parser.add_argument("--base-prefix", default="base", help="Directory prefix under --eval-root for base model.")
    parser.add_argument("--model-none", type=Path, default=None, help="JSONL or dir for trained model (none).")
    parser.add_argument("--model-raw-copy", type=Path, default=None, help="JSONL or dir for trained model (raw_copy).")
    parser.add_argument(
        "--model-random-box", type=Path, default=None, help="JSONL or dir for trained model (random_box)."
    )
    parser.add_argument("--base-none", type=Path, default=None, help="Optional JSONL or dir for base model (none).")
    parser.add_argument(
        "--base-raw-copy", type=Path, default=None, help="Optional JSONL or dir for base model (raw_copy)."
    )
    parser.add_argument(
        "--base-random-box", type=Path, default=None, help="Optional JSONL or dir for base model (random_box)."
    )
    parser.add_argument("--n-bootstrap", type=int, default=10000, help="Bootstrap resamples for 95% CIs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic bootstrap RNG seed.")
    parser.add_argument(
        "--output-json", type=Path, default=None, help="Optional path to save full structured JSON report."
    )
    args = parser.parse_args(argv)

    model_paths = {
        "none": args.model_none or (args.eval_root / f"{args.model_prefix}_none" if args.eval_root else None),
        "raw_copy": args.model_raw_copy
        or (args.eval_root / f"{args.model_prefix}_raw_copy" if args.eval_root else None),
        "random_box": args.model_random_box
        or (args.eval_root / f"{args.model_prefix}_random_box" if args.eval_root else None),
    }
    if any(p is None for p in model_paths.values()):
        parser.error("Provide --eval-root or all three of --model-none / --model-raw-copy / --model-random-box.")

    model_records = _load_mode_group({k: v for k, v in model_paths.items() if v is not None})
    model_analysis = analyze_single_model(model_records, n_bootstrap=args.n_bootstrap, seed=args.seed)

    base_paths_raw = {
        "none": args.base_none or (args.eval_root / f"{args.base_prefix}_none" if args.eval_root else None),
        "raw_copy": args.base_raw_copy or (args.eval_root / f"{args.base_prefix}_raw_copy" if args.eval_root else None),
        "random_box": args.base_random_box
        or (args.eval_root / f"{args.base_prefix}_random_box" if args.eval_root else None),
    }
    has_base = all(p is not None and p.exists() for p in base_paths_raw.values())
    base_analysis: Optional[dict[str, Any]] = None
    did_analysis: Optional[dict[str, Any]] = None
    if has_base:
        base_records = _load_mode_group({k: v for k, v in base_paths_raw.items() if v is not None})
        base_analysis = analyze_single_model(base_records, n_bootstrap=args.n_bootstrap, seed=args.seed)
        did_analysis = analyze_2x3_did(base_records, model_records, n_bootstrap=args.n_bootstrap, seed=args.seed)

    report_md = format_markdown_report(
        model_name=args.model_prefix,
        model_analysis=model_analysis,
        base_name=args.base_prefix if has_base else None,
        base_analysis=base_analysis,
        did_analysis=did_analysis,
    )
    print(report_md)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": args.model_prefix,
            "model": model_analysis,
            "base_name": args.base_prefix if has_base else None,
            "base": base_analysis,
            "did_2x3": did_analysis,
        }
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
