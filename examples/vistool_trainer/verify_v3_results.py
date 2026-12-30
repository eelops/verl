#!/usr/bin/env python3
"""Independent re-computation of every number quoted in RESULTS_V3.md.

Usage:
    python examples/vistool_trainer/verify_v3_results.py \
        --results-dir examples/vistool_trainer/results/v3

The script reads only the archived per-sample evaluation JSONs (never the
markdown report) and recomputes: summary metrics, crop-area audit,
per-source breakdown, paired McNemar exact tests, bootstrap confidence
intervals, and the RL training-curve summary.  It prints a PASS/FAIL line
for each claim it can check, and exits non-zero if any hard check fails.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path

EVAL_DIR = "benchmark_eval"
FILES = {
    "chartqa_test": {
        "hr": "g1_sft_highres_direct_v3_chartqa_test.json",
        "sft": "g1_sft_v3_agent_chartqa_test.json",
        "rl": "g2_sft_dapo_v3_step30_agent_chartqa_test.json",
    },
    "synthetic_test": {
        "hr": "g1_sft_highres_direct_v3_synthetic_test.json",
        "sft": "g1_sft_v3_agent_synthetic_test.json",
        "rl": "g2_sft_dapo_v3_step30_agent_synthetic_test.json",
    },
}
ZOOM_TOOLS = ("zoom_in", "crop_and_zoom")

FAILURES: list[str] = []


def load(path: Path):
    return json.load(io.open(path, encoding="utf-8"))


def check(label: str, got, want, tol: float = 5e-4) -> None:
    ok = abs(got - want) <= tol
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: got={got:.4f} want={want:.4f}")
    if not ok:
        FAILURES.append(label)


def crop_areas(samples):
    areas = []
    for s in samples:
        tw, th = s["thumb_size"]
        for tc in s.get("parsed_tool_calls", []):
            if tc["name"] in ZOOM_TOOLS:
                b = tc["arguments"].get("bbox_2d")
                if not b or len(b) != 4:
                    continue
                x1, y1, x2, y2 = b
                w = max(0, min(x2, tw) - max(x1, 0))
                h = max(0, min(y2, th) - max(y1, 0))
                areas.append(w * h / (tw * th))
    return areas


def mcnemar_exact(a: dict, b: dict):
    """Exact two-sided McNemar test on paired 0/1 correctness dicts."""
    b01 = sum(1 for k in a if a[k] == 0 and b[k] == 1)
    b10 = sum(1 for k in a if a[k] == 1 and b[k] == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b01, b10) + 1)) / (2 ** n)
    return b01, b10, min(1.0, 2 * tail)


def bootstrap_ci(a: dict, b: dict, seed: int = 0, resamples: int = 5000):
    ids = list(a)
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        pick = [rng.choice(ids) for _ in range(len(ids))]
        diffs.append(sum(b[i] - a[i] for i in pick) / len(pick))
    diffs.sort()
    lo = diffs[int(0.025 * resamples)]
    hi = diffs[int(0.975 * resamples)]
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="examples/vistool_trainer/results/v3")
    args = ap.parse_args()
    root = Path(args.results_dir)
    eval_dir = root / EVAL_DIR

    data = {}
    for ds, fs in FILES.items():
        data[ds] = {}
        for key, fn in fs.items():
            data[ds][key] = load(eval_dir / fn)

    print("\n=== 1. Summary metrics (recomputed from samples) ===")
    for ds in FILES:
        for key in ("hr", "sft", "rl"):
            d = data[ds][key]
            s = d["summary"]
            samples = d["samples"]
            n = len(samples)
            acc = sum(x["acc"] for x in samples) / n
            fmt = sum(x["format_ok"] for x in samples) / n
            vtok = sum(x["visual_tokens"] for x in samples) / n
            zoom = sum("zoom_in" in x["tool_names"] for x in samples) / n
            calc = sum("calculator" in x["tool_names"] for x in samples) / n
            chain = sum(
                "zoom_in" in x["tool_names"] and "calculator" in x["tool_names"]
                for x in samples
            ) / n
            print(f"{ds:15s} {key:4s} n={n} acc={acc:.4f} fmt={fmt:.4f} "
                  f"zoom={zoom:.4f} calc={calc:.4f} chain={chain:.4f} vtok={vtok:.1f}")
            check(f"{ds}/{key} acc matches summary", acc, s["acc"])
            check(f"{ds}/{key} fmt matches summary", fmt, s["format_ok"])
            check(f"{ds}/{key} vtok matches summary", vtok, s["avg_visual_tokens"], 1e-2)

    print("\n=== 2. Crop-area audit (normalized by thumb_size) ===")
    for ds in FILES:
        samples = data[ds]["rl"]["samples"]
        areas = crop_areas(samples)
        if not areas:
            print(f"{ds}: no crops")
            continue
        n = len(areas)
        areas_sorted = sorted(areas)
        print(f"{ds}: crops={n} mean={sum(areas)/n:.4f} "
              f"median={areas_sorted[n//2]:.4f} "
              f"p10={areas_sorted[int(0.1*n)]:.4f} p90={areas_sorted[int(0.9*n)]:.4f} "
              f"ge50={sum(a >= 0.5 for a in areas)/n:.4f} "
              f"ge70={sum(a >= 0.7 for a in areas)/n:.4f}")

    print("\n=== 3. Per-source breakdown ===")
    for ds in FILES:
        groups = defaultdict(list)
        for key in ("hr", "sft", "rl"):
            for s in data[ds][key]["samples"]:
                groups[s["source"]].append((key, s))
        for src in sorted(groups):
            row = defaultdict(list)
            for key, s in groups[src]:
                row[key].append(s["acc"])
            print(f"{src:26s} N={len(row['rl']):4d} "
                  f"hr={100*sum(row['hr'])/len(row['hr']):.1f}% "
                  f"sft={100*sum(row['sft'])/len(row['sft']):.1f}% "
                  f"rl={100*sum(row['rl'])/len(row['rl']):.1f}%")

    print("\n=== 4. Paired significance tests ===")
    for ds in FILES:
        rl = {s["id"]: s["acc"] for s in data[ds]["rl"]["samples"]}
        for key in ("sft", "hr"):
            other = {s["id"]: s["acc"] for s in data[ds][key]["samples"]}
            b01, b10, p = mcnemar_exact(other, rl)
            lo, hi = bootstrap_ci(other, rl)
            delta = 100 * (sum(rl.values()) - sum(other.values())) / len(rl)
            print(f"{ds:15s} rl-vs-{key:4s} delta={delta:+.2f}pp "
                  f"b01={b01} b10={b10} p={p:.3e} "
                  f"CI=[{100*lo:+.2f}, {100*hi:+.2f}]")

    print("\n=== 5. Tool-composition breakdown on synthetic_test (RL model) ===")
    rl_syn = data["synthetic_test"]["rl"]["samples"]
    chain = [s for s in rl_syn if "zoom_in" in s["tool_names"] and "calculator" in s["tool_names"]]
    zoom_only = [s for s in rl_syn if "zoom_in" in s["tool_names"] and "calculator" not in s["tool_names"]]
    direct = [s for s in rl_syn if not s["tool_names"]]
    for name, group in (("zoom->calc", chain), ("zoom_only", zoom_only), ("no_tool", direct)):
        if group:
            print(f"{name:12s} n={len(group):4d} acc={sum(s['acc'] for s in group)/len(group):.4f}")

    print("\n=== 6. RL training curve ===")
    curve = load(root / "rl_dapo_v3_s42_30step_curve.json")
    steps = curve["steps"]
    print(f"recorded steps={len(steps)} first={steps[0]['step']} last={steps[-1]['step']}")
    gn = [s["actor/grad_norm"] for s in steps]
    ent = [s["actor/entropy"] for s in steps]
    acc = [s["train/filtered_acc"] for s in steps]
    ev = [s["training/filter_groups/evicted_samples"] for s in steps]
    print(f"grad_norm range={min(gn):.4f}-{max(gn):.4f}")
    print(f"entropy first={ent[0]:.4f} last={ent[-1]:.4f} min={min(ent):.4f}")
    print(f"filtered_acc first={acc[0]:.4f} max={max(acc):.4f} last={acc[-1]:.4f}")
    print(f"evicted first={ev[0]:.0f} max={max(ev):.0f} last={ev[-1]:.0f}")
    if len(steps) < 30:
        print(f"[NOTE] curve only records {len(steps)}/30 steps; "
              f"steps {len(steps)+1}..30 metrics were not captured before the run was stopped.")

    print("\n=== 7. SFT early-stop audit ===")
    for fn in ("g1_sft_v3_metrics.json", "g1_sft_highres_direct_v3_metrics.json"):
        m = load(root / fn)
        losses = [x["loss"] for x in m["loss_history"]]
        rolling10 = sum(losses[-10:]) / 10
        print(f"{fn}: opt_steps={m['opt_steps']} early_stopped={m['early_stopped']} "
              f"rolling10={rolling10:.4f} final_loss={m['final_loss']:.4f}")

    print("\n=== 8. Pass@8 pool purification report ===")
    pk = load(root / "passk_filter_report.json")
    print(f"total={pk['total_candidates']} kept={pk['kept_train_rows']} "
          f"keep_rate={pk['keep_rate']:.3f} val_rows={pk['val_rows']}")
    for dom, v in pk["by_domain"].items():
        print(f"  {dom}: total={v['total']} kept={v['kept_mixed']} "
              f"all_right={v['all_right_k']} all_wrong={v['all_wrong_0']}")

    if FAILURES:
        print(f"\n{len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print(" -", f)
        return 1
    print("\nAll hard checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
