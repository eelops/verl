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

"""CPU unit tests for validation dump invariants and paired counterfactual evaluation analysis."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from examples.vistool_trainer.analyze_counterfactual_eval import (
    analyze_2x3_did,
    analyze_single_model,
    exact_mcnemar_pvalue,
    format_markdown_report,
    load_eval_records,
)
from examples.vistool_trainer.analyze_counterfactual_eval import (
    main as analyze_main,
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


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


class TestCounterfactualEvalAnalysisOnCPU(unittest.TestCase):
    """Verify _write_generations length guards and 1x3 / 2x3 paired counterfactual statistics."""

    def test_write_generations_preserves_sample_id_and_rejects_length_mismatch(self):
        """_write_generations must write sample_id and raise ValueError rather than silently drop fields."""
        trainer_base = _import_trainer_base_with_stubs()
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer_base.PPOTrainer._write_generations(
                inputs=["q1", "q2"],
                outputs=["FINAL ANSWER: 10. TERMINATE", "FINAL ANSWER: 20. TERMINATE"],
                gts=["10", "20"],
                scores=[1.0, 1.0],
                reward_extra_infos_dict={
                    "sample_id": ["test:0:id0", "test:1:id1"],
                    "acc": [1.0, 1.0],
                    "random_box_iou": [0.25, None],
                },
                dump_path=tmpdir,
                global_steps=0,
            )
            records = load_eval_records(Path(tmpdir))
            self.assertEqual(set(records.keys()), {"test:0:id0", "test:1:id1"})
            self.assertEqual(records["test:0:id0"]["random_box_iou"], 0.25)
            self.assertIsNone(records["test:1:id1"]["random_box_iou"])

            with self.assertRaises(ValueError):
                trainer_base.PPOTrainer._write_generations(
                    inputs=["q1", "q2"],
                    outputs=["a1", "a2"],
                    gts=["10", "20"],
                    scores=[1.0, 1.0],
                    reward_extra_infos_dict={"sample_id": ["test:0:id0"]},
                    dump_path=tmpdir,
                    global_steps=1,
                )

    def test_load_eval_records_rejects_missing_or_duplicate_sample_id(self):
        """load_eval_records must fail loudly when sample_id is missing or duplicated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "missing.jsonl"
            _write_jsonl(missing_path, [{"acc": 1.0}])
            with self.assertRaises(ValueError):
                load_eval_records(missing_path)

            dup_path = Path(tmpdir) / "dup.jsonl"
            _write_jsonl(dup_path, [{"sample_id": "test:0:a"}, {"sample_id": "test:0:a"}])
            with self.assertRaises(ValueError):
                load_eval_records(dup_path)

    def test_exact_mcnemar_pvalue_matches_analytical_binomial(self):
        """Exact McNemar p-value must match two-sided Binom(n, 0.5) tail probabilities."""
        self.assertEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_pvalue(5, 5), 1.0)
        # n=6, k=0 -> 2 * (1 / 64) = 0.03125
        self.assertAlmostEqual(exact_mcnemar_pvalue(6, 0), 0.03125)
        self.assertAlmostEqual(exact_mcnemar_pvalue(0, 6), 0.03125)
        # n=10, k=1 -> 2 * (1 + 10) / 1024 = 22 / 1024
        self.assertAlmostEqual(exact_mcnemar_pvalue(9, 1), 22.0 / 1024.0)

    def test_2x3_paired_analysis_and_cli_with_shuffled_rows(self):
        """Paired 2x3 analysis must join by sample_id across shuffled dumps and separate strata cleanly."""

        # 4 samples:
        #   s0: focus_chart_region (non-degenerate), model benefits from visual tool (none=1, raw=0, rand=0)
        #   s1: crop_and_zoom (non-degenerate), model benefits from visual tool (none=1, raw=0, rand=0)
        #   s2: crop_and_zoom (degenerate random_box with iou=0.75), model none=1, raw=1, rand=1
        #   s3: direct answer (no tool), model none=1, raw=1, rand=1
        # Base model is unformatted on s0/s1/s2 (strict acc=0, relaxed fallback recovers s0/s2/s3!).
        def _row(
            sid,
            *,
            acc,
            fmt,
            output,
            gts,
            tool_valid=0.0,
            tool_total=0.0,
            degen=0.0,
            iou=None,
            tool_names="",
        ):
            return {
                "sample_id": sid,
                "acc": acc,
                "format_reward": fmt,
                "output": output,
                "gts": gts,
                "tool_valid": tool_valid,
                "tool_total_calls": tool_total,
                "perturbation_degenerate": degen,
                "random_box_iou": iou,
                "tool_names": tool_names,
            }

        model_none = [
            _row(
                "test:0:s0",
                acc=1.0,
                fmt=1.0,
                output="FINAL ANSWER: 16. TERMINATE",
                gts="16",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="focus_chart_region",
            ),
            _row(
                "test:1:s1",
                acc=1.0,
                fmt=1.0,
                output="FINAL ANSWER: 42. TERMINATE",
                gts="42",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="crop_and_zoom",
            ),
            _row(
                "test:2:s2",
                acc=1.0,
                fmt=1.0,
                output="FINAL ANSWER: 5. TERMINATE",
                gts="5",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="crop_and_zoom",
            ),
            _row("test:3:s3", acc=1.0, fmt=1.0, output="FINAL ANSWER: Yes. TERMINATE", gts="Yes"),
        ]
        # Deliberately shuffle row order in perturbed dumps to verify sample_id pairing!
        model_raw = [
            _row("test:3:s3", acc=1.0, fmt=1.0, output="FINAL ANSWER: Yes. TERMINATE", gts="Yes"),
            _row(
                "test:2:s2",
                acc=1.0,
                fmt=1.0,
                output="FINAL ANSWER: 5. TERMINATE",
                gts="5",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="crop_and_zoom",
            ),
            _row(
                "test:0:s0",
                acc=0.0,
                fmt=1.0,
                output="FINAL ANSWER: 99. TERMINATE",
                gts="16",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="focus_chart_region",
            ),
            _row(
                "test:1:s1",
                acc=0.0,
                fmt=1.0,
                output="FINAL ANSWER: 99. TERMINATE",
                gts="42",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="crop_and_zoom",
            ),
        ]
        model_rand = [
            _row(
                "test:1:s1",
                acc=0.0,
                fmt=1.0,
                output="FINAL ANSWER: 99. TERMINATE",
                gts="42",
                tool_valid=1.0,
                tool_total=1.0,
                degen=0.0,
                iou=0.05,
                tool_names="crop_and_zoom",
            ),
            _row("test:3:s3", acc=1.0, fmt=1.0, output="FINAL ANSWER: Yes. TERMINATE", gts="Yes"),
            _row(
                "test:2:s2",
                acc=1.0,
                fmt=1.0,
                output="FINAL ANSWER: 5. TERMINATE",
                gts="5",
                tool_valid=1.0,
                tool_total=1.0,
                degen=1.0,
                iou=0.75,
                tool_names="crop_and_zoom",
            ),
            _row(
                "test:0:s0",
                acc=0.0,
                fmt=1.0,
                output="FINAL ANSWER: 99. TERMINATE",
                gts="16",
                tool_valid=1.0,
                tool_total=1.0,
                degen=0.0,
                iou=0.0,
                tool_names="focus_chart_region",
            ),
        ]

        base_none = [
            _row(
                "test:0:s0",
                acc=0.0,
                fmt=0.0,
                output="The answer is 16.",
                gts="16",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="focus_chart_region",
            ),
            _row(
                "test:1:s1",
                acc=0.0,
                fmt=0.0,
                output="The answer is 99.",
                gts="42",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="crop_and_zoom",
            ),
            _row(
                "test:2:s2",
                acc=0.0,
                fmt=0.0,
                output="5",
                gts="5",
                tool_valid=1.0,
                tool_total=1.0,
                tool_names="crop_and_zoom",
            ),
            _row("test:3:s3", acc=1.0, fmt=1.0, output="FINAL ANSWER: Yes. TERMINATE", gts="Yes"),
        ]
        base_raw = list(reversed(base_none))
        base_rand = [
            _row(
                "test:0:s0",
                acc=0.0,
                fmt=0.0,
                output="The answer is 16.",
                gts="16",
                tool_valid=1.0,
                tool_total=1.0,
                degen=0.0,
                iou=0.0,
                tool_names="focus_chart_region",
            ),
            _row(
                "test:1:s1",
                acc=0.0,
                fmt=0.0,
                output="The answer is 99.",
                gts="42",
                tool_valid=1.0,
                tool_total=1.0,
                degen=0.0,
                iou=0.1,
                tool_names="crop_and_zoom",
            ),
            _row(
                "test:2:s2",
                acc=0.0,
                fmt=0.0,
                output="5",
                gts="5",
                tool_valid=1.0,
                tool_total=1.0,
                degen=1.0,
                iou=0.8,
                tool_names="crop_and_zoom",
            ),
            _row("test:3:s3", acc=1.0, fmt=1.0, output="FINAL ANSWER: Yes. TERMINATE", gts="Yes"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for name, rows in (
                ("g4_step5_none", model_none),
                ("g4_step5_raw_copy", model_raw),
                ("g4_step5_random_box", model_rand),
                ("base_none", base_none),
                ("base_raw_copy", base_raw),
                ("base_random_box", base_rand),
            ):
                _write_jsonl(root / name / "0.jsonl", rows)

            model_rec = {m: load_eval_records(root / f"g4_step5_{m}") for m in ("none", "raw_copy", "random_box")}
            base_rec = {m: load_eval_records(root / f"base_{m}") for m in ("none", "raw_copy", "random_box")}

            m_res = analyze_single_model(model_rec, n_bootstrap=500, seed=0)
            b_res = analyze_single_model(base_rec, n_bootstrap=500, seed=0)
            did_res = analyze_2x3_did(base_rec, model_rec, n_bootstrap=500, seed=0)

            # Base strict acc = 0.25 (only s3 formatted), but offline relaxed fallback recovers s0/s2/s3 = 0.75!
            self.assertAlmostEqual(b_res["conditions"]["none"]["acc"], 0.25)
            self.assertAlmostEqual(b_res["conditions"]["none"]["acc_relaxed_fallback"], 0.75)

            # Model all delta_grounding = 0.5 (2 of 4 drop); tool_valid = 2/3; non_degenerate excludes s2 -> 2/2 = 1.0!
            self.assertAlmostEqual(m_res["paired_vs_none"]["random_box"]["all"]["acc"]["delta"], 0.5)
            self.assertAlmostEqual(m_res["paired_vs_none"]["random_box"]["tool_valid"]["acc"]["delta"], 2.0 / 3.0)
            non_degen = m_res["paired_vs_none"]["random_box"]["tool_valid_non_degenerate"]["acc"]
            self.assertEqual(non_degen["n"], 2)
            self.assertAlmostEqual(non_degen["delta"], 1.0)
            self.assertEqual((non_degen["n10"], non_degen["n01"]), (2, 0))
            self.assertEqual(m_res["conditions"]["random_box"]["degenerate_count"], 1)
            self.assertEqual(m_res["turn1_parity"]["random_box"]["tool_names_agreement"], 1.0)

            # 2x3 DiD on all: Model delta=0.5, Base delta=0.0 -> DiD=0.5; on non-degenerate tool_valid -> DiD=1.0!
            self.assertAlmostEqual(did_res["comparisons"]["raw_copy"]["all"]["acc"]["did"], 0.5)
            self.assertAlmostEqual(
                did_res["comparisons"]["random_box"]["both_tool_valid_non_degenerate"]["acc"]["did"], 1.0
            )

            report = format_markdown_report(
                model_name="g4_step5",
                model_analysis=m_res,
                base_name="base",
                base_analysis=b_res,
                did_analysis=did_res,
            )
            self.assertIn("2x3 Difference-in-Differences", report)
            self.assertIn("tool_valid_non_degenerate", report)

            out_json = root / "summary.json"
            rc = analyze_main(
                [
                    "--eval-root",
                    str(root),
                    "--model-prefix",
                    "g4_step5",
                    "--base-prefix",
                    "base",
                    "--n-bootstrap",
                    "200",
                    "--output-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["did_2x3"]["n_paired"], 4)


if __name__ == "__main__":
    unittest.main()
