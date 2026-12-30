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

"""End-to-end automated Colab runner for VisTool-RL v3 (A100 / G4 / L4).

Upgrades over v2 (``run_colab_v2_pipeline.py``):
1. Harvests verified rejection-sampled ``chartqa:zoom_calc`` and ``chartqa:calc``
   SFT trajectories from ChartQA ``train`` (zero ``dev``/``test`` leakage).
2. Retrains Stage 1 SFT v3 (``g1_sft_v3``) with ChartQA direct share reduced to
   ~21%, balanced 50/50 ChartQA vs Synthetic, gentler LR (``9e-5``), and early
   stopping around rolling loss ``0.20`` to preserve RL exploration entropy.
3. Trains a matched **SFT High-Res Direct** upper-bound baseline
   (``g1_sft_highres_direct_v3``) on the exact same source QA pairs, full
   original high-res images, zero tools, and identical LoRA/LR/step budget.
4. Purifies the RL training pool offline via ``Pass@8`` using ``g1_sft_v3``
   (strictly retaining ``0 < pass@8 < 1`` informative hard cases).
5. Unlocks Stage 2 RL v3 effective update scale: LoRA ``lr=6e-5`` (configurable),
   ``ROLLOUT_N=8``, ``TRAIN_BATCH_SIZE=16``, ``80-120`` steps, intermediate
   checkpoint merges, full response/tool-call/bbox audit logging, and clean
   schema- & prompt-scrubbed counterfactual ablations.

Note on the archived run (see ``results/v3/RESULTS_V3.md``): the checkpoint
reported there was produced with ``--rl-steps 30`` and with the
``rl_mrdapo_v3`` stage omitted (i.e. stages up to ``rl_dapo_v3`` only).  The
defaults below (``--rl-steps 80`` and an ``rl_mrdapo_v3`` stage in the default
stage list) are intentionally kept for a future full-length / MR.DAPO run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_HINT = Path(__file__).resolve().parents[2]
if str(_REPO_HINT) not in sys.path:
    sys.path.insert(0, str(_REPO_HINT))

from examples.vistool_trainer.run_colab_v2_pipeline import (
    MODEL_DIR,
    RAW_DATA_DIR,
    REPO_DIR,
    SYN_DATA_DIR,
    ZOOM_DATA_DIR,
    _has_complete_hf_weights,
    _hydra_quote,
    _merge_fsdp_to_hf,
    _run,
    detect_gpu_tier,
    stage_data,
    stage_download,
    stage_setup,
    stage_test,
)

OUT_ROOT_V3 = Path("/content/vistool_v3_outputs")
DRIVE_FOLDER_V3 = "vistool_rl_v3"
DRIVE_ROOT_V3 = Path("/content/drive/MyDrive") / DRIVE_FOLDER_V3
DRIVE_TOKEN_PATH = Path("/content/.gdrive_token.json")
CHARTQA_CALC_SFT_JSONL = Path("/content/data/chartqa_v3_calc_sft.jsonl")
PURIFIED_DATA_DIR = Path("/content/data/mix_v3_purified")


def _backup_v3(src: Path, rel_name: str) -> None:
    if DRIVE_TOKEN_PATH.is_file():
        drive_dest = f"{DRIVE_FOLDER_V3}/{rel_name.lstrip('/')}"
        try:
            _run(
                [
                    sys.executable,
                    str(REPO_DIR / "examples/vistool_trainer/upload_to_gdrive.py"),
                    "--token-path",
                    str(DRIVE_TOKEN_PATH),
                    "--upload",
                    str(src),
                    "--drive-path",
                    drive_dest,
                ],
                cwd=REPO_DIR,
            )
            return
        except Exception as exc:
            print(f"[Drive API v3] Warning: upload failed for {src}: {exc}", flush=True)

    if Path("/content/drive/MyDrive").is_dir():
        dst = DRIVE_ROOT_V3 / rel_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        elif src.is_file():
            shutil.copy2(src, dst)
        print(f"[Drive v3] Synced {src} -> {dst}", flush=True)


def _restore_v3(dst: Path, rel_name: str, *, is_hf_dir: bool = True, is_fsdp_dir: bool = False) -> bool:
    if is_hf_dir:
        if _has_complete_hf_weights(dst):
            return True
    elif is_fsdp_dir:
        if (dst / "latest_checkpointed_iteration.txt").is_file():
            return True
    elif dst.is_file():
        return True

    mounted_src = DRIVE_ROOT_V3 / rel_name
    if is_hf_dir and _has_complete_hf_weights(mounted_src):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(mounted_src, dst)
        return True
    if is_fsdp_dir and (mounted_src / "latest_checkpointed_iteration.txt").is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(mounted_src, dst)
        return True
    if not is_hf_dir and not is_fsdp_dir and mounted_src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mounted_src, dst)
        return True

    if DRIVE_TOKEN_PATH.is_file():
        drive_src = f"{DRIVE_FOLDER_V3}/{rel_name.lstrip('/')}"
        try:
            _run(
                [
                    sys.executable,
                    str(REPO_DIR / "examples/vistool_trainer/upload_to_gdrive.py"),
                    "--token-path",
                    str(DRIVE_TOKEN_PATH),
                    "--download",
                    drive_src,
                    "--local-dest",
                    str(dst),
                ],
                cwd=REPO_DIR,
            )
            if is_hf_dir:
                if _has_complete_hf_weights(dst) and (dst / "_UPLOAD_COMPLETE.json").is_file():
                    return True
                shutil.rmtree(dst, ignore_errors=True)
                return False
            if is_fsdp_dir:
                if (dst / "latest_checkpointed_iteration.txt").is_file() and (dst / "_UPLOAD_COMPLETE.json").is_file():
                    return True
                shutil.rmtree(dst, ignore_errors=True)
                return False
            return dst.is_file()
        except Exception as exc:
            print(f"[Drive API v3] Restore skipped for {drive_src}: {exc}", flush=True)
    return False


def stage_chartqa_calc_sft() -> None:
    if _restore_v3(CHARTQA_CALC_SFT_JSONL, "data/chartqa_v3_calc_sft.jsonl", is_hf_dir=False):
        print(f"[ChartQA Calc SFT] Reusing {CHARTQA_CALC_SFT_JSONL}", flush=True)
        return
    tier, _ = detect_gpu_tier()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    extra = ["--enforce-eager"] if tier == "L4_24G" else []
    _run(
        [
            sys.executable,
            str(REPO_DIR / "examples/vistool_trainer/build_chartqa_calc_sft.py"),
            "--model-path",
            str(MODEL_DIR),
            "--chartqa-train-parquet",
            str(ZOOM_DATA_DIR / "train.parquet"),
            "--output-jsonl",
            str(CHARTQA_CALC_SFT_JSONL),
            "--max-candidates",
            "1400",
            "--target-zoom-calc",
            "260",
            "--target-calc",
            "120",
            *extra,
        ],
        cwd=REPO_DIR,
        env=env,
    )
    _backup_v3(CHARTQA_CALC_SFT_JSONL, "data/chartqa_v3_calc_sft.jsonl")


def stage_sft_v3(*, direct_highres: bool = False, lr: float = 9e-5, early_stop_loss: float = 0.20, min_steps: int = 80) -> None:
    OUT_ROOT_V3.mkdir(parents=True, exist_ok=True)
    name = "g1_sft_highres_direct_v3" if direct_highres else "g1_sft_v3"
    out_dir = OUT_ROOT_V3 / name
    metrics_json = OUT_ROOT_V3 / f"{name}_metrics.json"
    if _restore_v3(out_dir, f"checkpoints/{name}", is_hf_dir=True):
        _restore_v3(metrics_json, f"results/{metrics_json.name}", is_hf_dir=False)
        print(f"[SFT v3] Reusing complete checkpoint at {out_dir}", flush=True)
        return

    _restore_v3(CHARTQA_CALC_SFT_JSONL, "data/chartqa_v3_calc_sft.jsonl", is_hf_dir=False)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Match exact step count of g1_sft_v3 when training g1_sft_highres_direct_v3 for apples-to-apples budget.
    matched_max_steps = 0
    sft_v3_metrics = OUT_ROOT_V3 / "g1_sft_v3_metrics.json"
    if direct_highres and sft_v3_metrics.is_file():
        try:
            matched_max_steps = int(json.loads(sft_v3_metrics.read_text(encoding="utf-8")).get("opt_steps", 0))
            print(f"[SFT High-Res Direct] Matching g1_sft_v3 budget: max_steps={matched_max_steps}", flush=True)
        except Exception:
            matched_max_steps = 0

    cmd = [
        sys.executable,
        str(REPO_DIR / "examples/vistool_trainer/train_sft_v2.py"),
        "--model-path",
        str(MODEL_DIR),
        "--output-dir",
        str(out_dir),
        "--synthetic-sft-jsonl",
        str(SYN_DATA_DIR / "sft_trajectories.jsonl"),
        "--chartqa-train-parquet",
        str(ZOOM_DATA_DIR / "train.parquet"),
        "--chartqa-calc-sft-jsonl",
        str(CHARTQA_CALC_SFT_JSONL),
        "--tool-config-path",
        str(REPO_DIR / "examples/vistool_trainer/configs/chart_v2_tools.yaml"),
        "--chat-template-path",
        str(REPO_DIR / "examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"),
        "--max-synthetic",
        "650",
        "--max-chartqa-direct",
        "140",
        "--max-chartqa-zoom",
        "260",
        "--max-chartqa-zoom-calc",
        "180",
        "--max-chartqa-calc",
        "70",
        "--thumb-scale",
        "0.35",
        "--epochs",
        "1",
        "--grad-accum",
        "8",
        "--lr",
        str(lr),
        "--max-steps",
        str(matched_max_steps),
        "--metrics-json",
        str(metrics_json),
    ]
    if direct_highres:
        cmd.append("--direct-highres")
    else:
        cmd.extend(["--early-stop-loss", str(early_stop_loss), "--early-stop-window", "10", "--min-steps", str(min_steps)])

    _run(cmd, cwd=REPO_DIR, env=env)
    _backup_v3(out_dir, f"checkpoints/{name}")
    _backup_v3(metrics_json, f"results/{metrics_json.name}")


def stage_eval_sft_gate(*, max_samples: int = 500) -> None:
    """Evaluate g1_sft_v3 & g1_sft_highres_direct_v3 on chartqa_dev (tool-rate gate) + frozen tests."""
    tier, _ = detect_gpu_tier()
    eval_dir = OUT_ROOT_V3 / "benchmark_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    extra = ["--max-model-len", "4608", "--enforce-eager"] if tier == "L4_24G" else []

    jobs = [
        ("g1_sft_v3_agent_chartqa_dev", OUT_ROOT_V3 / "g1_sft_v3", ZOOM_DATA_DIR / "dev.parquet", "agent", 400),
        ("g1_sft_v3_agent_chartqa_test", OUT_ROOT_V3 / "g1_sft_v3", ZOOM_DATA_DIR / "test.parquet", "agent", max_samples),
        ("g1_sft_v3_agent_synthetic_test", OUT_ROOT_V3 / "g1_sft_v3", SYN_DATA_DIR / "test.parquet", "agent", max_samples),
        (
            "g1_sft_highres_direct_v3_chartqa_test",
            OUT_ROOT_V3 / "g1_sft_highres_direct_v3",
            ZOOM_DATA_DIR / "test.parquet",
            "high_res_direct",
            max_samples,
        ),
        (
            "g1_sft_highres_direct_v3_synthetic_test",
            OUT_ROOT_V3 / "g1_sft_highres_direct_v3",
            SYN_DATA_DIR / "test.parquet",
            "high_res_direct",
            max_samples,
        ),
    ]
    for label, mpath, dpath, mode, n in jobs:
        if not _restore_v3(mpath, f"checkpoints/{mpath.name}", is_hf_dir=True):
            print(f"[Gate Eval] Missing checkpoint {mpath}, skipping {label}")
            continue
        out_json = eval_dir / f"{label}.json"
        if not out_json.is_file():
            _run(
                [
                    sys.executable,
                    str(REPO_DIR / "examples/vistool_trainer/eval_v2_benchmark.py"),
                    "--model-path",
                    str(mpath),
                    "--data-path",
                    str(dpath),
                    "--mode",
                    mode,
                    "--max-samples",
                    str(n),
                    "--label",
                    label,
                    "--output-json",
                    str(out_json),
                    *extra,
                ],
                cwd=REPO_DIR,
                env=env,
            )
            _backup_v3(out_json, f"results/benchmark_eval/{out_json.name}")
        s = json.loads(out_json.read_text(encoding="utf-8"))["summary"]
        print(
            f"[Gate Eval] {label:40s} | acc={s['acc']*100:5.2f}% fmt={s['format_ok']*100:5.1f}% "
            f"| tool={s['tool_valid_traj_rate']*100:5.1f}% zoom={s['zoom_use_rate']*100:5.1f}% "
            f"calc={s['calc_use_rate']*100:5.1f}% chain={s['zoom_to_calc_chain_rate']*100:5.1f}% "
            f"| vtok={s['avg_visual_tokens']:6.1f}",
            flush=True,
        )


def stage_filter_passk(*, pass_k: int = 8) -> None:
    if (PURIFIED_DATA_DIR / "train.parquet").is_file() and (PURIFIED_DATA_DIR / "passk_filter_report.json").is_file():
        print(f"[Pass@{pass_k}] Reusing existing purified dataset at {PURIFIED_DATA_DIR}", flush=True)
        return
    if _restore_v3(PURIFIED_DATA_DIR / "train.parquet", "data/mix_v3_purified/train.parquet", is_hf_dir=False) and _restore_v3(
        PURIFIED_DATA_DIR / "val.parquet", "data/mix_v3_purified/val.parquet", is_hf_dir=False
    ):
        _restore_v3(PURIFIED_DATA_DIR / "passk_filter_report.json", "results/passk_filter_report.json", is_hf_dir=False)
        print(f"[Pass@{pass_k}] Restored purified dataset from Drive -> {PURIFIED_DATA_DIR}", flush=True)
        return

    tier, _ = detect_gpu_tier()
    g1_dir = OUT_ROOT_V3 / "g1_sft_v3"
    assert _restore_v3(g1_dir, "checkpoints/g1_sft_v3", is_hf_dir=True), f"Missing {g1_dir}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    extra = ["--max-model-len", "4608", "--enforce-eager"] if tier == "L4_24G" else []
    _run(
        [
            sys.executable,
            str(REPO_DIR / "examples/vistool_trainer/filter_rl_pool_passk.py"),
            "--model-path",
            str(g1_dir),
            "--chartqa-train-parquet",
            str(ZOOM_DATA_DIR / "train.parquet"),
            "--synthetic-train-parquet",
            str(SYN_DATA_DIR / "train.parquet"),
            "--chartqa-dev-parquet",
            str(ZOOM_DATA_DIR / "dev.parquet"),
            "--synthetic-dev-parquet",
            str(SYN_DATA_DIR / "dev.parquet"),
            "--output-dir",
            str(PURIFIED_DATA_DIR),
            "--max-chartqa-candidates",
            "1600",
            "--max-synthetic-candidates",
            "1000",
            "--pass-k",
            str(pass_k),
            "--temperature",
            "0.8",
            *extra,
        ],
        cwd=REPO_DIR,
        env=env,
    )
    _backup_v3(PURIFIED_DATA_DIR / "train.parquet", "data/mix_v3_purified/train.parquet")
    _backup_v3(PURIFIED_DATA_DIR / "val.parquet", "data/mix_v3_purified/val.parquet")
    _backup_v3(PURIFIED_DATA_DIR / "passk_filter_report.json", "results/passk_filter_report.json")


def stage_rl_v3(
    *,
    algo_mode: str,
    exp_tag: str,
    merge_hf_name: str,
    steps: int = 80,
    save_freq: int = 20,
    actor_lr: float = 1e-4,
    rollout_n: int = 8,
    train_batch_size: int = 16,
    seed: int = 42,
) -> None:
    if _restore_v3(OUT_ROOT_V3 / merge_hf_name, f"checkpoints/{merge_hf_name}", is_hf_dir=True):
        print(f"[RL v3] Reusing complete checkpoint at {OUT_ROOT_V3 / merge_hf_name}; skipping {exp_tag}.", flush=True)
        return

    tier, has_flash_attn = detect_gpu_tier()
    init_model_dir = OUT_ROOT_V3 / "g1_sft_v3"
    assert _restore_v3(init_model_dir, "checkpoints/g1_sft_v3", is_hf_dir=True), f"Missing {init_model_dir}"
    if not (PURIFIED_DATA_DIR / "train.parquet").is_file():
        assert _restore_v3(PURIFIED_DATA_DIR / "train.parquet", "data/mix_v3_purified/train.parquet", is_hf_dir=False)
        assert _restore_v3(PURIFIED_DATA_DIR / "val.parquet", "data/mix_v3_purified/val.parquet", is_hf_dir=False)

    tier_cfg = {
        "HIGH_VRAM_80G_PLUS": dict(
            MAX_MODEL_LEN=6144,
            MAX_NUM_SEQS=128,
            MAX_NUM_BATCHED_TOKENS=8192,
            ENFORCE_EAGER="False",
            ROLLOUT_GPU_MEM_UTIL=0.55,
            PARAM_OFFLOAD="False",
            OPTIM_OFFLOAD="True",
            AGENT_NUM_WORKERS=6,
            REWARD_NUM_WORKERS=4,
            TQ_NUM_STORAGE_UNITS=4,
            DATALOADER_NUM_WORKERS=4,
            LOG_PROB_MICRO_BSZ=4,
            RAY_OBJ_STORE_BYTES=12884901888,
        ),
        "A100_40G": dict(
            MAX_MODEL_LEN=5120,
            MAX_NUM_SEQS=64,
            MAX_NUM_BATCHED_TOKENS=6144,
            ENFORCE_EAGER="False",
            ROLLOUT_GPU_MEM_UTIL=0.58,
            PARAM_OFFLOAD="True",
            OPTIM_OFFLOAD="True",
            AGENT_NUM_WORKERS=4,
            REWARD_NUM_WORKERS=4,
            TQ_NUM_STORAGE_UNITS=4,
            DATALOADER_NUM_WORKERS=4,
            LOG_PROB_MICRO_BSZ=2,
            RAY_OBJ_STORE_BYTES=8589934592,
        ),
        "L4_24G": dict(
            MAX_MODEL_LEN=4096,
            MAX_NUM_SEQS=64,
            MAX_NUM_BATCHED_TOKENS=6144,
            ENFORCE_EAGER="True",
            ROLLOUT_GPU_MEM_UTIL=0.62,
            PARAM_OFFLOAD="True",
            OPTIM_OFFLOAD="True",
            AGENT_NUM_WORKERS=2,
            REWARD_NUM_WORKERS=2,
            TQ_NUM_STORAGE_UNITS=2,
            DATALOADER_NUM_WORKERS=2,
            LOG_PROB_MICRO_BSZ=2,
            RAY_OBJ_STORE_BYTES=4294967296,
        ),
    }[tier]

    tool_cfg = REPO_DIR / "examples/vistool_trainer/configs/chart_v2_tools.yaml"
    chat_tpl = REPO_DIR / "examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"
    use_rm_pad = "True" if has_flash_attn else "False"
    ckpt_dir = OUT_ROOT_V3 / f"ckpt_{exp_tag}"
    if not (ckpt_dir / "latest_checkpointed_iteration.txt").is_file():
        _restore_v3(ckpt_dir, f"fsdp_ckpts/{exp_tag}", is_hf_dir=False, is_fsdp_dir=True)

    env = os.environ.copy()
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.update(
        {
            "VERL_USE_UV": "0",
            "WANDB_MODE": "disabled",
            "ALGO_MODE": algo_mode,
            "MODEL_PATH": str(init_model_dir),
            "DATA_DIR": str(PURIFIED_DATA_DIR),
            "TOOL_CONFIG_PATH": str(tool_cfg),
            "NGPUS_PER_NODE": "1",
            "NNODES": "1",
            "FREEZE_VISION_TOWER": "True",
            "TRAIN_BATCH_SIZE": str(train_batch_size),
            "PPO_MINI_BATCH_SIZE": str(max(4, train_batch_size // 2)),
            "ROLLOUT_N": str(rollout_n),
            "ACTOR_LR": str(actor_lr),
            "MAX_PROMPT_LENGTH": "1536",
            "MAX_RESPONSE_LENGTH": "2560",
            "MAX_ASSISTANT_TURNS": "3",
            "OVERLONG_BUFFER_LEN": "512",
            "PPO_MAX_TOKEN_LEN_PER_GPU": "4096",
            "ROLLOUT_GPU_MEM_UTIL": str(tier_cfg["ROLLOUT_GPU_MEM_UTIL"]),
            "TOTAL_EPOCHS": "20",
            "SAVE_FREQ": str(save_freq),
            "TEST_FREQ": "-1",
            "EXPERIMENT_NAME": f"colab_{exp_tag}",
        }
    )

    overrides = [
        f"data.seed={seed}",
        f"actor_rollout_ref.rollout.seed={seed}",
        f"actor_rollout_ref.model.use_remove_padding={use_rm_pad}",
        f"actor_rollout_ref.model.use_fused_kernels={use_rm_pad}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={tier_cfg['PARAM_OFFLOAD']}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={tier_cfg['OPTIM_OFFLOAD']}",
        "actor_rollout_ref.actor.fsdp_config.offload_policy=False",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16",
        "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
        f"actor_rollout_ref.rollout.max_model_len={tier_cfg['MAX_MODEL_LEN']}",
        f"actor_rollout_ref.rollout.max_num_seqs={tier_cfg['MAX_NUM_SEQS']}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={tier_cfg['MAX_NUM_BATCHED_TOKENS']}",
        f"actor_rollout_ref.rollout.enforce_eager={tier_cfg['ENFORCE_EAGER']}",
        f"actor_rollout_ref.rollout.agent.num_workers={tier_cfg['AGENT_NUM_WORKERS']}",
        f"reward.num_workers={tier_cfg['REWARD_NUM_WORKERS']}",
        f"transfer_queue.backend.SimpleStorage.num_data_storage_units={tier_cfg['TQ_NUM_STORAGE_UNITS']}",
        f"data.dataloader_num_workers={tier_cfg['DATALOADER_NUM_WORKERS']}",
        "data.filter_overlong_prompts_workers=8",
        f"trainer.total_training_steps={steps}",
        "trainer.val_before_train=False",
        "trainer.resume_mode=auto",
        'trainer.logger=["console"]',
        f"trainer.default_local_dir={ckpt_dir}",
        "actor_rollout_ref.model.custom_chat_template=" + _hydra_quote(chat_tpl.read_text(encoding="utf-8")),
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_attn_backend=TORCH_SDPA",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN",
        "actor_rollout_ref.model.lora_rank=32",
        "actor_rollout_ref.model.lora_alpha=64",
        "actor_rollout_ref.model.target_modules=all-linear",
        "actor_rollout_ref.model.exclude_modules=" + _hydra_quote(".*visual.*"),
        "actor_rollout_ref.model.lora.enable_tower_connector_lora=False",
        "actor_rollout_ref.rollout.load_format=safetensors",
        "actor_rollout_ref.rollout.layered_summon=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=False",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={tier_cfg['LOG_PROB_MICRO_BSZ']}",
        f"+ray_kwargs.ray_init.object_store_memory={int(tier_cfg['RAY_OBJ_STORE_BYTES'])}",
    ]
    if not has_flash_attn:
        overrides.append("+actor_rollout_ref.model.override_config.attn_implementation=sdpa")

    _run(["bash", str(REPO_DIR / "examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh"), *overrides], cwd=REPO_DIR, env=env)

    # Merge optional midpoint checkpoint (step 40) + final checkpoint for learning-curve comparison.
    mid_step = steps // 2
    if mid_step > 0 and mid_step != steps and (ckpt_dir / f"global_step_{mid_step}" / "actor").is_dir():
        mid_hf = OUT_ROOT_V3 / f"{merge_hf_name}_step{mid_step}"
        _merge_fsdp_to_hf(ckpt_dir, mid_step, mid_hf, init_model_dir=init_model_dir)
        _backup_v3(mid_hf, f"checkpoints/{mid_hf.name}")

    hf_out = OUT_ROOT_V3 / merge_hf_name
    _merge_fsdp_to_hf(ckpt_dir, steps, hf_out, init_model_dir=init_model_dir)
    _backup_v3(hf_out, f"checkpoints/{merge_hf_name}")


def stage_eval_all_v3(*, max_samples: int = 500, mid_step: int = 40) -> None:
    tier, _ = detect_gpu_tier()
    eval_dir = OUT_ROOT_V3 / "benchmark_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    extra = ["--max-model-len", "4608", "--enforce-eager"] if tier == "L4_24G" else []

    datasets_cfg = [
        ("chartqa_test", ZOOM_DATA_DIR / "test.parquet"),
        ("synthetic_test", SYN_DATA_DIR / "test.parquet"),
    ]
    agent_models = [
        ("g1_sft_v3", OUT_ROOT_V3 / "g1_sft_v3"),
        (f"g2_sft_dapo_v3_step{mid_step}", OUT_ROOT_V3 / f"g2_sft_dapo_v3_step{mid_step}"),
        ("g2_sft_dapo_v3", OUT_ROOT_V3 / "g2_sft_dapo_v3"),
        (f"g3_sft_mrdapo_v3_step{mid_step}", OUT_ROOT_V3 / f"g3_sft_mrdapo_v3_step{mid_step}"),
        ("g3_sft_mrdapo_v3", OUT_ROOT_V3 / "g3_sft_mrdapo_v3"),
    ]
    for _, mpath in agent_models:
        _restore_v3(mpath, f"checkpoints/{mpath.name}", is_hf_dir=True)
    hi_sft = OUT_ROOT_V3 / "g1_sft_highres_direct_v3"
    _restore_v3(hi_sft, "checkpoints/g1_sft_highres_direct_v3", is_hf_dir=True)

    all_summaries: list[dict] = []

    def _run_one(label: str, mpath: Path, dpath: Path, mode: str, disabled: list[str] | None = None) -> None:
        if not _has_complete_hf_weights(mpath):
            print(f"[Eval v3] Skipping missing checkpoint {label}: {mpath}", flush=True)
            return
        out_json = eval_dir / f"{label}.json"
        if not out_json.is_file():
            cmd = [
                sys.executable,
                str(REPO_DIR / "examples/vistool_trainer/eval_v2_benchmark.py"),
                "--model-path",
                str(mpath),
                "--data-path",
                str(dpath),
                "--mode",
                mode,
                "--max-samples",
                str(max_samples),
                "--label",
                label,
                "--output-json",
                str(out_json),
                *extra,
            ]
            if disabled:
                cmd.extend(["--disable-tools", *disabled])
            _run(cmd, cwd=REPO_DIR, env=env)
            _backup_v3(out_json, f"results/benchmark_eval/{out_json.name}")
        all_summaries.append(json.loads(out_json.read_text(encoding="utf-8"))["summary"])

    for ds_name, ds_path in datasets_cfg:
        if not ds_path.is_file():
            continue
        # Fair High-Res Direct yardstick (matched SFT, no tools, full high-res original images)
        _run_one(f"g1_sft_highres_direct_v3_{ds_name}", hi_sft, ds_path, "high_res_direct")
        for tag, mpath in agent_models:
            _run_one(f"{tag}_agent_{ds_name}", mpath, ds_path, "agent")

        # Clean schema- & prompt-scrubbed counterfactual ablations on final G3 MR.DAPO v3
        g3_dir = OUT_ROOT_V3 / "g3_sft_mrdapo_v3"
        _run_one(f"g3_v3_clean_no_zoom_{ds_name}", g3_dir, ds_path, "agent", ["zoom_in"])
        _run_one(f"g3_v3_clean_no_calc_{ds_name}", g3_dir, ds_path, "agent", ["calculator"])
        _run_one(f"g3_v3_clean_no_tools_{ds_name}", g3_dir, ds_path, "agent", ["zoom_in", "calculator"])

    summary_path = eval_dir / "all_eval_summaries_v3.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    _backup_v3(summary_path, "results/all_eval_summaries_v3.json")
    print(f"\n[Eval All v3] Saved consolidated summary ({len(all_summaries)} runs) -> {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Colab runner for VisTool-RL v3.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=[
            "setup",
            "test",
            "download",
            "data",
            "chartqa_calc_sft",
            "sft_v3",
            "sft_highres_direct",
            "eval_sft_gate",
            "filter_passk",
            "rl_dapo_v3",
            "rl_mrdapo_v3",
            "eval_all_v3",
        ],
        choices=[
            "setup",
            "test",
            "download",
            "data",
            "chartqa_calc_sft",
            "sft_v3",
            "sft_highres_direct",
            "eval_sft_gate",
            "filter_passk",
            "rl_dapo_v3",
            "rl_mrdapo_v3",
            "eval_all_v3",
        ],
    )
    parser.add_argument("--sft-lr", type=float, default=9e-5)
    parser.add_argument("--sft-early-stop-loss", type=float, default=0.20)
    parser.add_argument("--sft-min-steps", type=int, default=80)
    parser.add_argument("--pass-k", type=int, default=8)
    parser.add_argument("--rl-steps", type=int, default=80)
    parser.add_argument("--rl-save-freq", type=int, default=10)
    parser.add_argument("--rl-lr", type=float, default=1e-4)
    parser.add_argument("--rl-rollout-n", type=int, default=8)
    parser.add_argument("--rl-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-samples", type=int, default=500)
    args = parser.parse_args()

    for stage in args.stages:
        print(f"\n==================== STAGE V3: {stage} ====================", flush=True)
        if stage == "setup":
            stage_setup()
        elif stage == "test":
            stage_test()
        elif stage == "download":
            stage_download()
        elif stage == "data":
            stage_data(include_calc=False)
        elif stage == "chartqa_calc_sft":
            stage_chartqa_calc_sft()
        elif stage == "sft_v3":
            stage_sft_v3(
                direct_highres=False,
                lr=args.sft_lr,
                early_stop_loss=args.sft_early_stop_loss,
                min_steps=args.sft_min_steps,
            )
        elif stage == "sft_highres_direct":
            stage_sft_v3(direct_highres=True, lr=args.sft_lr)
        elif stage == "eval_sft_gate":
            stage_eval_sft_gate(max_samples=args.eval_samples)
        elif stage == "filter_passk":
            stage_filter_passk(pass_k=args.pass_k)
        elif stage == "rl_dapo_v3":
            stage_rl_v3(
                algo_mode="g2_vistool_dapo",
                exp_tag=f"g2_sft_dapo_v3_s{args.seed}",
                merge_hf_name="g2_sft_dapo_v3" if args.seed == 42 else f"g2_sft_dapo_v3_s{args.seed}",
                steps=args.rl_steps,
                save_freq=args.rl_save_freq,
                actor_lr=args.rl_lr,
                rollout_n=args.rl_rollout_n,
                train_batch_size=args.rl_batch_size,
                seed=args.seed,
            )
        elif stage == "rl_mrdapo_v3":
            stage_rl_v3(
                algo_mode="g4_vistool_mr_dapo",
                exp_tag=f"g3_sft_mrdapo_v3_s{args.seed}",
                merge_hf_name="g3_sft_mrdapo_v3" if args.seed == 42 else f"g3_sft_mrdapo_v3_s{args.seed}",
                steps=args.rl_steps,
                save_freq=args.rl_save_freq,
                actor_lr=args.rl_lr,
                rollout_n=args.rl_rollout_n,
                train_batch_size=args.rl_batch_size,
                seed=args.seed,
            )
        elif stage == "eval_all_v3":
            stage_eval_all_v3(max_samples=args.eval_samples, mid_step=args.rl_steps // 2)


if __name__ == "__main__":
    main()
