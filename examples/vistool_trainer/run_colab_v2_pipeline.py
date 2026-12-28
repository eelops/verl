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

"""End-to-end automated Colab runner for VisTool-RL 2.0 (A100 40G/80G & G4 96G).

Stages (selectable via ``--stages``):
  - ``setup``       : Install Colab-compatible verl + vLLM dependencies
  - ``test``        : Run full v1 + v2 CPU unit tests as a zero-cost gate
  - ``download``    : Download Qwen2.5-VL-3B-Instruct and ChartQA raw archive
  - ``data``        : Build chart-isolated ChartQA v2 + synthetic charts + mixed RL dataset
  - ``stage0_calc`` : Stage 0 paired calculator potential verification (N >= 500)
  - ``stage0_zoom`` : Stage 0 paired high-res zoom potential verification (N >= 500)
  - ``sft_smoke``   : 3-step Cold-start SFT smoke (verifies multi-turn tool-image masking)
  - ``sft``         : Stage 1 Cold-start SFT -> merged HF checkpoint ``g1_sft_v2``
  - ``smoke_rl``    : 2-step Phase 1 (Calculator) multi-turn DAPO RL smoke test
  - ``rl_dapo``     : Stage 2A (G2: SFT + Multi-turn Dual-Tool DAPO) + HF merge
  - ``rl_mrdapo``   : Stage 2B (G3: SFT + Multi-turn Dual-Tool MR.DAPO) + HF merge
  - ``eval_all``    : Unified Tables 1/2/3 evaluation across G0/G1/G2/G3 + direct baselines
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/content/verl")
MODEL_DIR = Path("/content/models/Qwen2.5-VL-3B-Instruct")
RAW_DATA_DIR = Path("/content/data/chartqa")
CALC_DATA_DIR = Path("/content/data/chartqa_v2_calc")
ZOOM_DATA_DIR = Path("/content/data/chartqa_v2_zoom_calc")
SYN_DATA_DIR = Path("/content/data/synthetic_charts_v2")
MIX_DATA_DIR = Path("/content/data/mix_v2_zoom_calc")
OUT_ROOT = Path("/content/vistool_v2_outputs")
DRIVE_ROOT = Path("/content/drive/MyDrive/vistool_rl_v2")
DRIVE_TOKEN_PATH = Path("/content/.gdrive_token.json")


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _hydra_quote(value: str) -> str:
    return "'" + value.replace("'", "\\'") + "'"


def _backup_to_drive(src: Path, rel_name: str) -> None:
    """Sync a checkpoint or artifact to Google Drive (via mounted Drive or Drive API v3 token)."""
    if DRIVE_TOKEN_PATH.is_file():
        drive_dest = f"vistool_rl_v2/{rel_name.lstrip('/')}"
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
            print(f"[Drive API] Warning: upload failed for {src}: {exc}", flush=True)

    if not Path("/content/drive/MyDrive").is_dir():
        print(f"[Drive] Neither {DRIVE_TOKEN_PATH} nor /content/drive/MyDrive present; keeping {src} on SSD.", flush=True)
        return
    dst = DRIVE_ROOT / rel_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    elif src.is_file():
        shutil.copy2(src, dst)
    print(f"[Drive] Synced {src} -> {dst}", flush=True)


def _has_complete_hf_weights(dst: Path) -> bool:
    if not (dst / "config.json").is_file():
        return False
    has_weights = (
        (dst / "model.safetensors").is_file()
        or (dst / "model.safetensors.index.json").is_file()
        or any(dst.glob("model-*.safetensors"))
    )
    return has_weights


def _restore_from_drive_if_missing(dst: Path, rel_name: str, *, marker: str = "config.json") -> bool:
    """Restore a checkpoint directory or file from Google Drive if missing on local SSD."""
    def _is_valid_dir(p: Path) -> bool:
        if marker == "config.json":
            return _has_complete_hf_weights(p)
        return (p / marker).is_file()

    if marker:
        if _is_valid_dir(dst):
            return True
    elif dst.is_file():
        return True

    mounted_src = DRIVE_ROOT / rel_name
    if marker and _is_valid_dir(mounted_src):
        print(f"[Drive] Restoring {mounted_src} -> {dst} ...", flush=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(mounted_src, dst)
        return True
    if not marker and mounted_src.is_file():
        print(f"[Drive] Restoring {mounted_src} -> {dst} ...", flush=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mounted_src, dst)
        return True

    if DRIVE_TOKEN_PATH.is_file():
        drive_src = f"vistool_rl_v2/{rel_name.lstrip('/')}"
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
            if marker:
                if _is_valid_dir(dst) and (dst / "_UPLOAD_COMPLETE.json").is_file():
                    return True
                print(f"[Drive API] Incomplete checkpoint restored at {dst}; ignoring partial copy.", flush=True)
                shutil.rmtree(dst, ignore_errors=True)
                return False
            return dst.is_file()
        except Exception as exc:
            print(f"[Drive API] Restore skipped for {drive_src}: {exc}", flush=True)

    return False


def detect_gpu_tier() -> tuple[str, bool]:
    import torch

    assert torch.cuda.is_available(), "No CUDA GPU detected!"
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    disk_gb = shutil.disk_usage("/content").free / (1024**3)
    has_flash_attn = importlib.util.find_spec("flash_attn") is not None
    print(
        f"[Hardware] GPU={name} | VRAM={vram_gb:.1f} GB | sm_{props.major}{props.minor} | "
        f"/content free={disk_gb:.1f} GB | flash_attn={has_flash_attn}",
        flush=True,
    )
    if props.major < 8:
        raise RuntimeError(f"GPU {name} (sm_{props.major}{props.minor}) does not support bf16 training.")
    if vram_gb >= 70:
        return "HIGH_VRAM_80G_PLUS", has_flash_attn
    if vram_gb >= 35:
        return "A100_40G", has_flash_attn
    return "L4_24G", has_flash_attn


def stage_setup() -> None:
    _run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub[cli]"])
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "vllm>=0.22.0",
            "transformers>=5.5.3,!=5.6.0,<5.19",
            "ray[default]>=2.41.0",
            "hydra-core",
            "tensordict>=0.8.0,<=0.10.0,!=0.9.0",
            "codetiming",
            "torchdata",
            "datasets",
            "pyarrow>=19.0.0",
            "peft",
            "accelerate",
            "qwen-vl-utils",
            "cachetools",
            "msgspec",
            "pyzmq",
            "TransferQueue>=0.1.12",
            "aiohttp",
            "pytest",
            "pytest-asyncio",
            "pylatexenc",
            "mathruler",
            "orjson",
            "google-api-python-client",
            "google-auth-oauthlib",
        ]
    )
    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", "-e", str(REPO_DIR)])


def stage_test() -> None:
    _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "tests/workers/engine/fsdp/test_freeze_vision_tower_on_cpu.py",
            "tests/trainer/ppo/test_custom_adv_metadata_on_cpu.py",
            "tests/experimental/agent_loop/tools/test_chart_vision_tool_on_cpu.py",
            "tests/experimental/agent_loop/tools/test_vistool_v2_on_cpu.py",
            "tests/experimental/reward_loop/test_chartqa_vcot_reward_on_cpu.py",
            "tests/experimental/reward_loop/test_dapo_reward_manager_on_cpu.py",
            "tests/trainer/ppo/test_vistool_algos_on_cpu.py",
            "tests/experimental/agent_loop/tools/test_vistool_chat_template_on_cpu.py",
        ],
        cwd=REPO_DIR,
    )


def stage_download() -> None:
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not (MODEL_DIR / "config.json").is_file():
        cli = "hf" if shutil.which("hf") else "huggingface-cli"
        _run([cli, "download", "Qwen/Qwen2.5-VL-3B-Instruct", "--local-dir", str(MODEL_DIR)])
    else:
        print(f"Model already cached at {MODEL_DIR}")

    chartqa_zip = RAW_DATA_DIR / "ChartQA.zip"
    vcot_zip = RAW_DATA_DIR / "train_chartqa_vcot.zip"
    if not chartqa_zip.is_file():
        _run(
            [
                "wget",
                "-c",
                "-q",
                "-O",
                str(chartqa_zip),
                "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true",
            ]
        )
    if not (RAW_DATA_DIR / "ChartQA").is_dir():
        _run(["unzip", "-q", str(chartqa_zip), "-d", str(RAW_DATA_DIR)])
    if not vcot_zip.is_file():
        _run(
            [
                "wget",
                "-c",
                "-q",
                "-O",
                str(vcot_zip),
                "https://huggingface.co/datasets/ReFocus/ReFocus_Data/resolve/main/train_raw_data/train_chartqa_vcot.zip?download=true",
            ]
        )


def _build_mixed_rl_dataset(
    *,
    chartqa_dir: Path,
    syn_dir: Path,
    mix_dir: Path,
    chartqa_train_cap: int = 1800,
    val_each: int = 80,
    seed: int = 42,
) -> None:
    """Build a compact mixed ChartQA + Synthetic dual-tool RL dataset + fast val split."""
    import datasets
    import pandas as pd

    mix_dir.mkdir(parents=True, exist_ok=True)

    def _align_rows(df: pd.DataFrame) -> list[dict]:
        rows = []
        for rec in df.to_dict(orient="records"):
            ei = dict(rec["extra_info"])
            # Keep a uniform extra_info schema across ChartQA and Synthetic rows for PyArrow concat.
            clean_ei = {
                "split": str(ei.get("split", "")),
                "index": int(ei.get("index", 0)),
                "id": str(ei.get("id", "")),
                "chart_id": str(ei.get("chart_id", "")),
                "source": str(ei.get("source", "")),
                "question": str(ei.get("question", "")),
                "answer": str(ei.get("answer", "")),
                "orig_image_path": str(ei.get("orig_image_path", "")),
                "orig_size": [int(v) for v in ei.get("orig_size", [0, 0])],
                "thumb_size": [int(v) for v in ei.get("thumb_size", [0, 0])],
                "need_tools_kwargs": True,
                "tools_kwargs": ei["tools_kwargs"],
            }
            rows.append(
                {
                    "data_source": "chartqa_v2",
                    "agent_name": "tool_agent",
                    "prompt": list(rec["prompt"]),
                    "images": list(rec["images"]),
                    "ability": "chart_visual_reasoning",
                    "reward_model": dict(rec["reward_model"]),
                    "extra_info": clean_ei,
                }
            )
        return rows

    df_c_tr = pd.read_parquet(chartqa_dir / "train.parquet").sample(
        n=min(chartqa_train_cap, len(pd.read_parquet(chartqa_dir / "train.parquet"))), random_state=seed
    )
    df_s_tr = pd.read_parquet(syn_dir / "train.parquet")
    mix_train = _align_rows(df_c_tr) + _align_rows(df_s_tr)
    import random

    random.Random(seed).shuffle(mix_train)
    datasets.Dataset.from_list(mix_train).to_parquet(str(mix_dir / "train.parquet"))

    df_c_val = pd.read_parquet(chartqa_dir / "dev.parquet").iloc[:val_each]
    df_s_val = pd.read_parquet(syn_dir / "dev.parquet").iloc[:val_each]
    mix_val = _align_rows(df_c_val) + _align_rows(df_s_val)
    datasets.Dataset.from_list(mix_val).to_parquet(str(mix_dir / "val.parquet"))
    print(f"[Mixed RL Data] train={len(mix_train)} | fast_val={len(mix_val)} -> {mix_dir}", flush=True)


def stage_data(*, include_calc: bool = True) -> None:
    vcot_zip = RAW_DATA_DIR / "train_chartqa_vcot.zip"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)

    if include_calc and not (CALC_DATA_DIR / "train.parquet").is_file():
        _run(
            [
                sys.executable,
                str(REPO_DIR / "examples/data_preprocess/chartqa_v2_multiturn_w_tool.py"),
                "--input-path",
                str(vcot_zip),
                "--image-root",
                str(RAW_DATA_DIR),
                "--local-save-dir",
                str(CALC_DATA_DIR),
                "--tool-mode",
                "calc",
                "--thumb-scale",
                "1.0",
                "--isolate-by-chart-id",
                "--dev-size",
                "600",
            ],
            cwd=REPO_DIR,
            env=env,
        )

    if not (ZOOM_DATA_DIR / "train.parquet").is_file():
        _run(
            [
                sys.executable,
                str(REPO_DIR / "examples/data_preprocess/chartqa_v2_multiturn_w_tool.py"),
                "--input-path",
                str(vcot_zip),
                "--image-root",
                str(RAW_DATA_DIR),
                "--local-save-dir",
                str(ZOOM_DATA_DIR),
                "--tool-mode",
                "zoom_calc",
                "--thumb-scale",
                "0.35",
                "--isolate-by-chart-id",
                "--dev-size",
                "600",
            ],
            cwd=REPO_DIR,
            env=env,
        )

    if not (SYN_DATA_DIR / "sft_trajectories.jsonl").is_file():
        _run(
            [
                sys.executable,
                str(REPO_DIR / "examples/data_preprocess/generate_synthetic_charts.py"),
                "--output-dir",
                str(SYN_DATA_DIR),
                "--num-train",
                "1000",
                "--num-dev",
                "500",
                "--num-test",
                "500",
                "--tool-mode",
                "zoom_calc",
                "--thumb-scale",
                "0.35",
                "--num-workers",
                str(min(8, os.cpu_count() or 1)),
                "--export-sft-trajectories",
            ],
            cwd=REPO_DIR,
            env=env,
        )

    _build_mixed_rl_dataset(chartqa_dir=ZOOM_DATA_DIR, syn_dir=SYN_DATA_DIR, mix_dir=MIX_DATA_DIR)


def stage_eval_potential(mode: str, data_path: Path, report_name: str, num_samples: int = 500) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    _run(
        [
            sys.executable,
            str(REPO_DIR / "examples/vistool_trainer/eval_tool_potential.py"),
            "--model-path",
            str(MODEL_DIR),
            "--data-path",
            str(data_path),
            "--mode",
            mode,
            "--num-samples",
            str(num_samples),
            "--output-json",
            str(OUT_ROOT / report_name),
        ],
        cwd=REPO_DIR,
        env=env,
    )


def stage_sft(*, smoke: bool = False, epochs: int = 2) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    out_dir = OUT_ROOT / ("g1_sft_v2_smoke" if smoke else "g1_sft_v2")
    metrics_json = OUT_ROOT / ("sft_smoke_metrics.json" if smoke else "sft_v2_metrics.json")
    if not smoke and _restore_from_drive_if_missing(out_dir, "checkpoints/g1_sft_v2", marker="config.json"):
        print(f"[SFT] Reusing complete checkpoint at {out_dir}; skipping re-training.", flush=True)
        return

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
        "--tool-config-path",
        str(REPO_DIR / "examples/vistool_trainer/configs/chart_v2_tools.yaml"),
        "--chat-template-path",
        str(REPO_DIR / "examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"),
        "--max-synthetic",
        "1000",
        "--max-chartqa-direct",
        "300",
        "--max-chartqa-zoom",
        "200",
        "--thumb-scale",
        "0.35",
        "--epochs",
        "1" if smoke else str(epochs),
        "--grad-accum",
        "4" if smoke else "8",
        "--lr",
        "2e-4",
        "--max-steps",
        "3" if smoke else "0",
        "--metrics-json",
        str(metrics_json),
    ]
    _run(cmd, cwd=REPO_DIR, env=env)
    if not smoke:
        _backup_to_drive(out_dir, "checkpoints/g1_sft_v2")
        _backup_to_drive(metrics_json, "results/sft_v2_metrics.json")


def _merge_fsdp_to_hf(ckpt_root: Path, step: int, target_hf_dir: Path, *, init_model_dir: Path | None = None) -> Path:
    actor_dir = ckpt_root / f"global_step_{step}" / "actor"
    assert actor_dir.is_dir(), f"Expected FSDP actor checkpoint at {actor_dir}"
    target_hf_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [
            sys.executable,
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            str(actor_dir),
            "--target_dir",
            str(target_hf_dir),
        ],
        cwd=REPO_DIR,
    )
    lora_adapter_dir = target_hf_dir / "lora_adapter"
    if (lora_adapter_dir / "adapter_config.json").is_file():
        print(f"[Merge] Detected LoRA adapter at {lora_adapter_dir}; merging into standalone HF weights...", flush=True)
        merge_code = (
            "import shutil, torch\n"
            "from pathlib import Path\n"
            "from peft import PeftModel\n"
            "from transformers import AutoModelForImageTextToText, AutoProcessor\n"
            f"base_src = {str(init_model_dir or target_hf_dir)!r}\n"
            f"target_dir = Path({str(target_hf_dir)!r})\n"
            f"adapter_dir = Path({str(lora_adapter_dir)!r})\n"
            "tmp_dir = target_dir.parent / (target_dir.name + '_merged_tmp')\n"
            "if tmp_dir.exists(): shutil.rmtree(tmp_dir)\n"
            "model = AutoModelForImageTextToText.from_pretrained(base_src, torch_dtype=torch.bfloat16, device_map='cpu')\n"
            "model = PeftModel.from_pretrained(model, str(adapter_dir))\n"
            "merged = model.merge_and_unload()\n"
            "merged.save_pretrained(str(tmp_dir), safe_serialization=True)\n"
            "AutoProcessor.from_pretrained(base_src).save_pretrained(str(tmp_dir))\n"
            "shutil.copytree(adapter_dir, tmp_dir / 'lora_adapter')\n"
            "shutil.rmtree(target_dir)\n"
            "tmp_dir.rename(target_dir)\n"
            "print('[Merge] LoRA merged cleanly into', target_dir)\n"
        )
        _run([sys.executable, "-c", merge_code], cwd=REPO_DIR)
    return target_hf_dir


def stage_rl_run(
    *,
    algo_mode: str,
    exp_tag: str,
    init_model_dir: Path,
    data_dir: Path,
    tool_mode: str,
    steps: int,
    test_freq: int,
    save_freq: int,
    merge_hf_name: str = "",
) -> None:
    if merge_hf_name and _restore_from_drive_if_missing(
        OUT_ROOT / merge_hf_name, f"checkpoints/{merge_hf_name}", marker="config.json"
    ):
        print(f"[RL] Reusing complete checkpoint at {OUT_ROOT / merge_hf_name}; skipping {exp_tag}.", flush=True)
        return
    tier, has_flash_attn = detect_gpu_tier()
    if init_model_dir.parent == OUT_ROOT:
        _restore_from_drive_if_missing(init_model_dir, f"checkpoints/{init_model_dir.name}", marker="config.json")
    assert (init_model_dir / "config.json").is_file(), (
        f"Init checkpoint missing at {init_model_dir}; run --stages sft first or mount Google Drive with checkpoints/{init_model_dir.name}."
    )
    presets = {
        "HIGH_VRAM_80G_PLUS": dict(
            TRAIN_BATCH_SIZE=16,
            PPO_MINI_BATCH_SIZE=8,
            ROLLOUT_N=5,
            MAX_PROMPT_LENGTH=2048,
            MAX_RESPONSE_LENGTH=3072,
            MAX_MODEL_LEN=8192,
            MAX_NUM_SEQS=128,
            MAX_NUM_BATCHED_TOKENS=8192,
            ENFORCE_EAGER="False",
            PPO_MAX_TOKEN_LEN_PER_GPU=12288,
            ROLLOUT_GPU_MEM_UTIL=0.48,
            PARAM_OFFLOAD="False",
            OPTIM_OFFLOAD="True",
            OFFLOAD_POLICY="False",
            MODEL_DTYPE="fp32",
            ACTOR_LR="1e-6",
            LORA_RANK=0,
            MICRO_BSZ_1=False,
            AGENT_NUM_WORKERS=8,
            RAY_OBJ_STORE_BYTES=0,
        ),
        "A100_40G": dict(
            TRAIN_BATCH_SIZE=8,
            PPO_MINI_BATCH_SIZE=4,
            ROLLOUT_N=4,
            MAX_PROMPT_LENGTH=1536,
            MAX_RESPONSE_LENGTH=2560,
            MAX_MODEL_LEN=6144,
            MAX_NUM_SEQS=64,
            MAX_NUM_BATCHED_TOKENS=6144,
            ENFORCE_EAGER="False",
            PPO_MAX_TOKEN_LEN_PER_GPU=4096,
            ROLLOUT_GPU_MEM_UTIL=0.55,
            PARAM_OFFLOAD="True",
            OPTIM_OFFLOAD="True",
            OFFLOAD_POLICY="False",
            MODEL_DTYPE="bfloat16",
            ACTOR_LR="1e-6",
            LORA_RANK=0,
            MICRO_BSZ_1=True,
            AGENT_NUM_WORKERS=4,
            RAY_OBJ_STORE_BYTES=8589934592,
        ),
        "L4_24G": dict(
            TRAIN_BATCH_SIZE=8,
            PPO_MINI_BATCH_SIZE=4,
            ROLLOUT_N=4,
            MAX_PROMPT_LENGTH=1536,
            MAX_RESPONSE_LENGTH=2560,
            MAX_MODEL_LEN=4096,
            MAX_NUM_SEQS=32,
            MAX_NUM_BATCHED_TOKENS=4096,
            ENFORCE_EAGER="True",
            PPO_MAX_TOKEN_LEN_PER_GPU=4096,
            ROLLOUT_GPU_MEM_UTIL=0.62,
            PARAM_OFFLOAD="True",
            OPTIM_OFFLOAD="True",
            OFFLOAD_POLICY="False",
            MODEL_DTYPE="bfloat16",
            ACTOR_LR="1e-5",
            LORA_RANK=32,
            MICRO_BSZ_1=True,
            AGENT_NUM_WORKERS=2,
            RAY_OBJ_STORE_BYTES=4294967296,
        ),
    }
    cfg = presets[tier]
    tool_cfg = (
        REPO_DIR / "examples/vistool_trainer/configs/chart_v2_calc_tools.yaml"
        if tool_mode == "calc"
        else REPO_DIR / "examples/vistool_trainer/configs/chart_v2_tools.yaml"
    )
    chat_tpl = REPO_DIR / "examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"
    use_rm_pad = "True" if has_flash_attn else "False"
    ckpt_dir = OUT_ROOT / f"ckpt_{exp_tag}"

    env = os.environ.copy()
    # Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for colocated vLLM RL:
    # vLLM enable_sleep_mode=True uses CuMemAllocator, which conflicts with expandable_segments
    # (causing CUDACachingAllocator memory mapping OOM). verl toggles expandable_segments internally.
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.update(
        {
            "VERL_USE_UV": "0",
            "WANDB_MODE": "disabled",
            "ALGO_MODE": algo_mode,
            "MODEL_PATH": str(init_model_dir),
            "DATA_DIR": str(data_dir),
            "TOOL_CONFIG_PATH": str(tool_cfg),
            "NGPUS_PER_NODE": "1",
            "NNODES": "1",
            "FREEZE_VISION_TOWER": "True",
            "TRAIN_BATCH_SIZE": str(cfg["TRAIN_BATCH_SIZE"]),
            "PPO_MINI_BATCH_SIZE": str(cfg["PPO_MINI_BATCH_SIZE"]),
            "ROLLOUT_N": str(cfg["ROLLOUT_N"]),
            "ACTOR_LR": str(cfg["ACTOR_LR"]),
            "MAX_PROMPT_LENGTH": str(cfg["MAX_PROMPT_LENGTH"]),
            "MAX_RESPONSE_LENGTH": str(cfg["MAX_RESPONSE_LENGTH"]),
            "MAX_ASSISTANT_TURNS": "3",
            "OVERLONG_BUFFER_LEN": "512",
            "PPO_MAX_TOKEN_LEN_PER_GPU": str(cfg["PPO_MAX_TOKEN_LEN_PER_GPU"]),
            "ROLLOUT_GPU_MEM_UTIL": str(cfg["ROLLOUT_GPU_MEM_UTIL"]),
            "TOTAL_EPOCHS": "2",
            "SAVE_FREQ": str(save_freq),
            "TEST_FREQ": str(test_freq),
            "EXPERIMENT_NAME": f"colab_{exp_tag}",
        }
    )

    overrides = [
        f"actor_rollout_ref.model.use_remove_padding={use_rm_pad}",
        f"actor_rollout_ref.model.use_fused_kernels={use_rm_pad}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={cfg['PARAM_OFFLOAD']}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={cfg['OPTIM_OFFLOAD']}",
        f"actor_rollout_ref.actor.fsdp_config.offload_policy={cfg['OFFLOAD_POLICY']}",
        f"actor_rollout_ref.actor.fsdp_config.model_dtype={cfg['MODEL_DTYPE']}",
        "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
        f"actor_rollout_ref.rollout.max_model_len={cfg['MAX_MODEL_LEN']}",
        f"actor_rollout_ref.rollout.max_num_seqs={cfg['MAX_NUM_SEQS']}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={cfg['MAX_NUM_BATCHED_TOKENS']}",
        f"actor_rollout_ref.rollout.enforce_eager={cfg['ENFORCE_EAGER']}",
        f"actor_rollout_ref.rollout.agent.num_workers={cfg['AGENT_NUM_WORKERS']}",
        "data.filter_overlong_prompts_workers=8",
        f"trainer.total_training_steps={steps}",
        "trainer.val_before_train=False",
        "trainer.resume_mode=auto",
        'trainer.logger=["console"]',
        f"trainer.default_local_dir={ckpt_dir}",
        "actor_rollout_ref.model.custom_chat_template=" + _hydra_quote(chat_tpl.read_text(encoding="utf-8")),
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_attn_backend=TORCH_SDPA",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN",
    ]
    if cfg.get("LORA_RANK", 0) > 0:
        lora_r = int(cfg["LORA_RANK"])
        overrides.extend(
            [
                f"actor_rollout_ref.model.lora_rank={lora_r}",
                f"actor_rollout_ref.model.lora_alpha={lora_r * 2}",
                "actor_rollout_ref.model.target_modules=all-linear",
                "actor_rollout_ref.model.exclude_modules=" + _hydra_quote(".*visual.*"),
                "actor_rollout_ref.model.lora.enable_tower_connector_lora=False",
                "actor_rollout_ref.rollout.load_format=safetensors",
                "actor_rollout_ref.rollout.layered_summon=True",
            ]
        )
    if cfg.get("MICRO_BSZ_1", False):
        overrides.extend(
            [
                "actor_rollout_ref.actor.use_dynamic_bsz=False",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
            ]
        )
    if cfg.get("RAY_OBJ_STORE_BYTES", 0) > 0:
        overrides.append(f"+ray_kwargs.ray_init.object_store_memory={int(cfg['RAY_OBJ_STORE_BYTES'])}")
    if not has_flash_attn:
        overrides.append("+actor_rollout_ref.model.override_config.attn_implementation=sdpa")

    _run(["bash", str(REPO_DIR / "examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh"), *overrides], cwd=REPO_DIR, env=env)

    if merge_hf_name:
        hf_out = OUT_ROOT / merge_hf_name
        _merge_fsdp_to_hf(ckpt_dir, steps, hf_out, init_model_dir=init_model_dir)
        _backup_to_drive(hf_out, f"checkpoints/{merge_hf_name}")


def stage_eval_all(*, max_samples: int = 500) -> None:
    tier, _ = detect_gpu_tier()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    eval_dir = OUT_ROOT / "benchmark_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)

    extra_eval_flags = ["--max-model-len", "4608", "--enforce-eager"] if tier == "L4_24G" else []

    models = [
        ("g0_base", MODEL_DIR),
        ("g1_sft", OUT_ROOT / "g1_sft_v2"),
        ("g2_sft_dapo", OUT_ROOT / "g2_sft_dapo_v2"),
        ("g3_sft_mrdapo", OUT_ROOT / "g3_sft_mrdapo_v2"),
    ]
    for _, mpath in models:
        if mpath.parent == OUT_ROOT:
            _restore_from_drive_if_missing(mpath, f"checkpoints/{mpath.name}", marker="config.json")

    datasets_cfg = [
        ("chartqa_test", ZOOM_DATA_DIR / "test.parquet"),
        ("synthetic_test", SYN_DATA_DIR / "test.parquet"),
    ]

    all_summaries: list[dict] = []
    for ds_name, ds_path in datasets_cfg:
        if not ds_path.is_file():
            continue
        # Direct efficiency baselines on base model (High-Res Direct & Thumb Direct)
        for direct_mode in ("high_res_direct", "thumb_direct"):
            out_json = eval_dir / f"g0_base_{direct_mode}_{ds_name}.json"
            if not out_json.is_file():
                _run(
                    [
                        sys.executable,
                        str(REPO_DIR / "examples/vistool_trainer/eval_v2_benchmark.py"),
                        "--model-path",
                        str(MODEL_DIR),
                        "--data-path",
                        str(ds_path),
                        "--mode",
                        direct_mode,
                        "--max-samples",
                        str(max_samples),
                        "--label",
                        f"g0_base_{direct_mode}_{ds_name}",
                        "--output-json",
                        str(out_json),
                        *extra_eval_flags,
                    ],
                    cwd=REPO_DIR,
                    env=env,
                )
                _backup_to_drive(out_json, f"results/benchmark_eval/{out_json.name}")
            all_summaries.append(json.loads(out_json.read_text(encoding="utf-8"))["summary"])

        for tag, mpath in models:
            if not (mpath / "config.json").is_file():
                print(f"[Eval] Skipping missing checkpoint {tag}: {mpath}")
                continue
            out_json = eval_dir / f"{tag}_agent_{ds_name}.json"
            if not out_json.is_file():
                _run(
                    [
                        sys.executable,
                        str(REPO_DIR / "examples/vistool_trainer/eval_v2_benchmark.py"),
                        "--model-path",
                        str(mpath),
                        "--data-path",
                        str(ds_path),
                        "--mode",
                        "agent",
                        "--max-samples",
                        str(max_samples),
                        "--label",
                        f"{tag}_{ds_name}",
                        "--output-json",
                        str(out_json),
                        *extra_eval_flags,
                    ],
                    cwd=REPO_DIR,
                    env=env,
                )
                _backup_to_drive(out_json, f"results/benchmark_eval/{out_json.name}")
            all_summaries.append(json.loads(out_json.read_text(encoding="utf-8"))["summary"])

    summary_path = eval_dir / "all_eval_summaries.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    _backup_to_drive(summary_path, "results/all_eval_summaries.json")
    print(f"\n[Eval All] Saved consolidated summary ({len(all_summaries)} runs) to {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Colab runner for VisTool-RL 2.0.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["setup", "test", "download", "data", "sft", "rl_dapo", "rl_mrdapo", "eval_all"],
        choices=[
            "setup",
            "test",
            "download",
            "data",
            "stage0_calc",
            "stage0_zoom",
            "sft_smoke",
            "sft",
            "smoke_rl",
            "rl_dapo",
            "rl_mrdapo",
            "eval_all",
        ],
    )
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--rl-steps", type=int, default=15)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--stage0-samples", type=int, default=500)
    parser.add_argument("--eval-samples", type=int, default=500)
    args = parser.parse_args()

    for stage in args.stages:
        print(f"\n==================== STAGE: {stage} ====================", flush=True)
        if stage == "setup":
            stage_setup()
        elif stage == "test":
            stage_test()
        elif stage == "download":
            stage_download()
        elif stage == "data":
            need_calc = ("stage0_calc" in args.stages) or ("smoke_rl" in args.stages)
            stage_data(include_calc=need_calc)
        elif stage == "stage0_calc":
            stage_eval_potential("calc_oracle", CALC_DATA_DIR / "dev.parquet", "stage0_calc_chartqa.json", args.stage0_samples)
        elif stage == "stage0_zoom":
            stage_eval_potential("zoom_oracle", SYN_DATA_DIR / "dev.parquet", "stage0_zoom_synthetic.json", args.stage0_samples)
        elif stage == "sft_smoke":
            stage_sft(smoke=True, epochs=1)
        elif stage == "sft":
            stage_sft(smoke=False, epochs=args.sft_epochs)
        elif stage == "smoke_rl":
            stage_rl_run(
                algo_mode="g2_vistool_dapo",
                exp_tag=f"v2_calc_smoke_{args.smoke_steps}steps",
                init_model_dir=MODEL_DIR,
                data_dir=CALC_DATA_DIR,
                tool_mode="calc",
                steps=args.smoke_steps,
                test_freq=args.smoke_steps,
                save_freq=args.smoke_steps,
            )
        elif stage == "rl_dapo":
            stage_rl_run(
                algo_mode="g2_vistool_dapo",
                exp_tag="g2_sft_dapo_v2",
                init_model_dir=OUT_ROOT / "g1_sft_v2",
                data_dir=MIX_DATA_DIR,
                tool_mode="zoom_calc",
                steps=args.rl_steps,
                test_freq=-1,
                save_freq=args.rl_steps,
                merge_hf_name="g2_sft_dapo_v2",
            )
        elif stage == "rl_mrdapo":
            stage_rl_run(
                algo_mode="g4_vistool_mr_dapo",
                exp_tag="g3_sft_mrdapo_v2",
                init_model_dir=OUT_ROOT / "g1_sft_v2",
                data_dir=MIX_DATA_DIR,
                tool_mode="zoom_calc",
                steps=args.rl_steps,
                test_freq=-1,
                save_freq=args.rl_steps,
                merge_hf_name="g3_sft_mrdapo_v2",
            )
        elif stage == "eval_all":
            stage_eval_all(max_samples=args.eval_samples)


if __name__ == "__main__":
    main()
