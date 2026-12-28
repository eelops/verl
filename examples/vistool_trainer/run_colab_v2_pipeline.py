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
  - ``data``        : Build chart-isolated v2 ChartQA + synthetic Matplotlib datasets
  - ``stage0_calc`` : Stage 0 paired calculator potential verification (N >= 500)
  - ``stage0_zoom`` : Stage 0 paired high-res zoom potential verification (N >= 500)
  - ``smoke_rl``    : 2-step Phase 1 (Calculator) multi-turn DAPO RL smoke test
"""

from __future__ import annotations

import argparse
import importlib.util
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
OUT_ROOT = Path("/content/vistool_v2_outputs")


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _hydra_quote(value: str) -> str:
    return "'" + value.replace("'", "\\'") + "'"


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


def stage_data() -> None:
    vcot_zip = RAW_DATA_DIR / "train_chartqa_vcot.zip"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)

    # Phase 1: ChartQA (Calculator only, full resolution, chart-ID isolated dev >= 600)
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

    # Phase 2: ChartQA (Zoom + Calculator, explicit 0.35x downsampling)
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

    # Synthetic Matplotlib high-res charts (for controllable Stage 0 + SFT + RL)
    _run(
        [
            sys.executable,
            str(REPO_DIR / "examples/data_preprocess/generate_synthetic_charts.py"),
            "--output-dir",
            str(SYN_DATA_DIR),
            "--num-train",
            "600",
            "--num-dev",
            "500",
            "--num-test",
            "500",
            "--tool-mode",
            "zoom_calc",
            "--thumb-scale",
            "0.35",
            "--export-sft-trajectories",
        ],
        cwd=REPO_DIR,
        env=env,
    )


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


def stage_smoke_rl(tool_mode: str = "calc", steps: int = 2) -> None:
    tier, has_flash_attn = detect_gpu_tier()
    presets = {
        "HIGH_VRAM_80G_PLUS": dict(
            TRAIN_BATCH_SIZE=16,
            PPO_MINI_BATCH_SIZE=8,
            ROLLOUT_N=5,
            MAX_PROMPT_LENGTH=2048,
            MAX_RESPONSE_LENGTH=3072,
            PPO_MAX_TOKEN_LEN_PER_GPU=12288,
            ROLLOUT_GPU_MEM_UTIL=0.48,
            PARAM_OFFLOAD="False",
            OPTIM_OFFLOAD="True",
            OFFLOAD_POLICY="False",
            MODEL_DTYPE="fp32",
            MICRO_BSZ_1=False,
        ),
        "A100_40G": dict(
            TRAIN_BATCH_SIZE=8,
            PPO_MINI_BATCH_SIZE=4,
            ROLLOUT_N=4,
            MAX_PROMPT_LENGTH=1536,
            MAX_RESPONSE_LENGTH=2560,
            PPO_MAX_TOKEN_LEN_PER_GPU=4096,
            ROLLOUT_GPU_MEM_UTIL=0.55,
            PARAM_OFFLOAD="True",
            OPTIM_OFFLOAD="True",
            OFFLOAD_POLICY="False",
            MODEL_DTYPE="bfloat16",
            MICRO_BSZ_1=True,
        ),
        "L4_24G": dict(
            TRAIN_BATCH_SIZE=4,
            PPO_MINI_BATCH_SIZE=2,
            ROLLOUT_N=2,
            MAX_PROMPT_LENGTH=1024,
            MAX_RESPONSE_LENGTH=1536,
            PPO_MAX_TOKEN_LEN_PER_GPU=4096,
            ROLLOUT_GPU_MEM_UTIL=0.35,
            PARAM_OFFLOAD="True",
            OPTIM_OFFLOAD="True",
            OFFLOAD_POLICY="False",
            MODEL_DTYPE="bfloat16",
            MICRO_BSZ_1=True,
        ),
    }
    cfg = presets[tier]
    data_dir = CALC_DATA_DIR if tool_mode == "calc" else ZOOM_DATA_DIR
    tool_cfg = (
        REPO_DIR / "examples/vistool_trainer/configs/chart_v2_calc_tools.yaml"
        if tool_mode == "calc"
        else REPO_DIR / "examples/vistool_trainer/configs/chart_v2_tools.yaml"
    )
    chat_tpl = REPO_DIR / "examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"
    use_rm_pad = "True" if has_flash_attn else "False"

    env = os.environ.copy()
    env.update(
        {
            "VERL_USE_UV": "0",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "ALGO_MODE": "g2_vistool_dapo",
            "MODEL_PATH": str(MODEL_DIR),
            "DATA_DIR": str(data_dir),
            "TOOL_CONFIG_PATH": str(tool_cfg),
            "NGPUS_PER_NODE": "1",
            "NNODES": "1",
            "FREEZE_VISION_TOWER": "True",
            "TRAIN_BATCH_SIZE": str(cfg["TRAIN_BATCH_SIZE"]),
            "PPO_MINI_BATCH_SIZE": str(cfg["PPO_MINI_BATCH_SIZE"]),
            "ROLLOUT_N": str(cfg["ROLLOUT_N"]),
            "MAX_PROMPT_LENGTH": str(cfg["MAX_PROMPT_LENGTH"]),
            "MAX_RESPONSE_LENGTH": str(cfg["MAX_RESPONSE_LENGTH"]),
            "MAX_ASSISTANT_TURNS": "3",
            "OVERLONG_BUFFER_LEN": "512",
            "PPO_MAX_TOKEN_LEN_PER_GPU": str(cfg["PPO_MAX_TOKEN_LEN_PER_GPU"]),
            "ROLLOUT_GPU_MEM_UTIL": str(cfg["ROLLOUT_GPU_MEM_UTIL"]),
            "TOTAL_EPOCHS": "1",
            "SAVE_FREQ": str(steps),
            "TEST_FREQ": str(steps),
            "EXPERIMENT_NAME": f"colab_v2_{tool_mode}_smoke_{steps}steps",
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
        "actor_rollout_ref.rollout.max_model_len=8192",
        "data.filter_overlong_prompts_workers=8",
        f"trainer.total_training_steps={steps}",
        "trainer.val_before_train=False",
        'trainer.logger=["console"]',
        f"trainer.default_local_dir={OUT_ROOT / f'ckpt_v2_{tool_mode}_smoke'}",
        "actor_rollout_ref.model.custom_chat_template=" + _hydra_quote(chat_tpl.read_text(encoding="utf-8")),
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_attn_backend=TORCH_SDPA",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN",
    ]
    if cfg.get("MICRO_BSZ_1", False):
        overrides.extend(
            [
                "actor_rollout_ref.actor.use_dynamic_bsz=False",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
            ]
        )
    if not has_flash_attn:
        overrides.append("+actor_rollout_ref.model.override_config.attn_implementation=sdpa")

    _run(["bash", str(REPO_DIR / "examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh"), *overrides], cwd=REPO_DIR, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Colab runner for VisTool-RL 2.0.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["setup", "test", "download", "data", "stage0_calc", "smoke_rl"],
        choices=["setup", "test", "download", "data", "stage0_calc", "stage0_zoom", "smoke_rl"],
    )
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--stage0-samples", type=int, default=500)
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
            stage_data()
        elif stage == "stage0_calc":
            stage_eval_potential("calc_oracle", CALC_DATA_DIR / "dev.parquet", "stage0_calc_chartqa.json", args.stage0_samples)
        elif stage == "stage0_zoom":
            stage_eval_potential("zoom_oracle", SYN_DATA_DIR / "dev.parquet", "stage0_zoom_synthetic.json", args.stage0_samples)
        elif stage == "smoke_rl":
            stage_smoke_rl(tool_mode="calc", steps=args.smoke_steps)


if __name__ == "__main__":
    main()
