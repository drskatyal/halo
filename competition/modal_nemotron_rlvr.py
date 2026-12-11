"""Modal runner for Halo ft-nemotron RLVR (Offline GRPO / DAPO):
1. generate_rollouts (1x H200): K=4 rollouts on 300 disjoint prompts scored with rlvr_reward.py
2. train_offline_grpo (8x H200): Halo native EP=8 Offline GRPO (loss_type=dapo, kl_beta=0.02)
3. upload_rlvr_checkpoint (CPU-only): Push to NEW repo sanyamkatyal/nemotron-3.5-lightning-geminireporter-rlvr
4. eval_rlvr_all (1x H200): 3-seed rubric + 60-case safety suite + 50q MedQA
"""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("halo-ft-nemotron-rlvr")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(
        str(Path(__file__).parent),
        remote_path="/workspace/competition",
    )
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.26.0", "hf_transfer")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def generate_rollouts(
    sft_model: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-geminireporter/checkpoint-400",
    out_jsonl: str = "/mnt/halo/rlvr_data/nemotron_offline_grpo.jsonl",
    k: int = 4,
    batch_size: int = 16,
    stratified_n: int = 120,
) -> dict:
    import json
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "rlvr_data"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    stats_path = "/mnt/halo/rlvr_data/nemotron_rollout_stats.json"
    cmd = [
        "python3",
        "/workspace/competition/data_gen/generate_nemotron_rollouts.py",
        "--model",
        sft_model,
        "--prompts",
        "/workspace/competition/data_gen/rlvr_prompts_300.jsonl",
        "--k",
        str(k),
        "--stratified-n",
        str(stratified_n),
        "--batch-size",
        str(batch_size),
        "--out",
        out_jsonl,
        "--stats-out",
        stats_path,
    ]
    subprocess.run(cmd, check=True)
    volume.commit()
    return json.loads(Path(stats_path).read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train_offline_grpo(
    out_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-geminireporter-rlvr",
) -> dict:
    import os
    import subprocess
    import time

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    t0 = time.time()
    cmd = [
        "torchrun",
        "--nproc_per_node=8",
        "scripts/training/grpo/offline.py",
        "/workspace/competition/configs/nemotron-3.5-lightning-offline-grpo.yaml",
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    print("Running:", " ".join(cmd), flush=True)
    log_file = Path("/mnt/halo/tmp/nemotron_grpo_last.log")
    with log_file.open("w", encoding="utf-8") as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=False)
    tail = "\n".join(log_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:])
    print(tail, flush=True)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    volume.commit()
    ckpts = sorted(p.name for p in Path(out_dir).iterdir()) if Path(out_dir).exists() else []
    return {"returncode": res.returncode, "elapsed_min": elapsed_min, "entries": ckpts, "out_dir": out_dir, "tail": tail[-1500:]}


@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def upload_rlvr_checkpoint(
    local_dir: str,
    hub_model_id: str = "sanyamkatyal/nemotron-3.5-lightning-geminireporter-rlvr",
) -> dict:
    import time
    from huggingface_hub import HfApi

    t0 = time.time()
    api = HfApi()
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=local_dir,
        repo_id=hub_model_id,
        repo_type="model",
        ignore_patterns=[
            "checkpoint-*",
            "checkpoint-*/**",
            "_reference_cache/**",
            "reference_logps.pt",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state_*.pth",
        ],
        commit_message="Upload Nemotron-3.5-Lightning Offline GRPO (DAPO) RLVR checkpoint (Halo EP=8)",
    )
    return {"hub_model_id": hub_model_id, "elapsed_min": round((time.time() - t0) / 60.0, 2)}


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_rlvr_all(
    rlvr_model_dir: str,
    sft_model_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-geminireporter/checkpoint-400",
    base_model_id: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
) -> dict:
    import json
    import subprocess
    import time

    for subdir in ("hf", "hf/datasets", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # 1. 3-seed 30-case rubric on RLVR
    rubric_out = "/mnt/halo/evals/eval_nemotron_rlvr.json"
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_nemotron.py",
            "--model",
            rlvr_model_dir,
            "--eval-data",
            "sanyamkatyal/geminireporter-smart-generate-15k",
            "--max-samples",
            "30",
            "--batch-size",
            "10",
            "--seeds",
            "42",
            "43",
            "44",
            "--save-generations",
            "10",
            "--out",
            rubric_out,
        ],
        check=True,
    )
    volume.commit()

    # 2. 60-case clinical safety suite on Base, SFT, and RLVR
    safety_out = "/mnt/halo/evals/eval_nemotron_safety.json"
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_nemotron_safety.py",
            "--models",
            base_model_id,
            sft_model_dir,
            rlvr_model_dir,
            "--batch-size",
            "10",
            "--out",
            safety_out,
        ],
        check=True,
    )

    # 3. 50q MedQA-USMLE regression check on RLVR
    medqa_out = "/mnt/halo/evals/eval_medqa_nemotron_rlvr.json"
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_medqa_nemotron.py",
            "--base",
            base_model_id,
            "--finetuned",
            rlvr_model_dir,
            "--n",
            "50",
            "--out",
            medqa_out,
        ],
        check=True,
    )
    volume.commit()
    return {
        "rubric": json.loads(Path(rubric_out).read_text(encoding="utf-8")),
        "safety": json.loads(Path(safety_out).read_text(encoding="utf-8")),
        "medqa": json.loads(Path(medqa_out).read_text(encoding="utf-8")),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
