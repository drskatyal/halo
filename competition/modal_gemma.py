"""Modal runner for Halo Track #3 (`ft-gemma` — MedGemma-2-26B-A4B-it):
  - eval-base   : 1x H200 deterministic eval on Base google/medgemma-2-26B-A4B-it
  - train-sft   : 8x H200 EP=8 VLM LoRA SFT (merge_expert_lora_on_save=true -> folded BF16)
  - eval-sft    : 1x H200 deterministic eval on Stage 1 folded BF16 SFT
  - upload-sft  : CPU-only Hub upload of Stage 1 folded BF16 SFT
  - rollouts    : 1x H200 K=4 on-policy multimodal rollouts + deterministic verifier pair builder
  - train-smpo  : 8x H200 EP=8 VLM-SMPO anchored to Stage 1 folded BF16 SFT
  - eval-smpo   : 1x H200 deterministic eval on Stage 2 VLM-SMPO
  - upload-smpo : CPU-only Hub upload of Stage 2 VLM-SMPO

IMPORTANT: Do NOT invoke until the HF license for google/medgemma-2-26B-A4B-it is accepted.
"""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("halo-ft-gemma-medgemma2-vision-audit")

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

BASE_MODEL = "google/medgemma-2-26B-A4B-it"
DATASET_ID = "sanyamkatyal/medgemma2-radiology-vision-audit"
SFT_DIR = "/mnt/halo/checkpoints/medgemma2-26b-a4b-vision-audit-sft"
SMPO_PAIRS_DIR = "/mnt/halo/data/medgemma2_vlm_smpo_pairs"
SMPO_DIR = "/mnt/halo/checkpoints/medgemma2-26b-a4b-vision-audit-smpo"


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train_sft(
    out_dir: str = SFT_DIR,
    epochs: float = 2.0,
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
        "scripts/training/sft.py",
        "/workspace/competition/configs/medgemma2-26b-a4b-vision-audit-sft.yaml",
        f"--output_dir={out_dir}",
        f"--num_train_epochs={epochs}",
        "--report_to=none",
    ]
    print("Running Stage 1 EP=8 VLM LoRA SFT:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=False)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    volume.commit()
    files = sorted(p.name for p in Path(out_dir).iterdir()) if Path(out_dir).exists() else []
    return {"returncode": res.returncode, "elapsed_min": elapsed_min, "files_count": len(files), "out_dir": out_dir}


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def generate_rollouts(
    model_id: str = SFT_DIR,
    out_dir: str = SMPO_PAIRS_DIR,
    stats_out: str = "/mnt/halo/evals/gemma_rollout_stats.json",
    k: int = 4,
) -> dict:
    import json
    import subprocess
    import time

    for subdir in ("hf", "hf/datasets", "tmp", "data", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cmd = [
        "python3",
        "/workspace/competition/data_gen/generate_gemma_vlm_rollouts.py",
        "--model",
        model_id,
        "--dataset",
        DATASET_ID,
        "--split",
        "rlvr_prompts",
        "--k",
        str(k),
        "--out-dir",
        out_dir,
        "--stats-out",
        stats_out,
    ]
    res_proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(res_proc.stdout[-8000:], flush=True)
    Path("/mnt/halo/evals/generate_rollouts.log").write_text(res_proc.stdout, encoding="utf-8")
    volume.commit()
    if res_proc.returncode != 0:
        raise RuntimeError(f"generate_gemma_vlm_rollouts.py failed (rc={res_proc.returncode}):\n{res_proc.stdout[-3000:]}")
    stats = json.loads(Path(stats_out).read_text(encoding="utf-8"))
    stats["wall_min"] = round((time.time() - t0) / 60.0, 2)
    return stats


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def train_smpo(
    model_path: str = SFT_DIR,
    dataset_path: str = SMPO_PAIRS_DIR,
    out_dir: str = SMPO_DIR,
    epochs: float = 2.0,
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
        "scripts/training/preference/smpo.py",
        "/workspace/competition/configs/medgemma2-26b-a4b-vision-audit-smpo.yaml",
        f"--model_name_or_path={model_path}",
        f"--output_dir={out_dir}",
        f"--num_train_epochs={epochs}",
        "--report_to=none",
    ]
    print("Running Stage 2 EP=8 VLM-SMPO:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(res.stdout[-8000:], flush=True)
    Path("/mnt/halo/evals/train_smpo.log").write_text(res.stdout, encoding="utf-8")
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    volume.commit()
    files = sorted(p.name for p in Path(out_dir).iterdir()) if Path(out_dir).exists() else []
    return {
        "returncode": res.returncode,
        "elapsed_min": elapsed_min,
        "files_count": len(files),
        "out_dir": out_dir,
        "log_tail": res.stdout[-3000:] if res.returncode != 0 else "",
    }


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval(
    model_id: str = BASE_MODEL,
    out_name: str = "eval_gemma_base.json",
    batch_size: int = 8,
    max_samples: int = 0,
) -> dict:
    import json
    import subprocess
    import time

    for subdir in ("hf", "hf/datasets", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    out_path = f"/mnt/halo/evals/{out_name}"
    cmd = [
        "python3",
        "/workspace/competition/data_gen/eval_gemma_vlm.py",
        "--model",
        model_id,
        "--eval-data",
        DATASET_ID,
        "--split",
        "test",
        "--batch-size",
        str(batch_size),
        "--max-samples",
        str(max_samples),
        "--save-generations",
        "20",
        "--out",
        out_path,
    ]
    res_proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(res_proc.stdout[-8000:], flush=True)
    Path(f"/mnt/halo/evals/{out_name}.log").write_text(res_proc.stdout, encoding="utf-8")
    volume.commit()
    if res_proc.returncode != 0:
        raise RuntimeError(f"eval_gemma_vlm.py failed (rc={res_proc.returncode}):\n{res_proc.stdout[-3000:]}")
    res = json.loads(Path(out_path).read_text(encoding="utf-8"))
    res["wall_min"] = round((time.time() - t0) / 60.0, 2)
    return res


@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def upload_checkpoint(
    local_dir: str = SFT_DIR,
    hub_model_id: str = "sanyamkatyal/medgemma2-26b-a4b-radiology-vision-audit-sft",
    commit_msg: str = "Upload folded BF16 MedGemma-2-26B-A4B-it checkpoint (Halo EP=8)",
) -> dict:
    import time
    from huggingface_hub import HfApi

    t0 = time.time()
    api = HfApi()
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=False, exist_ok=True)
    src = Path(local_dir)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {src}")

    api.upload_folder(
        folder_path=str(src),
        repo_id=hub_model_id,
        repo_type="model",
        ignore_patterns=[
            "checkpoint-*",
            "checkpoint-*/**",
            "resume_adapter",
            "resume_adapter/**",
            "resume_adapter.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state_*.pth",
        ],
        commit_message=commit_msg,
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    return {"hub_model_id": hub_model_id, "elapsed_min": elapsed_min}


@app.local_entrypoint()
def main(
    action: str = "eval-base",
    model_id: str = "",
    hub_model_id: str = "",
    epochs: float = 2.0,
) -> None:
    import json

    out_dir_local = Path(__file__).parent / "data_gen"
    if action == "eval-base":
        res = run_eval.remote(model_id=BASE_MODEL, out_name="eval_gemma_base.json")
        (out_dir_local / "eval_gemma_base.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("BASE EVAL:", res["metrics"])
    elif action == "train-sft":
        res = train_sft.remote(epochs=epochs)
        print("TRAIN SFT RESULT:", res)
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif action == "eval-sft":
        res = run_eval.remote(model_id=model_id or SFT_DIR, out_name="eval_gemma_sft.json")
        (out_dir_local / "eval_gemma_sft.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("SFT EVAL:", res["metrics"])
    elif action == "upload-sft":
        res = upload_checkpoint.remote(
            local_dir=model_id or SFT_DIR,
            hub_model_id=hub_model_id or "sanyamkatyal/medgemma2-26b-radiology-vision-audit-sft",
            commit_msg="Upload Stage 1 folded BF16 MedGemma-2-26B-A4B-it VLM LoRA SFT checkpoint (Halo EP=8)",
        )
        print("UPLOAD SFT:", res)
    elif action == "rollouts":
        res = generate_rollouts.remote(model_id=model_id or SFT_DIR)
        (out_dir_local / "gemma_rollout_stats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("ROLLOUT STATS:", res)
    elif action == "train-smpo":
        res = train_smpo.remote(model_path=model_id or SFT_DIR, epochs=epochs)
        print("TRAIN SMPO RESULT:", res)
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif action == "eval-smpo":
        res = run_eval.remote(model_id=model_id or SMPO_DIR, out_name="eval_gemma_smpo.json")
        (out_dir_local / "eval_gemma_smpo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("SMPO EVAL:", res["metrics"])
    elif action == "upload-smpo":
        res = upload_checkpoint.remote(
            local_dir=model_id or SMPO_DIR,
            hub_model_id=hub_model_id or "sanyamkatyal/medgemma2-26b-radiology-vision-audit-rlvr",
            commit_msg="Upload Stage 2 MedGemma-2-26B-A4B-it On-Policy Verifier-Guided VLM-SMPO checkpoint (Halo EP=8)",
        )
        print("UPLOAD SMPO:", res)
    else:
        raise ValueError(f"Unknown action: {action}")
