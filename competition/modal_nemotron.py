"""Modal runner for Halo ft-nemotron: 8x H200 EP=8 LoRA SFT + CPU HF upload + 1x H200 3-seed eval."""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("halo-ft-nemotron-geminireporter")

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
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train_sft(
    out_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-geminireporter",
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
        "/workspace/competition/configs/nemotron-3.5-lightning-smart-generate.yaml",
        f"--output_dir={out_dir}",
        f"--num_train_epochs={epochs}",
        "--report_to=none",
    ]
    print("Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=False)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    volume.commit()
    files = sorted(p.name for p in Path(out_dir).iterdir()) if Path(out_dir).exists() else []
    print(f"Finished rc={res.returncode} in {elapsed_min} min; files={len(files)}", flush=True)
    return {"returncode": res.returncode, "elapsed_min": elapsed_min, "files_count": len(files), "out_dir": out_dir}


@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def upload_checkpoint(
    local_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-geminireporter",
    hub_model_id: str = "sanyamkatyal/nemotron-3.5-lightning-geminireporter",
) -> dict:
    import time
    from huggingface_hub import HfApi

    t0 = time.time()
    api = HfApi()
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=False, exist_ok=True)
    src = Path(local_dir)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {src}")

    # Upload only model export files (skip any stray checkpoint-* subdirs if present)
    api.upload_folder(
        folder_path=str(src),
        repo_id=hub_model_id,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "checkpoint-*/**", "optimizer.pt", "scheduler.pt", "rng_state_*.pth"],
        commit_message="Upload folded Nemotron-3.5-Lightning-30B-A3B-BF16 LoRA SFT checkpoint (Halo EP=8)",
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    print(f"Uploaded {hub_model_id} in {elapsed_min} min", flush=True)
    return {"hub_model_id": hub_model_id, "elapsed_min": elapsed_min}


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval(
    model_id: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    eval_data: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    out_name: str = "eval_nemotron_base.json",
    max_samples: int = 30,
    batch_size: int = 10,
    save_generations: int = 5,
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
        "/workspace/competition/data_gen/eval_nemotron.py",
        "--model",
        model_id,
        "--eval-data",
        eval_data,
        "--max-samples",
        str(max_samples),
        "--batch-size",
        str(batch_size),
        "--seeds",
        "42",
        "43",
        "44",
        "--save-generations",
        str(save_generations),
        "--out",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    volume.commit()
    res = json.loads(Path(out_path).read_text(encoding="utf-8"))
    res["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    return res


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_medqa(
    base_id: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    ft_id: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-geminireporter",
    out_name: str = "eval_medqa_nemotron.json",
    n: int = 50,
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
        "/workspace/competition/data_gen/eval_medqa_nemotron.py",
        "--base",
        base_id,
        "--finetuned",
        ft_id,
        "--n",
        str(n),
        "--out",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    volume.commit()
    res = json.loads(Path(out_path).read_text(encoding="utf-8"))
    res["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    return res


@app.local_entrypoint()
def main(
    action: str = "eval-base",
    model_id: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    hub_model_id: str = "sanyamkatyal/nemotron-3.5-lightning-geminireporter",
    epochs: float = 2.0,
) -> None:
    import json

    out_dir_local = Path(__file__).parent / "data_gen"
    if action == "eval-base":
        res = run_eval.remote(
            model_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            out_name="eval_nemotron_base.json",
            save_generations=10,
        )
        (out_dir_local / "eval_nemotron_base.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("BASE EVAL:", res["mean_metrics"], "elapsed_min:", res["elapsed_min"])
    elif action == "train":
        res = train_sft.remote(epochs=epochs)
        print("TRAIN RESULT:", res)
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif action == "upload":
        res = upload_checkpoint.remote(hub_model_id=hub_model_id)
        print("UPLOAD RESULT:", res)
    elif action == "eval-ft":
        res = run_eval.remote(
            model_id=model_id,
            out_name="eval_nemotron_ft.json",
            save_generations=10,
        )
        (out_dir_local / "eval_nemotron_ft.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("FT EVAL:", res["mean_metrics"], "elapsed_min:", res["elapsed_min"])
    elif action == "medqa":
        res = run_medqa.remote(ft_id=model_id)
        (out_dir_local / "eval_medqa_nemotron.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("MEDQA RESULT:", res)
