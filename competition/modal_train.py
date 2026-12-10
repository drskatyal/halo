"""Modal runner for Halo ft-inkling: SFT training + 3-seed base/finetuned evaluation."""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("halo-ft-inkling-geminireporter")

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

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_sft(
    dataset_id: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    hub_model_id: str = "sanyamkatyal/inkling2-mini-geminireporter",
) -> int:
    import os
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cmd = [
        "python3",
        "scripts/training/sft.py",
        "/workspace/competition/configs/inkling2-mini-smart-generate.yaml",
        "--output_dir=/mnt/halo/checkpoints/inkling2-mini-smart-generate",
        "--report_to=none",
        "--push_to_hub=true",
        f"--hub_model_id={hub_model_id}",
    ]
    res = subprocess.run(cmd, check=False)
    volume.commit()
    return res.returncode


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    eval_data: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    out_name: str = "eval_base.json",
    max_samples: int = 30,
) -> dict:
    import json
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    out_path = f"/mnt/halo/evals/{out_name}"
    cmd = [
        "python3",
        "/workspace/competition/data_gen/eval_smart_generate.py",
        "--model",
        model_id,
        "--eval-data",
        eval_data,
        "--max-samples",
        str(max_samples),
        "--seeds",
        "42",
        "43",
        "44",
        "--out",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    volume.commit()
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_epoch2_pipeline(
    hub_model_id: str = "sanyamkatyal/inkling2-mini-geminireporter-e2",
    eval_data: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    max_samples: int = 30,
) -> dict:
    import json
    import os
    import shutil
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    src_ckpt = Path("/mnt/halo/checkpoints/inkling2-mini-smart-generate/checkpoint-222")
    e2_dir = Path("/mnt/halo/checkpoints/inkling2-mini-smart-generate-e2")
    e2_resume = e2_dir / "checkpoint-222"
    if not e2_resume.exists():
        e2_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_ckpt, e2_resume)
        sched = e2_resume / "scheduler.pt"
        if sched.exists():
            sched.unlink()

    os.chdir("/workspace")
    sft_cmd = [
        "python3",
        "scripts/training/sft.py",
        "/workspace/competition/configs/inkling2-mini-smart-generate.yaml",
        f"--resume_from_checkpoint={e2_resume}",
        "--num_train_epochs=2.0",
        "--learning_rate=5.0e-5",
        f"--output_dir={e2_dir}",
        "--report_to=none",
        "--push_to_hub=true",
        f"--hub_model_id={hub_model_id}",
    ]
    res = subprocess.run(sft_cmd, check=False)
    volume.commit()
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    out_path = "/mnt/halo/evals/eval_ft_e2.json"
    eval_cmd = [
        "python3",
        "/workspace/competition/data_gen/eval_smart_generate.py",
        "--model",
        hub_model_id,
        "--eval-data",
        eval_data,
        "--max-samples",
        str(max_samples),
        "--seeds",
        "42",
        "43",
        "44",
        "--out",
        out_path,
    ]
    subprocess.run(eval_cmd, check=True)
    volume.commit()
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    action: str = "train",
    dataset_id: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    hub_model_id: str = "sanyamkatyal/inkling2-mini-geminireporter",
) -> None:
    if action in ("eval-base", "all"):
        base_res = run_eval.remote(
            model_id="thinkingmachines/Inkling-2-Mini",
            eval_data=dataset_id,
            out_name="eval_base.json",
        )
        print("BASE EVAL:", base_res["mean_overall"])
    if action in ("train", "all"):
        rc = train_sft.remote(dataset_id=dataset_id, hub_model_id=hub_model_id)
        if rc != 0:
            raise SystemExit(rc)
    if action in ("eval-ft", "all"):
        ft_res = run_eval.remote(
            model_id=hub_model_id,
            eval_data=dataset_id,
            out_name="eval_ft.json",
        )
        print("FINETUNED EVAL:", ft_res["mean_overall"])
