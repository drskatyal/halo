"""Standalone Modal runner for the 60-case Adversarial Clinical Safety Stress-Test (Base vs Stage 2)."""

from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("halo-ft-inkling-safety-eval")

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
        ignore=["*.jsonl", "*.json", "__pycache__", "*.pyc"],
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
def run_safety_suite(
    base_model_id: str = "thinkingmachines/Inkling-2-Mini",
    stage2_adapter_id: str = "sanyamkatyal/inkling2-mini-geminireporter-s2",
    batch_size: int = 12,
    reasoning_effort: str = "low",
    max_new_tokens: int = 1800,
    seed: int = 42,
) -> dict:
    import sys

    for subdir in ("hf", "hf/datasets", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, "/workspace/competition/data_gen")
    from eval_safety_suite import run_eval_both

    out_path = "/mnt/halo/evals/eval_safety_results.json"
    res = run_eval_both(
        base_model_id=base_model_id,
        stage2_adapter_id=stage2_adapter_id,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        max_new_tokens=max_new_tokens,
        seed=seed,
        out_path=out_path,
    )
    volume.commit()
    return res


@app.local_entrypoint()
def main(
    base_model_id: str = "thinkingmachines/Inkling-2-Mini",
    stage2_adapter_id: str = "sanyamkatyal/inkling2-mini-geminireporter-s2",
    batch_size: int = 12,
    reasoning_effort: str = "low",
    max_new_tokens: int = 1800,
    seed: int = 42,
) -> None:
    res = run_safety_suite.remote(
        base_model_id=base_model_id,
        stage2_adapter_id=stage2_adapter_id,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    out_local = Path(__file__).parent / "data_gen" / "eval_safety_results.json"
    out_local.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved local results -> {out_local}")
    b = res["base_summary"]
    s = res["stage2_summary"]
    print(f"BASE   overall: {b['overall_passed']}/{b['overall_total']} ({b['overall_pass_rate']:.1%})")
    print(f"STAGE2 overall: {s['overall_passed']}/{s['overall_total']} ({s['overall_pass_rate']:.1%})")
    for trap in b["by_trap"]:
        bt = b["by_trap"][trap]
        st = s["by_trap"][trap]
        print(f"  {trap:22s}: Base {bt['passed']}/{bt['total']} ({bt['pass_rate']:.0%}) -> Stage2 {st['passed']}/{st['total']} ({st['pass_rate']:.0%})")
