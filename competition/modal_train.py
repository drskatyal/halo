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


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def generate_examples(
    ft_model_id: str = "sanyamkatyal/inkling2-mini-geminireporter-e2",
    eval_data: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    n_examples: int = 3,
) -> list[dict]:
    import json
    import sys
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    sys.path.insert(0, "/workspace/competition/data_gen")
    from eval_smart_generate import score_report

    ds = load_dataset(eval_data, split="test")
    # Pick 3 diverse examples (different findingsStructure & modalities)
    picked = []
    seen_fs = set()
    for r in ds:
        st = json.loads(r["style_json"])
        fs = st.get("findingsStructure")
        if fs not in seen_fs:
            picked.append((r, st))
            seen_fs.add(fs)
        if len(picked) >= n_examples:
            break

    base_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = AutoModelForImageTextToText.from_pretrained(
        base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    base_model.eval()

    prompts = [
        tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        for r, _ in picked
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(base_model.device)
    prompt_len = inputs["input_ids"].shape[1]

    def decode_clean(out_ids):
        outs = []
        for seq in out_ids:
            g = tokenizer.decode(seq[prompt_len:], skip_special_tokens=False)
            g = g.split("<|content_text|>")[-1] if "<|content_text|>" in g else ""
            g = g.split("<|end_message|>")[0].split("<|content_model_end_sampling|>")[0].strip()
            outs.append(g)
        return outs

    torch.manual_seed(42)
    with torch.no_grad():
        base_ids = base_model.generate(**inputs, max_new_tokens=1600, do_sample=True, temperature=0.2, top_p=0.95, pad_token_id=tokenizer.pad_token_id)
    base_outs = decode_clean(base_ids)

    ft_model = PeftModel.from_pretrained(base_model, ft_model_id)
    ft_model.eval()
    torch.manual_seed(42)
    with torch.no_grad():
        ft_ids = ft_model.generate(**inputs, max_new_tokens=1600, do_sample=True, temperature=0.2, top_p=0.95, pad_token_id=tokenizer.pad_token_id)
    ft_outs = decode_clean(ft_ids)

    results = []
    for (r, st), b_txt, f_txt in zip(picked, base_outs, ft_outs):
        dictation = r["messages"][1]["content"].split("USER INPUT (findings & history):\n")[-1]
        results.append({
            "id": r["id"],
            "modality": r["modality"],
            "region": r["region"],
            "style": st,
            "dictation": dictation,
            "base_output": b_txt,
            "ft_output": f_txt,
            "base_scores": score_report(dictation, st, b_txt),
            "ft_scores": score_report(dictation, st, f_txt),
        })
    return results


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_stage2_and_medqa(
    dataset_id: str = "sanyamkatyal/geminireporter-smart-generate-15k",
    hub_model_id: str = "sanyamkatyal/inkling2-mini-geminireporter-s2",
) -> dict:
    """Stage 2: Rejection-sampled hard-case refinement (100%-verified layout + measurement rows) + 3-seed eval + MedQA check."""
    import json
    import os
    import shutil
    import subprocess
    import sys
    from datasets import Dataset, load_dataset

    sys.path.insert(0, "/workspace/competition/data_gen")
    from eval_smart_generate import score_report

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "evals", "stage2_data"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    # 1. Run 50-question MedQA general-capability regression check on Epoch 2 first (~5 mins)
    out_medqa = "/mnt/halo/evals/eval_medqa.json"
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_medqa.py",
            "--adapter",
            "sanyamkatyal/inkling2-mini-geminireporter-e2",
            "--n",
            "50",
            "--out",
            out_medqa,
        ],
        check=True,
    )
    volume.commit()

    # 2. Reuse or build Stage 2 hard-case curated dataset from TRAIN split only
    s2_ds_repo = "sanyamkatyal/geminireporter-smart-generate-s2-hard"
    try:
        load_dataset(s2_ds_repo, split="train")
        print(f"Reusing existing Stage 2 hard dataset: {s2_ds_repo}", flush=True)
    except Exception:
        ds_train = load_dataset(dataset_id, split="train")
        hard_rows = []
        for r in ds_train:
            st = json.loads(r["style_json"])
            fs = st.get("findingsStructure", "")
            user_txt = r["messages"][1]["content"]
            dictation = user_txt.split("USER INPUT (findings & history):\n")[-1]
            ans = r["messages"][2]["content"]
            sc = score_report(dictation, st, ans)
            if sc.get("findings_layout", 0) == 1.0 and sc.get("number_keep", 0) >= 0.95 and sc.get("laterality_keep", 0) == 1.0 and sc.get("impression_style", 0) == 1.0:
                if fs in ("subheaded", "hybrid", "organ-lines") or len(hard_rows) < 2500:
                    hard_rows.append(r)
            if len(hard_rows) >= 3000:
                break
        Dataset.from_list(hard_rows).push_to_hub(s2_ds_repo, private=False)
        print(f"Pushed {len(hard_rows)} 100%-verified Stage 2 hard rows -> {s2_ds_repo}", flush=True)

    # 3. Resume from Epoch 2 checkpoint intact (keeping trainer_state.json) for 1 focused epoch on Stage 2 hard-case set
    e2_root = Path("/mnt/halo/checkpoints/inkling2-mini-smart-generate-e2")
    ckpts = sorted([p for p in e2_root.glob("checkpoint-*") if p.is_dir()], key=lambda p: int(p.name.split("-")[-1]))
    src_ckpt = ckpts[-1]
    s2_dir = Path("/mnt/halo/checkpoints/inkling2-mini-smart-generate-s2b")
    s2_resume = s2_dir / src_ckpt.name
    if not s2_resume.exists():
        s2_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_ckpt, s2_resume)
        # Keep trainer_state.json intact; only reset epoch=0 and global_step=0 so Trainer runs 1 fresh epoch at lr=2e-5
        ts_path = s2_resume / "trainer_state.json"
        if ts_path.exists():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            ts["epoch"] = 0.0
            ts["global_step"] = 0
            ts_path.write_text(json.dumps(ts, indent=2), encoding="utf-8")
        sched = s2_resume / "scheduler.pt"
        if sched.exists():
            sched.unlink()

    # Write Stage 2 config pointing to the hard-case dataset
    s2_cfg = Path("/mnt/halo/stage2_data/s2_config.yaml")
    base_cfg_txt = Path("/workspace/competition/configs/inkling2-mini-smart-generate.yaml").read_text(encoding="utf-8")
    s2_cfg_txt = base_cfg_txt.replace(
        "sanyamkatyal/geminireporter-smart-generate-15k@train",
        f"{s2_ds_repo}@train",
    ).replace("learning_rate: 1.0e-04", "learning_rate: 2.0e-05")
    s2_cfg.write_text(s2_cfg_txt, encoding="utf-8")

    os.chdir("/workspace")
    sft_cmd = [
        "python3",
        "scripts/training/sft.py",
        str(s2_cfg),
        f"--resume_from_checkpoint={s2_resume}",
        "--num_train_epochs=1.0",
        f"--output_dir={s2_dir}",
        "--report_to=none",
        "--push_to_hub=true",
        f"--hub_model_id={hub_model_id}",
    ]
    res = subprocess.run(sft_cmd, check=False)
    volume.commit()
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    # 4. 3-seed eval on Stage 2 checkpoint
    out_s2 = "/mnt/halo/evals/eval_ft_s2.json"
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_smart_generate.py",
            "--model",
            hub_model_id,
            "--eval-data",
            dataset_id,
            "--max-samples",
            "30",
            "--seeds",
            "42",
            "43",
            "44",
            "--out",
            out_s2,
        ],
        check=True,
    )
    volume.commit()
    return {
        "stage2_eval": json.loads(Path(out_s2).read_text(encoding="utf-8")),
        "medqa": json.loads(Path(out_medqa).read_text(encoding="utf-8")),
    }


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
    if action == "examples":
        import json
        ex = generate_examples.remote(ft_model_id=hub_model_id, eval_data=dataset_id, n_examples=3)
        out_p = Path(__file__).parent / "data_gen" / "examples_before_after.json"
        out_p.write_text(json.dumps(ex, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(ex)} examples to {out_p}")
