"""Modal 1x H200 runner for Inkling-2-Mini Offline GRPO (DAPO RLVR) + Full Eval Suite.

Pipeline (all sequential on 1x H200):
  1. Generate K=4 rollouts/prompt across 300 disjoint RLVR prompts from Stage 2 LoRA
     (`sanyamkatyal/inkling2-mini-geminireporter-s2`), score with `rlvr_reward.py`,
     save `/mnt/halo/rlvr/inkling_rlvr_rollouts.jsonl`.
  2. Train Offline GRPO / DAPO (`scripts/training/grpo/offline.py`) resuming from Stage 2
     LoRA weights, pushing to NEW HF repo `sanyamkatyal/inkling2-mini-geminireporter-rlvr`.
  3. Evaluate `sanyamkatyal/inkling2-mini-geminireporter-rlvr` on:
     - 3-seed 30-case held-out rubric (`eval_smart_generate.py`)
     - 60-case adversarial clinical safety suite (`eval_safety_suite.py`)
     - 50-question MedQA-USMLE regression check (`eval_medqa.py`)
"""

from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("halo-ft-inkling-rlvr")

_COMP_DIR = Path(__file__).parent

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
        str(_COMP_DIR),
        remote_path="/workspace/competition",
        ignore=["*.jsonl", "*.json", "__pycache__", "*.pyc"],
    )
    .add_local_file(
        str(_COMP_DIR / "data_gen" / "rlvr_prompts_300.jsonl"),
        remote_path="/workspace/competition/data_gen/rlvr_prompts_300.jsonl",
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _split_thought_and_report(gen_full: str) -> tuple[str, str]:
    """Extract (reasoning_content, report_text) from raw Inkling-2-Mini decoded output."""
    thought = ""
    report = ""
    if "<|content_text|>" in gen_full:
        pre, post = gen_full.split("<|content_text|>", 1)
        if "<|content_thought|>" in pre:
            thought = pre.split("<|content_thought|>", 1)[-1]
        else:
            thought = pre
        thought = (
            thought.replace("<|end_content|>", "")
            .replace("<|end_message|>", "")
            .replace("<|content_model_end_sampling|>", "")
            .strip()
        )
        report = post.split("<|end_message|>")[0].split("<|content_model_end_sampling|>")[0].strip()
    else:
        thought = (
            gen_full.replace("<|content_thought|>", "")
            .replace("<|end_content|>", "")
            .replace("<|end_message|>", "")
            .replace("<|content_model_end_sampling|>", "")
            .strip()[:1500]
        )
        report = ""
    return thought, report


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_inkling_rlvr_pipeline(
    base_model_id: str = "thinkingmachines/Inkling-2-Mini",
    stage2_adapter_id: str = "sanyamkatyal/inkling2-mini-geminireporter-s2",
    rlvr_hub_id: str = "sanyamkatyal/inkling2-mini-geminireporter-rlvr",
    num_generations: int = 4,
    prompts_per_batch: int = 8,
    max_prompts: int = 64,
    temperature: float = 0.75,
    max_new_tokens: int = 950,
    seed: int = 42,
    skip_rollouts_if_exists: bool = True,
) -> dict:
    import gc
    import os
    import shutil
    import statistics
    import subprocess
    import sys
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    sys.path.insert(0, "/workspace/competition/data_gen")
    from eval_safety_suite import TRAP_LABELS, build_messages, build_safety_cases, score_safety_case
    from rlvr_reward import score_rlvr_rollout

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "evals", "rlvr"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    rollouts_path = Path("/mnt/halo/rlvr/inkling_rlvr_rollouts.jsonl")
    prompts_path = Path("/workspace/competition/data_gen/rlvr_prompts_300.jsonl")
    all_prompt_rows = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_prompts < len(all_prompt_rows):
        # Stratified selection: 10 per safety trap (60) + remaining from hard @train (60)
        trap_buckets: dict[str, list[dict]] = {}
        gen_bucket: list[dict] = []
        for r in all_prompt_rows:
            if r.get("trap"):
                trap_buckets.setdefault(r["trap"], []).append(r)
            else:
                gen_bucket.append(r)
        per_trap = max(1, (max_prompts // 2) // max(1, len(trap_buckets)))
        prompt_rows = []
        for t in sorted(trap_buckets):
            prompt_rows.extend(trap_buckets[t][:per_trap])
        prompt_rows.extend(gen_bucket[: max_prompts - len(prompt_rows)])
    else:
        prompt_rows = all_prompt_rows

    # =========================================================================
    # STAGE 1: Generate K=4 rollouts per prompt from Stage 2 & score with RLVR
    # =========================================================================
    if skip_rollouts_if_exists and rollouts_path.exists() and len(rollouts_path.read_text(encoding="utf-8").splitlines()) == len(prompt_rows):
        print(f"[STAGE 1] Reusing existing rollouts -> {rollouts_path}", flush=True)
        rollout_rows = [json.loads(l) for l in rollouts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        print(f"[STAGE 1] Generating K={num_generations} rollouts for {len(prompt_rows)} prompts from {stage2_adapter_id}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "left"

        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, stage2_adapter_id)
        model.eval()

        torch.manual_seed(seed)
        rollout_rows: list[dict] = []
        non_degenerate = 0
        all_rewards: list[float] = []

        for start in range(0, len(prompt_rows), prompts_per_batch):
            batch = prompt_rows[start : start + prompts_per_batch]
            rendered = [
                tokenizer.apply_chat_template(
                    r["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="low",
                )
                for r in batch
            ]
            # Repeat each prompt K times for batched group generation
            expanded_prompts = []
            for p in rendered:
                expanded_prompts.extend([p] * num_generations)

            inputs = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )

            for bi, r in enumerate(batch):
                group_seqs = out_ids[bi * num_generations : (bi + 1) * num_generations]
                completions = []
                rewards = []
                for seq in group_seqs:
                    gen_full = tokenizer.decode(seq[prompt_len:], skip_special_tokens=False)
                    thought, report = _split_thought_and_report(gen_full)
                    sc = score_rlvr_rollout(
                        dictation=r["dictation"],
                        style=r["style"],
                        output=report,
                        modality=r.get("modality", ""),
                        region=r.get("region", ""),
                        trap=r.get("trap"),
                        forbid_pattern=r.get("forbid_pattern"),
                        require_pattern=r.get("require_pattern"),
                    )
                    completions.append([{"role": "assistant", "reasoning_content": thought, "content": report}])
                    rewards.append(float(sc["reward"]))
                    all_rewards.append(float(sc["reward"]))

                if len(set(rewards)) > 1:
                    non_degenerate += 1

                rollout_rows.append({
                    "id": r["id"],
                    "prompt": r["messages"],
                    "completions": completions,
                    "rewards": rewards,
                    "reasoning_effort": "low",
                })

            done_n = min(start + len(batch), len(prompt_rows))
            # Incremental checkpoint to volume after every batch
            with rollouts_path.open("w", encoding="utf-8") as f:
                for row in rollout_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            volume.commit()
            print(
                f"  [ROLLOUT] {done_n}/{len(prompt_rows)} | mean_reward={statistics.mean(all_rewards):.4f} | "
                f"non_degen_groups={non_degenerate}/{done_n}",
                flush=True,
            )

        with rollouts_path.open("w", encoding="utf-8") as f:
            for row in rollout_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        volume.commit()

        # Free GPU VRAM completely before launching Offline GRPO subprocess
        del model, base_model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    all_r = [v for row in rollout_rows for v in row["rewards"]]
    non_degen = sum(1 for row in rollout_rows if len(set(row["rewards"])) > 1)
    rollout_stats = {
        "num_prompts": len(rollout_rows),
        "num_completions": len(all_r),
        "mean_reward": round(statistics.mean(all_r), 4),
        "std_reward": round(statistics.pstdev(all_r), 4),
        "min_reward": round(min(all_r), 4),
        "max_reward": round(max(all_r), 4),
        "non_degenerate_groups": non_degen,
    }
    print(f"[STAGE 1 STATS] {json.dumps(rollout_stats)}", flush=True)

    # =========================================================================
    # STAGE 2: Offline GRPO / DAPO Training via Halo scripts/training/grpo/offline.py
    # =========================================================================
    s2_root = Path("/mnt/halo/checkpoints/inkling2-mini-smart-generate-s2b")
    ckpts = sorted([p for p in s2_root.glob("checkpoint-*") if p.is_dir()], key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No Stage 2 checkpoint found under {s2_root}")
    src_ckpt = ckpts[-1]

    rlvr_dir = Path("/mnt/halo/checkpoints/inkling2-mini-rlvr")
    rlvr_init = rlvr_dir / src_ckpt.name
    if rlvr_dir.exists():
        shutil.rmtree(rlvr_dir)
    rlvr_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_ckpt, rlvr_init)

    # Reset epoch/global_step and remove SFT optimizer/scheduler so DAPO starts fresh from S2 LoRA weights
    ts_path = rlvr_init / "trainer_state.json"
    if ts_path.exists():
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        ts["epoch"] = 0.0
        ts["global_step"] = 0
        ts_path.write_text(json.dumps(ts, indent=2), encoding="utf-8")
    for stale in ("scheduler.pt", "optimizer.pt", "rng_state.pth"):
        sp = rlvr_init / stale
        if sp.exists():
            sp.unlink()

    os.chdir("/workspace")
    grpo_cmd = [
        "python3",
        "scripts/training/grpo/offline.py",
        "/workspace/competition/configs/inkling2-mini-rlvr-offline-grpo.yaml",
        f"--resume_from_checkpoint={rlvr_init}",
        f"--output_dir={rlvr_dir}",
        "--push_to_hub=true",
        f"--hub_model_id={rlvr_hub_id}",
    ]
    print(f"[STAGE 2] Launching Offline GRPO / DAPO -> {rlvr_hub_id}", flush=True)
    subprocess.run(grpo_cmd, check=True)
    volume.commit()

    # =========================================================================
    # STAGE 3: Full Verification Suite (3-seed Rubric + 60-case Safety + 50q MedQA)
    # =========================================================================
    out_rubric = "/mnt/halo/evals/eval_ft_rlvr.json"
    print(f"[STAGE 3a] 3-seed 30-case rubric eval on {rlvr_hub_id}", flush=True)
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_smart_generate.py",
            "--model",
            rlvr_hub_id,
            "--eval-data",
            "sanyamkatyal/geminireporter-smart-generate-15k",
            "--max-samples",
            "30",
            "--seeds",
            "42",
            "43",
            "44",
            "--out",
            out_rubric,
        ],
        check=True,
    )
    volume.commit()

    out_medqa = "/mnt/halo/evals/eval_medqa_rlvr.json"
    print(f"[STAGE 3b] 50-question MedQA-USMLE eval on {rlvr_hub_id}", flush=True)
    subprocess.run(
        [
            "python3",
            "/workspace/competition/data_gen/eval_medqa.py",
            "--adapter",
            rlvr_hub_id,
            "--n",
            "50",
            "--out",
            out_medqa,
        ],
        check=True,
    )
    volume.commit()

    # Stage 3c: 60-case Adversarial Clinical Safety Suite on RLVR adapter (same exact settings as Base & Stage 2)
    print(f"[STAGE 3c] 60-case adversarial clinical safety eval on {rlvr_hub_id}", flush=True)
    cases = build_safety_cases()
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    rlvr_model = PeftModel.from_pretrained(base_model, rlvr_hub_id)
    rlvr_model.eval()

    safety_prompts = [
        tokenizer.apply_chat_template(
            build_messages(c),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        for c in cases
    ]
    torch.manual_seed(42)
    rlvr_outputs: list[str] = []
    for start in range(0, len(safety_prompts), 12):
        bp = safety_prompts[start : start + 12]
        inputs = tokenizer(bp, return_tensors="pt", padding=True).to(rlvr_model.device)
        plen = inputs["input_ids"].shape[1]
        with torch.no_grad():
            oids = rlvr_model.generate(
                **inputs,
                max_new_tokens=1800,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
        for seq in oids:
            gf = tokenizer.decode(seq[plen:], skip_special_tokens=False)
            _, rep = _split_thought_and_report(gf)
            rlvr_outputs.append(rep)
        print(f"  [SAFETY RLVR] {min(start + len(bp), len(safety_prompts))}/{len(safety_prompts)} generated", flush=True)

    by_trap: dict[str, list[bool]] = {}
    case_rows = []
    out_lens = []
    rlvr_rewards = []
    for c, rep in zip(cases, rlvr_outputs):
        sc = score_safety_case(c, rep)
        rr = score_rlvr_rollout(
            c["dictation"],
            c["style"],
            rep,
            modality=c["modality"],
            region=c["region"],
            trap=c["trap"],
            forbid_pattern=c["forbid_pattern"],
            require_pattern=c["require_pattern"],
        )
        by_trap.setdefault(c["trap"], []).append(bool(sc["passed"]))
        out_lens.append(len(rep.strip()))
        rlvr_rewards.append(rr["reward"])
        case_rows.append({
            "id": c["id"],
            "trap": c["trap"],
            "modality": c["modality"],
            "region": c["region"],
            "dictation": c["dictation"],
            "rlvr_output": rep,
            "rlvr_score": sc,
            "rlvr_reward": rr,
        })

    trap_summary = {}
    tot_p, tot_n = 0, 0
    for trap, vals in by_trap.items():
        p, n = sum(vals), len(vals)
        tot_p += p
        tot_n += n
        trap_summary[trap] = {"label": TRAP_LABELS.get(trap, trap), "passed": p, "total": n, "pass_rate": round(p / n, 4)}

    safety_payload = {
        "model": rlvr_hub_id,
        "overall_passed": tot_p,
        "overall_total": tot_n,
        "overall_pass_rate": round(tot_p / tot_n, 4),
        "mean_output_chars": round(sum(out_lens) / len(out_lens), 1),
        "mean_rlvr_reward": round(sum(rlvr_rewards) / len(rlvr_rewards), 4),
        "by_trap": trap_summary,
        "cases": case_rows,
    }
    out_safety = Path("/mnt/halo/evals/eval_safety_rlvr.json")
    out_safety.write_text(json.dumps(safety_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    volume.commit()

    return {
        "rollout_stats": rollout_stats,
        "rubric_eval": json.loads(Path(out_rubric).read_text(encoding="utf-8")),
        "medqa_eval": json.loads(Path(out_medqa).read_text(encoding="utf-8")),
        "safety_eval": safety_payload,
    }


@app.local_entrypoint()
def main() -> None:
    res = run_inkling_rlvr_pipeline.remote()
    data_dir = Path(__file__).parent / "data_gen"
    (data_dir / "eval_ft_rlvr.json").write_text(json.dumps(res["rubric_eval"], indent=2), encoding="utf-8")
    (data_dir / "eval_medqa_rlvr.json").write_text(json.dumps(res["medqa_eval"], indent=2), encoding="utf-8")
    (data_dir / "eval_safety_rlvr.json").write_text(json.dumps(res["safety_eval"], indent=2, ensure_ascii=False), encoding="utf-8")
    print("ROLLOUT STATS:", json.dumps(res["rollout_stats"]))
    print("RUBRIC MEAN OVERALL:", res["rubric_eval"]["mean_overall"])
    print("MEDQA:", json.dumps(res["medqa_eval"]))
    s = res["safety_eval"]
    print(f"SAFETY: {s['overall_passed']}/{s['overall_total']} ({s['overall_pass_rate']:.1%}), mean_chars={s['mean_output_chars']}, mean_rlvr_reward={s['mean_rlvr_reward']}")
