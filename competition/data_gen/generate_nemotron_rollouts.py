"""Generate K=4 offline GRPO rollouts from Nemotron-3.5-Lightning SFT and score with rlvr_reward.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_nemotron import strip_thinking
from rlvr_reward import score_rlvr_rollout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local SFT checkpoint path or HF repo ID")
    ap.add_argument("--prompts", default="competition/data_gen/rlvr_prompts_300.jsonl")
    ap.add_argument("--k", type=int, default=4, help="Completions per prompt")
    ap.add_argument("--stratified-n", type=int, default=120, help="Stratified subset size (0 = all)")
    ap.add_argument("--batch-size", type=int, default=16, help="Number of prompt-completion items per generate call")
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="Output JSONL for Halo OfflineGRPOTrainer")
    ap.add_argument("--stats-out", default="", help="Optional summary JSON path")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.stratified_n and 0 < args.stratified_n < len(rows):
        by_trap: dict[str, list[dict]] = {}
        general: list[dict] = []
        for r in rows:
            t = r.get("trap")
            if t:
                by_trap.setdefault(t, []).append(r)
            else:
                general.append(r)
        per_trap = max(1, (args.stratified_n // 2) // max(1, len(by_trap)))
        selected: list[dict] = []
        for t in sorted(by_trap):
            selected.extend(by_trap[t][:per_trap])
        rem = args.stratified_n - len(selected)
        selected.extend(general[: max(0, rem)])
        rows = selected
    print(f"Loaded {len(rows)} prompts from {args.prompts}; K={args.k} ({len(rows)*args.k} rollouts)", flush=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.eval()

    # Build flat list of (row_idx, k_idx) so we can batch efficiently across prompts
    tasks: list[tuple[int, int, str]] = []
    for idx, r in enumerate(rows):
        prompt_str = tokenizer.apply_chat_template(
            r["messages"][:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for ki in range(args.k):
            tasks.append((idx, ki, prompt_str))

    completions_by_row: list[list[str]] = [[""] * args.k for _ in range(len(rows))]
    rewards_by_row: list[list[float]] = [[0.0] * args.k for _ in range(len(rows))]
    safety_pass_count = 0
    total_rollouts = 0

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start : start + args.batch_size]
        prompts_batch = [t[2] for t in batch]
        inputs = tokenizer(prompts_batch, return_tensors="pt", padding=True).to(model.device)
        plen = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for (r_idx, k_idx, _), seq in zip(batch, out_ids):
            raw = tokenizer.decode(seq[plen:], skip_special_tokens=False)
            gen = strip_thinking(raw)
            r = rows[r_idx]
            scored = score_rlvr_rollout(
                dictation=r["dictation"],
                style=r["style"],
                output=gen,
                modality=r.get("modality", ""),
                region=r.get("region", ""),
                trap=r.get("trap"),
                forbid_pattern=r.get("forbid_pattern"),
                require_pattern=r.get("require_pattern"),
            )
            completions_by_row[r_idx][k_idx] = gen
            rewards_by_row[r_idx][k_idx] = float(scored["reward"])
            if scored["safety_passed"]:
                safety_pass_count += 1
            total_rollouts += 1

        if (start // args.batch_size + 1) % 10 == 0 or start + len(batch) >= len(tasks):
            elapsed = (time.time() - t0) / 60.0
            print(
                f"  Rollouts {total_rollouts}/{len(tasks)} | safety_pass={safety_pass_count}/{total_rollouts} | {elapsed:.1f} min",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    non_degen = 0
    all_rewards: list[float] = []
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, r in enumerate(rows):
            comps = [[{"role": "assistant", "content": c}] for c in completions_by_row[idx]]
            rews = rewards_by_row[idx]
            all_rewards.extend(rews)
            if max(rews) - min(rews) > 1e-6:
                non_degen += 1
            rec = {
                "prompt": r["messages"][:2],
                "completions": comps,
                "rewards": rews,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "model": args.model,
        "prompts": len(rows),
        "k": args.k,
        "total_rollouts": total_rollouts,
        "non_degenerate_groups": non_degen,
        "degenerate_groups": len(rows) - non_degen,
        "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "safety_pass_rate": round(safety_pass_count / max(1, total_rollouts), 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "out": str(out_path),
    }
    print("ROLLOUT STATS:", json.dumps(stats, indent=2), flush=True)
    if args.stats_out:
        Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
