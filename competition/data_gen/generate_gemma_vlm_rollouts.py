"""Stage 2 On-Policy Multimodal Rollout Generator + Deterministic Verifier Pair Builder for VLM-SMPO.

Loads the folded BF16 Stage 1 SFT checkpoint (`Gemma4ForConditionalGeneration`) on 1x H200,
generates K=4 on-policy multimodal rollouts per prompt on the strictly disjoint `rlvr_prompts`
split of `sanyamkatyal/medgemma2-radiology-vision-audit`, scores every rollout with
`gemma_verifier.score_row()`, and constructs verified `(images, prompt, chosen, rejected)`
preference pairs for Halo's EP=8 VLM-SMPO (`scripts/training/preference/smpo.py`).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value, load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

from eval_gemma_vlm import generate_batch, render_vlm_prompt
from gemma_verifier import SYSTEM_PROMPT, score_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Folded BF16 Stage 1 SFT checkpoint path or HF ID")
    parser.add_argument("--dataset", default="sanyamkatyal/medgemma2-radiology-vision-audit")
    parser.add_argument("--split", default="rlvr_prompts")
    parser.add_argument("--k", type=int, default=4, help="On-policy rollouts per prompt")
    parser.add_argument("--batch-size", type=int, default=4, help="Prompts per batch (effective batch = batch_size * k)")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--min-chosen-reward", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="/mnt/halo/data/medgemma2_vlm_smpo_pairs")
    parser.add_argument("--stats-out", default="/mnt/halo/evals/gemma_rollout_stats.json")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    print(f"Loading disjoint RLVR prompt pool {args.dataset} [{args.split}]...", flush=True)
    ds = load_dataset(args.dataset, split=args.split)
    print(f"Loaded {len(ds)} unique-image RLVR prompts. Generating K={args.k} rollouts each...", flush=True)

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()

    all_rewards: list[float] = []
    pair_rows: list[dict[str, Any]] = []
    non_degenerate = 0
    pure_on_policy_pairs = 0
    hard_failure_gold_pairs = 0
    task_pair_counts: Counter[str] = Counter()

    n = len(ds)
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch = [ds[i] for i in range(start, end)]

        rep_prompts: list[str] = []
        rep_images: list[Any] = []
        for row in batch:
            user_msg = next(m["content"] for m in row["prompt"] if m["role"] == "user")
            rendered = render_vlm_prompt(processor, user_msg)
            img = row["images"][0].convert("RGB")
            for _ in range(args.k):
                rep_prompts.append(rendered)
                rep_images.append(img)

        outputs = generate_batch(
            model=model,
            processor=processor,
            prompts=rep_prompts,
            images=rep_images,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        for bi, row in enumerate(batch):
            group_resps = outputs[bi * args.k : (bi + 1) * args.k]
            scored = [(score_row(r, row)["reward"], r.strip()) for r in group_resps]
            rewards = [s[0] for s in scored]
            all_rewards.extend(rewards)

            scored_sorted = sorted(scored, key=lambda x: x[0])
            worst_r, worst_txt = scored_sorted[0]
            best_r, best_txt = scored_sorted[-1]

            if not worst_txt:
                continue

            user_msg = next(m["content"] for m in row["prompt"] if m["role"] == "user")
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]

            if (best_r - worst_r) >= args.min_margin and best_r >= args.min_chosen_reward and best_txt:
                non_degenerate += 1
                pure_on_policy_pairs += 1
                task_pair_counts[row["task"]] += 1
                pair_rows.append(
                    {
                        "id": row["id"],
                        "task": row["task"],
                        "pair_source": "on_policy",
                        "chosen_reward": float(best_r),
                        "rejected_reward": float(worst_r),
                        "images": [row["images"][0].convert("RGB")],
                        "prompt": prompt_msgs,
                        "chosen": [{"role": "assistant", "content": best_txt}],
                        "rejected": [{"role": "assistant", "content": worst_txt}],
                    }
                )
            elif best_r < args.min_chosen_reward:
                # All K=4 on-policy rollouts failed the verifier: contrast the verified gold target
                # against the model's own on-policy failure so hard vision-audit errors are corrected!
                gold_txt = next(m["content"] for m in row["prompt"] if m["role"] == "assistant")
                if gold_txt and worst_txt and gold_txt != worst_txt:
                    hard_failure_gold_pairs += 1
                    task_pair_counts[row["task"]] += 1
                    pair_rows.append(
                        {
                            "id": row["id"],
                            "task": row["task"],
                            "pair_source": "on_policy_failure_vs_gold",
                            "chosen_reward": 1.0,
                            "rejected_reward": float(worst_r),
                            "images": [row["images"][0].convert("RGB")],
                            "prompt": prompt_msgs,
                            "chosen": [{"role": "assistant", "content": gold_txt}],
                            "rejected": [{"role": "assistant", "content": worst_txt}],
                        }
                    )

        if (end % (args.batch_size * 5) == 0) or end == n:
            print(
                f"  [{end}/{n}] rollouts={len(all_rewards)} mean_r={statistics.mean(all_rewards):.4f} "
                f"pairs={len(pair_rows)} (on_policy={pure_on_policy_pairs}, hard_fail={hard_failure_gold_pairs})",
                flush=True,
            )

    rng.shuffle(pair_rows)
    n_test = max(16, int(round(len(pair_rows) * 0.1)))
    test_pairs = pair_rows[:n_test]
    train_pairs = pair_rows[n_test:]

    features = Features(
        {
            "id": Value("string"),
            "task": Value("string"),
            "pair_source": Value("string"),
            "chosen_reward": Value("float32"),
            "rejected_reward": Value("float32"),
            "images": [HFImage()],
            "prompt": [{"role": Value("string"), "content": Value("string")}],
            "chosen": [{"role": Value("string"), "content": Value("string")}],
            "rejected": [{"role": Value("string"), "content": Value("string")}],
        }
    )

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_pairs, features=features),
            "test": Dataset.from_list(test_pairs, features=features),
        }
    )
    out_path = Path(args.out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_path))

    stats = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "num_prompts": n,
        "k": args.k,
        "total_rollouts": len(all_rewards),
        "mean_reward": round(statistics.mean(all_rewards), 4) if all_rewards else 0.0,
        "std_reward": round(statistics.stdev(all_rewards), 4) if len(all_rewards) > 1 else 0.0,
        "non_degenerate_on_policy_groups": non_degenerate,
        "pure_on_policy_pairs": pure_on_policy_pairs,
        "hard_failure_gold_pairs": hard_failure_gold_pairs,
        "total_pairs": len(pair_rows),
        "train_pairs": len(train_pairs),
        "test_pairs": len(test_pairs),
        "pairs_by_task": dict(task_pair_counts),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "out_dir": str(out_path),
    }
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== ROLLOUT & PAIR STATS ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
