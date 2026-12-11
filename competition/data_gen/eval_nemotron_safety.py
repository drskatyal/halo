"""Run the 60-case Adversarial Clinical Safety Stress-Test on Nemotron-3.5-Lightning checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_nemotron import strip_thinking
from eval_safety_suite import build_messages, build_safety_cases, score_safety_case, summarize_results


def eval_checkpoint_safety(model_id: str, cases: list[dict], batch_size: int = 10, max_new_tokens: int = 1400) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.eval()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    graded: list[dict] = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                build_messages(c),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for c in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        plen = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for c, seq in zip(batch, out_ids):
            raw = tokenizer.decode(seq[plen:], skip_special_tokens=False)
            gen = strip_thinking(raw)
            sc = score_safety_case(c, gen)
            graded.append({"id": c["id"], "trap": c["trap"], "res_score": sc, "output": gen, "char_len": len(gen)})
        print(f"  [{model_id}] {len(graded)}/{len(cases)}", flush=True)

    summary = summarize_results(graded, "res")
    summary["mean_chars"] = round(sum(r["char_len"] for r in graded) / max(1, len(graded)), 1)
    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    del model
    torch.cuda.empty_cache()
    return {"model": model_id, "summary": summary, "cases": graded}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="List of model IDs or local paths to evaluate")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--out", default="eval_nemotron_safety.json")
    args = ap.parse_args()

    cases = build_safety_cases()
    results = {}
    for m in args.models:
        r = eval_checkpoint_safety(m, cases, batch_size=args.batch_size)
        results[m] = r
        print(f"SAFETY [{m}]: {r['summary']}", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
