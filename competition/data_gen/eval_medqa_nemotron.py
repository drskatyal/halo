"""50-question MedQA (USMLE) general-capability regression check for Nemotron-3.5-Lightning."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_letter(text: str) -> str:
    m = re.search(r"(?:Answer|Final Answer|Option)\s*[:\-]?\s*\(?([A-E])\)?", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-E])\b", text.strip()[:40])
    return m2.group(1).upper() if m2 else ""


def eval_checkpoint(model_id: str, rows: list[dict], batch_size: int = 10) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False
    )
    model.eval()

    correct = 0
    total = len(rows)
    for start in range(0, total, batch_size):
        batch = rows[start : start + batch_size]
        prompts = []
        for r in batch:
            opts = r["options"]
            if isinstance(opts, dict):
                opt_str = "\n".join(f"{k}. {v}" for k, v in sorted(opts.items()))
            else:
                opt_str = "\n".join(f"{chr(65+i)}. {v}" for i, v in enumerate(opts))
            msgs = [
                {
                    "role": "system",
                    "content": "Answer the clinical multiple-choice question. Reply with 'Answer: X' where X is the single correct option letter.",
                },
                {"role": "user", "content": f"{r['question']}\n\n{opt_str}"},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        plen = inputs["input_ids"].shape[1]
        torch.manual_seed(42)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for r, seq in zip(batch, out_ids):
            g = tokenizer.decode(seq[plen:], skip_special_tokens=False).split("<|im_end|>")[0]
            if "</think>" in g:
                g = g.split("</think>")[-1]
            pred = extract_letter(g.strip())
            gold = str(r.get("answer_idx", "")).strip().upper()
            if pred == gold and gold:
                correct += 1
    del model
    torch.cuda.empty_cache()
    return {"correct": correct, "total": total, "accuracy": round(correct / max(1, total), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="eval_medqa_nemotron.json")
    args = ap.parse_args()

    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    rows = list(ds.select(range(min(args.n, len(ds)))))

    base_res = eval_checkpoint(args.base, rows)
    print("MedQA Base:", base_res, flush=True)
    ft_res = eval_checkpoint(args.finetuned, rows)
    print("MedQA Fine-Tuned:", ft_res, flush=True)

    out = {"dataset": "GBaker/MedQA-USMLE-4-options", "n": len(rows), "base": base_res, "finetuned": ft_res}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved MedQA regression check -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
