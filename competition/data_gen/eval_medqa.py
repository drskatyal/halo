"""50-question MedQA (USMLE) general-capability regression check: Base vs Fine-Tuned Inkling-2-Mini."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer


def extract_letter(text: str) -> str:
    m = re.search(r"(?:Answer|Final Answer|Option)\s*[:\-]?\s*\(?([A-E])\)?", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-E])\b", text.strip()[:40])
    return m2.group(1).upper() if m2 else ""


def eval_model(model, tokenizer, rows: list[dict], batch_size: int = 10) -> dict:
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
                {"role": "system", "content": "Answer the clinical multiple-choice question. Reply with 'Answer: X' where X is the single correct option letter."},
                {"role": "user", "content": f"{r['question']}\n\n{opt_str}"},
            ]
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low"))
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        plen = inputs["input_ids"].shape[1]
        torch.manual_seed(42)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for r, seq in zip(batch, out_ids):
            g = tokenizer.decode(seq[plen:], skip_special_tokens=False)
            g = g.split("<|content_text|>")[-1] if "<|content_text|>" in g else g
            g = g.split("<|end_message|>")[0].split("<|content_model_end_sampling|>")[0].strip()
            pred = extract_letter(g)
            gold = str(r.get("answer_idx", "")).strip().upper()
            if pred == gold and gold:
                correct += 1
    return {"correct": correct, "total": total, "accuracy": round(correct / max(1, total), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="eval_medqa.json")
    args = ap.parse_args()

    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    rows = list(ds.select(range(min(args.n, len(ds)))))

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = AutoModelForImageTextToText.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    base_model.eval()
    base_res = eval_model(base_model, tokenizer, rows)
    print("MedQA Base:", base_res, flush=True)

    ft_model = PeftModel.from_pretrained(base_model, args.adapter)
    ft_model.eval()
    ft_res = eval_model(ft_model, tokenizer, rows)
    print("MedQA Fine-Tuned:", ft_res, flush=True)

    out = {"dataset": "GBaker/MedQA-USMLE-4-options", "n": len(rows), "base": base_res, "finetuned": ft_res}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved MedQA regression check -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
