"""Deterministic multimodal evaluator for MedGemma-2-26B-A4B (Base vs Stage 1 SFT vs Stage 2 RLVR/SMPO).

Evaluates on the strictly held-out `test` split of `sanyamkatyal/medgemma2-radiology-vision-audit`:
  - Task A: Real Radiology Visual QA (240 held-out: 120 VQA-RAD + 120 SLAKE)
  - Task B: 4-Class Adversarial Vision-vs-Dictation Clinical Audit (160 held-out: 40/class)

100% deterministic metrics (exact match, token-F1, 4-class accuracy & macro-F1, format compliance).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

from gemma_verifier import (
    AUDIT_CLASSES,
    SYSTEM_PROMPT,
    compute_macro_f1,
    score_row,
)


def render_vlm_prompt(processor: Any, user_text: str) -> str:
    """Render a Gemma 4 VLM prompt with a single image placeholder and generation prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def generate_batch(
    model: Any,
    processor: Any,
    prompts: list[str],
    images: list[Any],
    max_new_tokens: int = 320,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> list[str]:
    # Gemma 4 reads a flat list as one text's images and refuses a batch; wrap each row's image in a list.
    nested_images = [img if isinstance(img, list) else [img] for img in images]
    inputs = processor(
        text=prompts,
        images=nested_images,
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kwargs)

    gen_only = out_ids[:, input_len:]
    return processor.batch_decode(gen_only, skip_special_tokens=True)


def aggregate_metrics(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall_reward = sum(r["score"]["reward"] for r in scored_rows) / max(len(scored_rows), 1)

    vqa_rows = [r for r in scored_rows if r["task"] == "vqa_radiology"]
    audit_rows = [r for r in scored_rows if r["task"] == "vision_dictation_audit"]

    # Task A metrics
    vqa_closed = [r for r in vqa_rows if r["answer_type"] == "CLOSED"]
    vqa_open = [r for r in vqa_rows if r["answer_type"] == "OPEN"]

    def _mean(lst: list[dict], key: str) -> float:
        return round(sum(x["score"][key] for x in lst) / max(len(lst), 1), 4)

    vqa_by_source: dict[str, dict[str, Any]] = {}
    for src in sorted({r["source"] for r in vqa_rows}):
        sub = [r for r in vqa_rows if r["source"] == src]
        vqa_by_source[src] = {
            "n": len(sub),
            "accuracy": _mean(sub, "correct"),
            "exact_match": _mean(sub, "exact_match"),
            "token_f1": _mean(sub, "token_f1"),
            "format_ok": _mean(sub, "format_ok"),
            "mean_reward": _mean(sub, "reward"),
        }

    vqa_summary = {
        "n": len(vqa_rows),
        "overall_accuracy": _mean(vqa_rows, "correct"),
        "exact_match": _mean(vqa_rows, "exact_match"),
        "closed_n": len(vqa_closed),
        "closed_accuracy": _mean(vqa_closed, "correct"),
        "open_n": len(vqa_open),
        "open_accuracy": _mean(vqa_open, "correct"),
        "open_token_f1": _mean(vqa_open, "token_f1"),
        "format_ok": _mean(vqa_rows, "format_ok"),
        "mean_reward": _mean(vqa_rows, "reward"),
        "by_source": vqa_by_source,
    }

    # Task B metrics (4-class audit)
    y_true = [r["score"]["gold_verdict"] for r in audit_rows]
    y_pred = [r["score"]["pred_verdict"] for r in audit_rows]
    f1_report = compute_macro_f1(y_true, y_pred, AUDIT_CLASSES)

    audit_summary = {
        "n": len(audit_rows),
        "accuracy": f1_report["accuracy"],
        "macro_f1": f1_report["macro_f1"],
        "format_ok": _mean(audit_rows, "format_ok"),
        "grounding_score": _mean(audit_rows, "grounding_score"),
        "mean_reward": _mean(audit_rows, "reward"),
        "invalid_verdict_count": sum(1 for p in y_pred if p == "INVALID"),
        "per_class": f1_report["per_class"],
    }

    return {
        "n_total": len(scored_rows),
        "overall_verifier_score": round(overall_reward, 4),
        "task_a_vqa": vqa_summary,
        "task_b_audit": audit_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path")
    parser.add_argument("--eval-data", default="sanyamkatyal/medgemma2-radiology-vision-audit")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = evaluate full split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--save-generations", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading dataset {args.eval_data} [{args.split}]...", flush=True)
    ds = load_dataset(args.eval_data, split=args.split)
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    print(f"Evaluating {len(ds)} held-out multimodal examples on {args.model}...", flush=True)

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

    scored_rows: list[dict[str, Any]] = []
    n = len(ds)
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch = [ds[i] for i in range(start, end)]
        prompts = []
        images = []
        for row in batch:
            user_msg = next(m["content"] for m in row["prompt"] if m["role"] == "user")
            prompts.append(render_vlm_prompt(processor, user_msg))
            images.append(row["images"][0].convert("RGB"))

        outputs = generate_batch(
            model=model,
            processor=processor,
            prompts=prompts,
            images=images,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

        for row, resp in zip(batch, outputs):
            sc = score_row(resp, row)
            scored_rows.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "task": row["task"],
                    "answer_type": row["answer_type"],
                    "gold_answer": row["gold_answer"],
                    "gold_verdict": row["gold_verdict"],
                    "response": resp,
                    "score": sc,
                }
            )
        if (end % (args.batch_size * 5) == 0) or end == n:
            cur_acc = sum(
                r["score"].get("correct", r["score"].get("verdict_correct", 0.0)) for r in scored_rows
            ) / len(scored_rows)
            print(f"  [{end}/{n}] running_primary_acc={cur_acc:.4f} ({time.time() - t0:.1f}s)", flush=True)

    metrics = aggregate_metrics(scored_rows)
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    # Save balanced sample generations (half Task A, half Task B)
    vqa_samples = [r for r in scored_rows if r["task"] == "vqa_radiology"][: args.save_generations // 2]
    audit_samples = [r for r in scored_rows if r["task"] == "vision_dictation_audit"][: args.save_generations // 2]

    result = {
        "model": args.model,
        "eval_data": args.eval_data,
        "split": args.split,
        "elapsed_min": elapsed_min,
        "metrics": metrics,
        "sample_generations": vqa_samples + audit_samples,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
