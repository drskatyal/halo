"""Deterministic 3-seed evaluator for Nemotron-3.5-Lightning on geminireporter USER PROFILE reports."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

BANNED_DECLARATIVE_RE = re.compile(
    r"\b(is seen|are seen|is noted|are noted|is identified|are identified|is observed|"
    r"is appreciated|is demonstrated|is shown|is present|are present|there is|there are|"
    r"appears to be|can be seen)\b",
    re.IGNORECASE,
)

LATERALITY_WORDS = ("left", "right", "bilateral")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mm|cm)\b", re.IGNORECASE)


def extract_sections(text: str) -> dict[str, str]:
    headers = list(re.finditer(r"(?m)^\*\*([A-Z][A-Z /()-]+):\*\*", text))
    out: dict[str, str] = {}
    for i, m in enumerate(headers):
        name = m.group(1).strip().upper()
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        out[name] = text[start:end].strip()
    return out


def strip_thinking(text: str) -> str:
    clean = text.split("<|im_end|>")[0]
    if "</think>" in clean:
        clean = clean.split("</think>")[-1]
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL)
    return clean.strip()


def score_report(dictation: str, style: dict[str, Any], output: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    clean = output.strip()
    if not clean or clean.startswith("```"):
        return {
            "structure": 0.0,
            "impression_style": 0.0,
            "findings_layout": 0.0,
            "declarative_clean": 0.0,
            "recommendations_sec": 0.0,
            "plain_summary": 0.0,
            "measurement_fmt": 0.0,
            "laterality_keep": 0.0,
            "number_keep": 0.0,
            "overall": 0.0,
        }

    secs = extract_sections(clean)
    # 1. Core structure present
    has_exam = "EXAM" in secs
    has_findings = "FINDINGS" in secs
    has_imp = "IMPRESSION" in secs
    scores["structure"] = (int(has_exam) + int(has_findings) + int(has_imp)) / 3.0

    # 2. Impression style compliance
    imp_text = secs.get("IMPRESSION", "")
    imp_style = style.get("impressionStyle", "paragraphs")
    if imp_text:
        lines = [l.strip() for l in imp_text.splitlines() if l.strip()]
        if imp_style == "numbered":
            ok = sum(1 for l in lines if re.match(r"^\d+\.\s+", l)) >= 1
        elif imp_style == "bulleted":
            ok = sum(1 for l in lines if l.startswith("- ")) >= 1
        else:
            ok = not any(re.match(r"^(\d+\.|-)\s+", l) for l in lines)
        scores["impression_style"] = 1.0 if ok else 0.0
    else:
        scores["impression_style"] = 0.0

    # 3. Findings structure compliance
    f_text = secs.get("FINDINGS", "")
    fs = style.get("findingsStructure", "narrative")
    if f_text:
        bold_subs = re.findall(r"(?m)^\*\*[^*]+:\*\*[ \t]*$", f_text)
        inline_subs = re.findall(r"(?m)^\*\*[^*]+:\*\*[ \t]+\S+", f_text)
        if fs == "subheaded":
            scores["findings_layout"] = 1.0 if (len(bold_subs) >= 2 and len(inline_subs) == 0) else 0.0
        elif fs == "hybrid":
            scores["findings_layout"] = 1.0 if (len(bold_subs) + len(inline_subs)) >= 1 else 0.0
        elif fs in ("paragraph", "narrative", "organ-lines"):
            scores["findings_layout"] = 1.0 if (len(bold_subs) + len(inline_subs)) == 0 else 0.0
        else:
            scores["findings_layout"] = 1.0
    else:
        scores["findings_layout"] = 0.0

    # 4. Writing style (declarative banned filler check)
    if style.get("writingStyle") == "declarative" and f_text:
        hits = BANNED_DECLARATIVE_RE.findall(f_text)
        scores["declarative_clean"] = 1.0 if len(hits) == 0 else max(0.0, 1.0 - 0.25 * len(hits))
    else:
        scores["declarative_clean"] = 1.0

    # 5. Recommendations & Tone sections
    rec_sep = style.get("recommendations") == "separate" or style.get("sections", {}).get("recommendations", {}).get("enabled")
    if rec_sep:
        scores["recommendations_sec"] = 1.0 if "RECOMMENDATIONS" in secs else 0.5
    else:
        scores["recommendations_sec"] = 0.0 if "RECOMMENDATIONS" in secs else 1.0

    if style.get("tone") == "plain":
        scores["plain_summary"] = 1.0 if "PATIENT-FRIENDLY SUMMARY" in secs else 0.0
    else:
        scores["plain_summary"] = 1.0

    # 6. Measurement format
    mf = style.get("measurementFormat", "mm_space")
    nums = NUMBER_RE.findall(clean)
    if nums:
        if mf == "mm_no_space":
            good = sum(1 for n in nums if " " not in n)
            scores["measurement_fmt"] = good / len(nums)
        elif mf == "mm_space":
            good = sum(1 for n in nums if " " in n)
            scores["measurement_fmt"] = good / len(nums)
        else:
            scores["measurement_fmt"] = 1.0
    else:
        scores["measurement_fmt"] = 1.0

    # 7. Clinical fidelity: laterality + measurement number preservation
    d_lower = dictation.lower()
    o_lower = clean.lower()
    lat_expected = [w for w in LATERALITY_WORDS if re.search(rf"\b{w}\b", d_lower)]
    if lat_expected:
        scores["laterality_keep"] = sum(1 for w in lat_expected if re.search(rf"\b{w}\b", o_lower)) / len(lat_expected)
    else:
        scores["laterality_keep"] = 1.0

    d_nums = re.findall(r"\b\d+(?:\.\d+)?\b", dictation)
    if d_nums:
        scores["number_keep"] = sum(1 for n in d_nums if n in clean) / len(d_nums)
    else:
        scores["number_keep"] = 1.0

    scores["overall"] = sum(scores.values()) / len(scores)
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local checkpoint path")
    ap.add_argument("--eval-data", default="sanyamkatyal/geminireporter-smart-generate-15k")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--max-samples", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=1400)
    ap.add_argument("--save-generations", type=int, default=0, help="Save first N seed-0 generations for qualitative comparison")
    ap.add_argument("--out", default="eval_nemotron.json")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if Path(args.eval_data).exists():
        rows = [json.loads(l) for l in Path(args.eval_data).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        ds = load_dataset(args.eval_data, split="test")
        rows = list(ds)
    rows = rows[: args.max_samples]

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

    seed_results = []
    saved_samples: list[dict[str, Any]] = []
    for seed_idx, seed in enumerate(args.seeds):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        agg: dict[str, list[float]] = {}
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    r["messages"][:2],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r in batch
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for idx_in_batch, (row, seq) in enumerate(zip(batch, out_ids)):
                gen_full = tokenizer.decode(seq[prompt_len:], skip_special_tokens=False)
                gen = strip_thinking(gen_full)
                user_text = row["messages"][1]["content"]
                dictation = user_text.split("USER INPUT (findings & history):\n")[-1]
                style_obj = row["style"] if "style" in row else json.loads(row["style_json"])
                sc = score_report(dictation, style_obj, gen)
                for k, v in sc.items():
                    agg.setdefault(k, []).append(v)
                if seed_idx == 0 and args.save_generations > 0 and (start + idx_in_batch) < args.save_generations:
                    saved_samples.append(
                        {
                            "index": start + idx_in_batch,
                            "modality": row.get("modality", ""),
                            "style": style_obj,
                            "dictation": dictation,
                            "output": gen,
                            "scores": {k: round(v, 4) for k, v in sc.items()},
                        }
                    )
            done_n = min(start + len(batch), len(rows))
            print(f"  [seed {seed}] {done_n}/{len(rows)} overall={sum(agg['overall'])/len(agg['overall']):.4f}", flush=True)

        summary = {k: round(sum(v) / len(v), 4) for k, v in agg.items()}
        seed_results.append({"seed": seed, "metrics": summary})
        print(f"Seed {seed}: {summary}", flush=True)

    mean_metrics = {}
    for k in seed_results[0]["metrics"]:
        mean_metrics[k] = round(sum(s["metrics"][k] for s in seed_results) / len(seed_results), 4)

    out_obj: dict[str, Any] = {
        "model": args.model,
        "samples": len(rows),
        "mean_overall": mean_metrics["overall"],
        "mean_metrics": mean_metrics,
        "seeds": seed_results,
    }
    if saved_samples:
        out_obj["sample_generations"] = saved_samples
    Path(args.out).write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FINAL mean_overall={mean_metrics['overall']} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
