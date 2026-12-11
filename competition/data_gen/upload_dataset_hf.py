"""Split smart_generate_10k.jsonl into train/test and push to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import Dataset, DatasetDict


COMPACT_SYSTEM_PROMPT = (
    "You are an expert subspecialist radiologist AI assistant inside FlowRad (geminireporter). "
    "Generate a complete, sign-ready radiology report from the clinician's dictation and USER PROFILE preferences.\n"
    "Hard safety rules:\n"
    "1. ZERO HALLUCINATION: Never invent measurements, laterality, contrast agents/volumes, prior comparisons/dates, "
    "surgical history, patient sex, or series/image numbers not in the dictation.\n"
    "2. CONTENT PRESERVATION: Preserve every dictated finding, measurement, laterality, negation, prior comparison, "
    "communication, and recommendation accurately; resolve spoken self-corrections to the final stated value.\n"
    "3. MODALITY LOCK: Use strictly modality-appropriate terminology (CT attenuation, MRI signal, US echogenicity, X-ray opacity/silhouette). "
    "Never comment on intracranial vessels on non-contrast head CT; use pathology-negative phrasing for an undictated appendix.\n"
    "4. STRUCTURE & STYLE: Use bold Markdown headings (**EXAM:**, **CLINICAL HISTORY:** if dictated, **COMPARISON:**, "
    "**TECHNIQUE:**, **CONTRAST:** if applicable, **FINDINGS:**, **IMPRESSION:**) and obey every preference in USER PROFILE "
    "(writingStyle, findingsStructure, impressionStyle, pertinentNegativeDepth, recommendations, tone, locale, measurementFormat, seriesImageFormat). "
    "Output the report directly with no preamble or disclaimers."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(Path(__file__).with_name("smart_generate_10k.jsonl")))
    ap.add_argument("--repo-id", default="sanyamkatyal/geminireporter-smart-generate-15k")
    ap.add_argument("--eval-size", type=int, default=250)
    ap.add_argument("--private", action="store_true", help="Keep private while working; make public before final submission")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)

    eval_rows = rows[: args.eval_size]
    train_rows = rows[args.eval_size :]

    def to_hf_rows(items: list[dict]) -> list[dict]:
        out = []
        for r in items:
            msgs = [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                r["messages"][1],
                r["messages"][2],
            ]
            out.append({
                "id": r["id"],
                "modality": r["modality"],
                "region": r["region"],
                "reasoning_effort": r.get("reasoning_effort", "low"),
                "teacher_model": r.get("teacher_model", "models/gemini-4-hydrogen"),
                "style_json": json.dumps(r["style"], ensure_ascii=False),
                "messages": msgs,
            })
        return out

    ds = DatasetDict({
        "train": Dataset.from_list(to_hf_rows(train_rows)),
        "test": Dataset.from_list(to_hf_rows(eval_rows)),
    })
    print(ds, flush=True)
    ds.push_to_hub(args.repo_id, private=args.private)
    print(f"Pushed dataset to https://huggingface.co/datasets/{args.repo_id} (private={args.private})", flush=True)


if __name__ == "__main__":
    main()
