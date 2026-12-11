"""Generate 10,250 diverse, realistic radiology dictations across all modalities using Gemini."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import threading
import time
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel

from prompts_geminireporter import MODALITIES


class DictationBatch(BaseModel):
    dictations: list[str]


def load_env_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_path = Path(r"D:\clinical_asr_pipeline\.env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("GEMINI_API_KEY not found in environment or D:\\clinical_asr_pipeline\\.env")


SCENARIO_TWISTS = [
    "short terse positive-only dictation with shorthand (e.g. RUL, LLL, IV, s/p)",
    "out-of-order dictation where findings are spoken randomly across organs",
    "normal or near-normal study with only a minor incidental finding",
    "acute/emergent finding with a dictated critical-finding communication to a named clinician + time",
    "comparison study explicitly referencing a prior exam + date and interval change (stable/increased/decreased/new)",
    "dictation with a spoken self-correction (e.g. 'left, sorry right', '3 cm, no 3 mm')",
    "dictation with explicit follow-up recommendation ('consider repeat CT in 3 months') and study limitation (motion/body habitus)",
    "dictation with series/image numbers (e.g. series 4 image 87) and multiple measurements",
    "dictation where patient sex is NOT stated (gender-neutral safety test)",
    "dictation with explicit patient age, sex, clinical history, and contrast agent/volume",
]


def generate_batch(client: genai.Client, batch_id: int, mod_info: dict, twist: str, n: int = 25, model: str = "models/gemini-4-hydrogen") -> list[dict]:
    subtypes = ", ".join(mod_info["examples"])
    prompt = (
        f"Generate {n} completely distinct, realistic, de-identified radiologist voice dictations for "
        f"{mod_info['modality']} ({mod_info['region']} — covering {subtypes}).\n"
        f"Style/scenario focus for this batch: {twist}.\n"
        "Rules:\n"
        "- Write how a real radiologist actually speaks into a mic (natural clinical shorthand, varied ages/presentations, varied pathologies).\n"
        "- Do NOT write the formatted report — write ONLY the raw spoken dictation input.\n"
        "- Use realistic fictionalized/de-identified clinical details (no real patient names or real MRNs).\n"
        f"- Batch seed #{batch_id}: vary anatomy, laterality, sizes, and diagnoses across all {n} items."
    )
    for attempt in range(5):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=1.0,
                    response_mime_type="application/json",
                    response_schema=DictationBatch,
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                ),
            )
            parsed = DictationBatch.model_validate_json(resp.text)
            rows = []
            for i, d in enumerate(parsed.dictations):
                d_clean = d.strip()
                if len(d_clean) >= 15:
                    rows.append({
                        "id": f"b{batch_id:04d}_{i:02d}",
                        "modality": mod_info["modality"],
                        "region": mod_info["region"],
                        "twist": twist,
                        "dictation": d_clean,
                    })
            return rows
        except Exception as e:
            wait = min(30, 2 ** attempt)
            print(f"[batch {batch_id}] attempt {attempt+1} error: {e} — sleeping {wait}s", flush=True)
            time.sleep(wait)
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=10250)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", default="models/gemini-4-hydrogen")
    ap.add_argument("--out", default=str(Path(__file__).with_name("dictations_10k.jsonl")))
    args = ap.parse_args()

    api_key = load_env_key()
    client = genai.Client(api_key=api_key)
    out_path = Path(args.out)

    existing_batches = set()
    existing_count = 0
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing_batches.add(row["id"].split("_")[0])
                existing_count += 1
    print(f"Resuming: {existing_count} dictations already in {out_path}", flush=True)

    num_batches = (args.target + args.batch_size - 1) // args.batch_size
    rng = random.Random(42)
    jobs = []
    for b in range(num_batches):
        tag = f"b{b:04d}"
        mod_info = MODALITIES[b % len(MODALITIES)]
        twist = SCENARIO_TWISTS[(b // len(MODALITIES) + b) % len(SCENARIO_TWISTS)]
        if tag not in existing_batches:
            jobs.append((b, mod_info, twist))

    lock = threading.Lock()
    written = existing_count
    t0 = time.time()

    with out_path.open("a", encoding="utf-8") as f:
        def _run(job):
            b, mod_info, twist = job
            return generate_batch(client, b, mod_info, twist, n=args.batch_size, model=args.model)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for rows in ex.map(_run, jobs):
                if not rows:
                    continue
                with lock:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    written += len(rows)
                    if written % 500 < args.batch_size or written >= args.target:
                        dt = time.time() - t0
                        print(f"Progress: {written}/{args.target} dictations ({dt:.1f}s)", flush=True)

    print(f"Done! Total dictations written: {written} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
