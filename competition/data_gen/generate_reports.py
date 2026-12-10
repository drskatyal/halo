"""Generate 10k+ smart_generate reports + compact thoughts using Gemini 4 Hydrogen/Neon."""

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

from prompts_geminireporter import (
    build_user_profile_block,
    load_smart_reporting_prompt,
    sample_style,
)


def load_env_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_path = Path(r"D:\clinical_asr_pipeline\.env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("GEMINI_API_KEY not found")


def generate_one(
    client: genai.Client,
    system_prompt: str,
    item: dict,
    style: dict,
    model: str,
    thinking_level: str,
) -> dict | None:
    user_profile = build_user_profile_block(style, specialty="radiology")
    user_msg = f"{user_profile}\n\nUSER INPUT (findings & history):\n{item['dictation']}"

    for attempt in range(5):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    max_output_tokens=2048,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=thinking_level,
                        include_thoughts=True,
                    ),
                ),
            )
            cands = resp.candidates or []
            if not cands or not cands[0].content or not cands[0].content.parts:
                continue
            thoughts = []
            texts = []
            for p in cands[0].content.parts:
                if getattr(p, "thought", False):
                    if p.text:
                        thoughts.append(p.text.strip())
                elif p.text:
                    texts.append(p.text.strip())
            report_text = "\n".join(texts).strip()
            thought_text = "\n".join(thoughts).strip()
            if len(report_text) < 60:
                continue
            return {
                "id": item["id"],
                "modality": item["modality"],
                "region": item["region"],
                "style": style,
                "reasoning_effort": thinking_level.lower(),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                    {
                        "role": "assistant",
                        "reasoning_content": thought_text,
                        "content": report_text,
                    },
                ],
                "teacher_model": model,
            }
        except Exception as e:
            wait = min(30, 2 ** attempt)
            print(f"[{item['id']}] attempt {attempt+1} error: {e} — sleeping {wait}s", flush=True)
            time.sleep(wait)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dictations", default=str(Path(__file__).with_name("dictations_10k.jsonl")))
    ap.add_argument("--out", default=str(Path(__file__).with_name("smart_generate_10k.jsonl")))
    ap.add_argument("--limit", type=int, default=10250)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--model", default="models/gemini-4-hydrogen")
    ap.add_argument("--neon-ratio", type=float, default=0.15, help="Fraction of rows generated with gemini-4-neon")
    ap.add_argument("--thinking-level", default="LOW", choices=["MINIMAL", "LOW"])
    args = ap.parse_args()

    api_key = load_env_key()
    client = genai.Client(api_key=api_key)
    system_prompt = load_smart_reporting_prompt()

    dictations = [
        json.loads(line)
        for line in Path(args.dictations).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.limit]

    out_path = Path(args.out)
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
    print(f"Loaded {len(dictations)} dictations; {len(done_ids)} already generated.", flush=True)

    rng = random.Random(2026)
    jobs = []
    for item in dictations:
        style = sample_style(rng)
        model = "models/gemini-4-neon" if rng.random() < args.neon_ratio else args.model
        if item["id"] not in done_ids:
            jobs.append((item, style, model))

    lock = threading.Lock()
    completed = len(done_ids)
    t0 = time.time()

    with out_path.open("a", encoding="utf-8") as f:
        def _run(job):
            item, style, model = job
            return generate_one(client, system_prompt, item, style, model, args.thinking_level)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_run, jobs):
                if res is None:
                    continue
                with lock:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()
                    completed += 1
                    if completed % 100 == 0 or completed == len(dictations):
                        dt = time.time() - t0
                        rate = (completed - len(done_ids)) / max(1e-6, dt)
                        eta = (len(dictations) - completed) / max(1e-6, rate) / 60.0
                        print(f"Reports: {completed}/{len(dictations)} ({rate:.1f}/s, ETA {eta:.1f}m)", flush=True)

    print(f"Done! Total reports: {completed} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
