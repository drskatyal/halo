"""Submit missing IDs from dictations_10k.jsonl to Gemini Batch API and harvest into smart_generate_10k.jsonl."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from google import genai
from google.genai import types

from prompts_geminireporter import build_user_profile_block, load_smart_reporting_prompt, sample_style
from run_batch_reports import load_env_key


def main() -> None:
    base_dir = Path(__file__).parent
    out_path = base_dir / "smart_generate_10k.jsonl"
    dictations = [json.loads(l) for l in (base_dir / "dictations_10k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    done_ids = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done_ids.add(json.loads(l)["id"])

    system_prompt = load_smart_reporting_prompt()
    rng = random.Random(2026)
    meta_by_id = {}
    reqs = []
    for item in dictations:
        style = sample_style(rng)
        _ = rng.random()  # keep RNG alignment with run_batch_reports.py
        if item["id"] in done_ids:
            continue
        user_msg = f"{build_user_profile_block(style, specialty='radiology')}\n\nUSER INPUT (findings & history):\n{item['dictation']}"
        meta_by_id[item["id"]] = {"id": item["id"], "modality": item["modality"], "region": item["region"], "style": style, "user_msg": user_msg}
        reqs.append({
            "key": item["id"],
            "request": {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generation_config": {
                    "temperature": 0.2,
                    "max_output_tokens": 2048,
                    "thinking_config": {"thinking_level": "LOW", "include_thoughts": True},
                },
            },
        })

    print(f"Already done: {len(done_ids)} | Missing to submit via Batch: {len(reqs)}", flush=True)
    if not reqs:
        return

    client = genai.Client(api_key=load_env_key())
    jobs = {}
    chunk_size = 1200
    for idx in range(0, len(reqs), chunk_size):
        tag = f"backfill_{idx // chunk_size:02d}"
        tmp = base_dir / f"_tmp_{tag}.jsonl"
        with tmp.open("w", encoding="utf-8") as f:
            for r in reqs[idx : idx + chunk_size]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        uploaded = client.files.upload(file=str(tmp), config=types.UploadFileConfig(mime_type="jsonl"))
        tmp.unlink(missing_ok=True)
        job = client.batches.create(
            model="models/gemini-4-hydrogen",
            src=uploaded.name,
            config=types.CreateBatchJobConfig(display_name=f"halo_{tag}"),
        )
        jobs[tag] = job.name
        print(f"Submitted {tag}: {job.name} ({min(chunk_size, len(reqs) - idx)} reqs)", flush=True)

    done_tags = set()
    while len(done_tags) < len(jobs):
        for tag, jname in jobs.items():
            if tag in done_tags:
                continue
            j = client.batches.get(name=jname)
            st = str(j.state)
            if "SUCCEEDED" in st:
                raw = client.files.download(file=j.dest.file_name).decode("utf-8")
                kept = 0
                with out_path.open("a", encoding="utf-8") as out_f:
                    for line in raw.splitlines():
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        key = obj.get("key")
                        meta = meta_by_id.get(key)
                        cands = (obj.get("response") or {}).get("candidates") or []
                        if not meta or not cands:
                            continue
                        parts = (cands[0].get("content") or {}).get("parts") or []
                        thoughts = [p["text"].strip() for p in parts if p.get("thought") and p.get("text")]
                        texts = [p["text"].strip() for p in parts if not p.get("thought") and p.get("text")]
                        report_text = "\n".join(texts).strip()
                        if len(report_text) < 60:
                            continue
                        row = {
                            "id": meta["id"],
                            "modality": meta["modality"],
                            "region": meta["region"],
                            "style": meta["style"],
                            "reasoning_effort": "low",
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": meta["user_msg"]},
                                {"role": "assistant", "reasoning_content": "\n".join(thoughts).strip(), "content": report_text},
                            ],
                            "teacher_model": "models/gemini-4-hydrogen",
                        }
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        kept += 1
                done_tags.add(tag)
                print(f"Harvested {tag}: {kept} valid reports", flush=True)
            elif "FAILED" in st or "CANCELLED" in st:
                print(f"ERROR {tag}: {st}", flush=True)
                done_tags.add(tag)
        if len(done_tags) < len(jobs):
            time.sleep(25)

    total = sum(1 for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())
    print(f"Backfill complete! Total rows in {out_path}: {total}", flush=True)


if __name__ == "__main__":
    main()
