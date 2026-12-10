"""Submit and harvest 10,250 smart_generate teacher reports via Gemini Batch API."""

from __future__ import annotations

import argparse
import json
import os
import random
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dictations", default=str(Path(__file__).with_name("dictations_10k.jsonl")))
    ap.add_argument("--out", default=str(Path(__file__).with_name("smart_generate_10k.jsonl")))
    ap.add_argument("--state", default=str(Path(__file__).with_name("batch_state.json")))
    ap.add_argument("--limit", type=int, default=10250)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--neon-ratio", type=float, default=0.15)
    ap.add_argument("--thinking-level", default="LOW", choices=["MINIMAL", "LOW"])
    args = ap.parse_args()

    client = genai.Client(api_key=load_env_key())
    system_prompt = load_smart_reporting_prompt()
    dictations = [
        json.loads(l)
        for l in Path(args.dictations).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ][: args.limit]

    rng = random.Random(2026)
    meta_by_id: dict[str, dict] = {}
    hydrogen_reqs = []
    neon_reqs = []

    for item in dictations:
        style = sample_style(rng)
        use_neon = rng.random() < args.neon_ratio
        model_id = "models/gemini-4-neon" if use_neon else "models/gemini-4-hydrogen"
        user_profile = build_user_profile_block(style, specialty="radiology")
        user_msg = f"{user_profile}\n\nUSER INPUT (findings & history):\n{item['dictation']}"
        meta_by_id[item["id"]] = {
            "id": item["id"],
            "modality": item["modality"],
            "region": item["region"],
            "style": style,
            "user_msg": user_msg,
            "teacher_model": model_id,
            "reasoning_effort": args.thinking_level.lower(),
        }
        req_obj = {
            "key": item["id"],
            "request": {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generation_config": {
                    "temperature": 0.2,
                    "max_output_tokens": 2048,
                    "thinking_config": {
                        "thinking_level": args.thinking_level,
                        "include_thoughts": True,
                    },
                },
            },
        }
        if use_neon:
            neon_reqs.append(req_obj)
        else:
            hydrogen_reqs.append(req_obj)

    state_path = Path(args.state)
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"jobs": {}, "harvested": []}

    def submit_group(reqs: list[dict], model_name: str, prefix: str) -> None:
        for idx in range(0, len(reqs), args.chunk_size):
            tag = f"{prefix}_{idx // args.chunk_size:02d}"
            if tag in state["jobs"]:
                continue
            chunk = reqs[idx : idx + args.chunk_size]
            tmp_jsonl = Path(__file__).with_name(f"_tmp_{tag}.jsonl")
            with tmp_jsonl.open("w", encoding="utf-8") as f:
                for r in chunk:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            uploaded = client.files.upload(file=str(tmp_jsonl), config=types.UploadFileConfig(mime_type="jsonl"))
            tmp_jsonl.unlink(missing_ok=True)
            job = client.batches.create(
                model=model_name,
                src=uploaded.name,
                config=types.CreateBatchJobConfig(display_name=f"halo_{tag}"),
            )
            state["jobs"][tag] = {"name": job.name, "model": model_name, "count": len(chunk), "done": False}
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"Submitted {tag}: {job.name} ({len(chunk)} reqs, {model_name})", flush=True)

    submit_group(hydrogen_reqs, "models/gemini-4-hydrogen", "h2")
    submit_group(neon_reqs, "models/gemini-4-neon", "neon")

    out_path = Path(args.out)
    harvested_tags = set(state.get("harvested", []))

    while len(harvested_tags) < len(state["jobs"]):
        pending = 0
        for tag, info in state["jobs"].items():
            if tag in harvested_tags:
                continue
            job = client.batches.get(name=info["name"])
            st = str(job.state)
            if "SUCCEEDED" in st:
                print(f"Harvesting {tag} ({info['name']})...", flush=True)
                dest_file = job.dest.file_name
                raw_bytes = client.files.download(file=dest_file)
                kept = 0
                with out_path.open("a", encoding="utf-8") as out_f:
                    for line in raw_bytes.decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        key = obj.get("key")
                        meta = meta_by_id.get(key)
                        resp = obj.get("response") or {}
                        cands = resp.get("candidates") or []
                        if not meta or not cands:
                            continue
                        parts = (cands[0].get("content") or {}).get("parts") or []
                        thoughts = [p["text"].strip() for p in parts if p.get("thought") and p.get("text")]
                        texts = [p["text"].strip() for p in parts if not p.get("thought") and p.get("text")]
                        report_text = "\n".join(texts).strip()
                        thought_text = "\n".join(thoughts).strip()
                        if len(report_text) < 60:
                            continue
                        row = {
                            "id": meta["id"],
                            "modality": meta["modality"],
                            "region": meta["region"],
                            "style": meta["style"],
                            "reasoning_effort": meta["reasoning_effort"],
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": meta["user_msg"]},
                                {
                                    "role": "assistant",
                                    "reasoning_content": thought_text,
                                    "content": report_text,
                                },
                            ],
                            "teacher_model": meta["teacher_model"],
                        }
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        kept += 1
                harvested_tags.add(tag)
                state["harvested"] = sorted(harvested_tags)
                state["jobs"][tag]["done"] = True
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                print(f"Harvested {tag}: {kept} valid reports", flush=True)
            elif "FAILED" in st or "CANCELLED" in st:
                print(f"ERROR: {tag} ended in state {st}", flush=True)
                harvested_tags.add(tag)
            else:
                pending += 1
        if pending > 0:
            print(f"Waiting on {pending} batch jobs... (sleeping 30s)", flush=True)
            time.sleep(30)

    print(f"All batch jobs finished -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
