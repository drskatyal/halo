"""Generate 5,000 additional dictations + Gemini Batch reports for granular MSK, niche modalities, and normal studies."""

from __future__ import annotations

import concurrent.futures
import json
import random
import threading
import time
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel

from prompts_geminireporter import build_user_profile_block, load_smart_reporting_prompt, sample_style
from run_batch_reports import load_env_key


class DictationBatch(BaseModel):
    dictations: list[str]


TOPUP_BUCKETS = [
    ("MRI", "MSK Upper Extremity", "MRI finger, MRI thumb, MRI hand, MRI wrist (TFCC, scaphoid, carpal tunnel), MRI forearm, MRI elbow, MRI shoulder (rotator cuff, labrum)"),
    ("MRI", "MSK Lower Extremity", "MRI hip (labrum, AVN), MRI thigh, MRI knee (ACL, meniscus, cartilage), MRI ankle (ATFL, Achilles), MRI foot, MRI toes / plantar plate, MRI SI joints"),
    ("X-Ray / US", "MSK & Trauma", "X-ray finger/thumb/hand/wrist/scaphoid, X-ray elbow/shoulder/clavicle, X-ray hip/pelvis/knee/ankle/foot/calcaneus, MSK ultrasound shoulder/Achilles/ganglion"),
    ("Ultrasound", "OB/GYN & Fetal", "1st trimester dating US, 2nd trimester fetal anomaly scan, 3rd trimester growth/BPP/Doppler, transvaginal pelvic US (fibroids, ovarian cyst, ectopic)"),
    ("Pediatric", "Pediatric Radiology", "Neonatal cranial US, pediatric hip US (DDH), pyloric stenosis US, intussusception US, pediatric CXR, left hand/wrist bone age X-ray, pediatric spine/brain"),
    ("Nuclear Med / Cardiac MRI", "Nuclear Med & Cardiac", "Cardiac MRI (myocarditis, LGE viability, HCM), V/Q lung scan, HIDA hepatobiliary scan, whole-body bone scan, thyroid uptake scan, MAG3 renal scan"),
    ("Fluoroscopy / IR / DEXA", "Fluoro & Interventional", "Barium swallow / esophagram, upper GI series, hysterosalpingogram (HSG), CT-guided biopsy / abscess drain / PICC line / nephrostomy procedure note, DEXA scan"),
]

TOPUP_TWISTS = [
    "completely NORMAL / UNREMARKABLE study with minimal terse dictation (e.g. 'MRI right thumb, normal' or 'X-ray left wrist, no fracture')",
    "completely NORMAL / UNREMARKABLE study with brief clinical history (e.g. '28M wrist pain after fall, rule out scaphoid fracture, normal')",
    "single focal pathology with detailed anatomical landmarks and measurements",
    "multi-structure injury / complex sports or degenerative pathology",
    "comparison with prior study + follow-up recommendation or limitation",
]


def gen_dictation_batch(client: genai.Client, b: int, mod: str, region: str, examples: str, twist: str) -> list[dict]:
    prompt = (
        f"Generate 25 completely distinct, realistic, de-identified radiologist voice dictations for "
        f"{mod} ({region} — covering {examples}).\n"
        f"Scenario focus: {twist}.\n"
        "Rules:\n"
        "- Write ONLY the raw spoken dictation input (not the formatted report).\n"
        "- Include realistic laterality (left/right/bilateral) and specific digits/joints/structures when applicable.\n"
        "- Keep all details de-identified/fictionalized.\n"
        f"- Batch seed #{b}: vary anatomy, age, sex, and findings across all 25 items."
    )
    for attempt in range(5):
        try:
            resp = client.models.generate_content(
                model="models/gemini-4-hydrogen",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=1.0,
                    response_mime_type="application/json",
                    response_schema=DictationBatch,
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                ),
            )
            parsed = DictationBatch.model_validate_json(resp.text)
            return [
                {"id": f"t{b:04d}_{i:02d}", "modality": mod, "region": region, "twist": twist, "dictation": d.strip()}
                for i, d in enumerate(parsed.dictations)
                if len(d.strip()) >= 12
            ]
        except Exception as e:
            time.sleep(min(20, 2 ** attempt))
    return []


def main() -> None:
    base_dir = Path(__file__).parent
    dict_path = base_dir / "dictations_topup_5k.jsonl"
    out_path = base_dir / "smart_generate_10k.jsonl"

    client = genai.Client(api_key=load_env_key())

    # Step 1: Generate 5,000 dictations (200 batches of 25)
    existing_batches = set()
    if dict_path.exists():
        for l in dict_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                existing_batches.add(json.loads(l)["id"].split("_")[0])

    jobs = []
    for b in range(200):
        tag = f"t{b:04d}"
        if tag in existing_batches:
            continue
        mod, reg, exs = TOPUP_BUCKETS[b % len(TOPUP_BUCKETS)]
        # ~30% normal studies
        twist = TOPUP_TWISTS[b % 2] if (b % 10 < 3) else TOPUP_TWISTS[2 + (b % 3)]
        jobs.append((b, mod, reg, exs, twist))

    lock = threading.Lock()
    count = len(existing_batches) * 25
    if jobs:
        with dict_path.open("a", encoding="utf-8") as f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
                for rows in ex.map(lambda j: gen_dictation_batch(client, *j), jobs):
                    if not rows:
                        continue
                    with lock:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                        count += len(rows)
                        if count % 500 < 25:
                            print(f"Topup dictations: {count}/5000", flush=True)

    dictations = [json.loads(l) for l in dict_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Total topup dictations ready: {len(dictations)}", flush=True)

    # Step 2: Submit to Gemini Batch API
    done_ids = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    system_prompt = load_smart_reporting_prompt()
    rng = random.Random(9999)
    meta_by_id = {}
    reqs = []
    for item in dictations:
        style = sample_style(rng)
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

    print(f"Submitting {len(reqs)} topup batch requests...", flush=True)
    batch_jobs = {}
    chunk_size = 1800
    for idx in range(0, len(reqs), chunk_size):
        tag = f"topup_{idx // chunk_size:02d}"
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
        batch_jobs[tag] = job.name
        print(f"Submitted {tag}: {job.name}", flush=True)

    done_tags = set()
    while len(done_tags) < len(batch_jobs):
        for tag, jname in batch_jobs.items():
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
        if len(done_tags) < len(batch_jobs):
            time.sleep(25)

    total = sum(1 for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())
    print(f"All done! Total dataset size: {total} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
