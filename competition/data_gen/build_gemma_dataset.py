"""Build and upload a 100% public, strictly image-disjoint multimodal radiology dataset
for Track #3 (`ft-gemma`, MedGemma-2-26B-A4B-it): `sanyamkatyal/medgemma2-radiology-vision-audit`.

Sources (all 100% public, ungated on HuggingFace Hub):
  - Task A (RADIOLOGY_VQA):
      * flaviagiammarino/vqa-rad (CT / MRI / X-Ray clinical VQA)
      * BoKelvin/SLAKE (English rows, CT / MRI / X-Ray clinical VQA)
  - Task B (VISION_DICTATION_AUDIT — 4-class adversarial clinical safety audit):
      * eltorio/ROCOv2-radiology (multi-modality CT/MRI/X-Ray/US real scans + captions)
      * dz-osamu/IU-Xray (real chest X-rays + radiologist reports)

Splits (ZERO image-level overlap enforced by exact RGB SHA-256 hash assertion):
  - train:        ~5,200 rows (Stage 1 VLM LoRA SFT)
  - rlvr_prompts:    280 rows (Stage 2 on-policy VLM-SMPO rollouts — 120 Task A + 160 Task B)
  - test:            400 rows (Held-out eval — 240 Task A + 160 Task B, 40 per audit class)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from gemma_verifier import (
    AUDIT_CLASSES,
    SYSTEM_PROMPT,
    format_audit_user_prompt,
    format_vqa_user_prompt,
    score_row,
)

MAX_IMAGE_SIDE = 512

# Modality detection patterns for ROCOv2 captions
_MODALITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CT", re.compile(r"\b(ct|computed tomography|cat scan|ncct|cta|hrct)\b", re.IGNORECASE)),
    ("MRI", re.compile(r"\b(mri|magnetic resonance|t1[- ]?weighted|t2[- ]?weighted|flair|dwi|mr imaging)\b", re.IGNORECASE)),
    ("X-Ray", re.compile(r"\b(x[- ]?ray|radiograph|cxr|roentgenogram|plain film)\b", re.IGNORECASE)),
    ("Ultrasound", re.compile(r"\b(ultrasound|ultrasonograph\w*|sonogram|sonograph\w*|echocardiogra\w*|doppler)\b", re.IGNORECASE)),
]

_MODALITY_REPLACEMENTS: dict[str, list[tuple[str, str]]] = {
    "CT": [
        ("MRI", "MRI"),
        ("Ultrasound", "ultrasound"),
        ("X-Ray", "chest radiograph"),
    ],
    "MRI": [
        ("CT", "CT"),
        ("Ultrasound", "ultrasound"),
        ("X-Ray", "plain radiograph"),
    ],
    "X-Ray": [
        ("CT", "CT scan"),
        ("MRI", "MRI"),
        ("Ultrasound", "ultrasound"),
    ],
    "Ultrasound": [
        ("CT", "CT scan"),
        ("MRI", "MRI"),
        ("X-Ray", "radiograph"),
    ],
}

_LEFT_RE = re.compile(r"\b(left)\b", re.IGNORECASE)
_RIGHT_RE = re.compile(r"\b(right)\b", re.IGNORECASE)
_BILAT_RE = re.compile(r"\b(bilateral|both)\b", re.IGNORECASE)


def canonicalize_image(img: Image.Image) -> tuple[dict[str, Any], str]:
    """Convert to RGB, resize so longest side <= MAX_IMAGE_SIDE, return ({bytes, path}, sha256)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    raw_bytes = buf.getvalue()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    return {"bytes": raw_bytes, "path": None}, sha


def detect_single_modality(text: str) -> str | None:
    """Return canonical modality if caption mentions exactly one modality unambiguously."""
    hits = [name for name, pat in _MODALITY_PATTERNS if pat.search(text)]
    if len(hits) == 1:
        return hits[0]
    return None


def detect_single_laterality(text: str) -> str | None:
    """Return 'left' or 'right' if caption mentions strictly one side and not bilateral."""
    if _BILAT_RE.search(text):
        return None
    has_l = bool(_LEFT_RE.search(text))
    has_r = bool(_RIGHT_RE.search(text))
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    return None


def flip_laterality(text: str, true_side: str) -> tuple[str, str]:
    """Deterministically flip left <-> right in a dictation."""
    if true_side == "left":
        def _repl(m: re.Match[str]) -> str:
            w = m.group(1)
            return "Right" if w[0].isupper() else "right"
        return _LEFT_RE.sub(_repl, text), "right"
    else:
        def _repl(m: re.Match[str]) -> str:
            w = m.group(1)
            return "Left" if w[0].isupper() else "left"
        return _RIGHT_RE.sub(_repl, text), "left"


def swap_modality(text: str, true_mod: str, rng: random.Random) -> tuple[str, str]:
    """Deterministically replace the true modality mention with a contradicting modality."""
    false_mod, replacement_phrase = rng.choice(_MODALITY_REPLACEMENTS[true_mod])
    pat = dict(_MODALITY_PATTERNS)[true_mod]
    swapped, n = pat.subn(replacement_phrase, text)
    if n == 0:
        swapped = f"{replacement_phrase} demonstrating: {text}"
    return swapped, false_mod


def clean_caption(text: str, max_chars: int = 380) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "."
    return s


def make_vqa_row(
    row_id: str,
    source: str,
    img: Image.Image,
    sha: str,
    question: str,
    answer: str,
    answer_type: str,
    modality: str = "",
    location: str = "",
) -> dict[str, Any]:
    ans_clean = str(answer).strip()
    if answer_type.upper() == "CLOSED" and ans_clean.lower() in ("yes", "no"):
        ans_clean = "Yes" if ans_clean.lower() == "yes" else "No"

    if modality and location:
        reasoning = (
            f"Inspection of this {modality} scan of the {location.lower()} demonstrates visual features "
            f"consistent with the answer: {ans_clean}."
        )
    elif modality:
        reasoning = f"Direct visual assessment of this {modality} scan supports the finding: {ans_clean}."
    else:
        reasoning = f"Careful examination of the provided diagnostic radiology image supports the answer: {ans_clean}."

    assistant_text = f"REASONING: {reasoning}\nFINAL_ANSWER: {ans_clean}"
    user_text = format_vqa_user_prompt(question, answer_type)

    return {
        "id": row_id,
        "source": source,
        "task": "vqa_radiology",
        "answer_type": answer_type.upper(),
        "gold_answer": ans_clean,
        "gold_verdict": "",
        "true_modality": modality,
        "true_laterality": "",
        "corrupted_term": "",
        "image_sha256": sha,
        "images": [img],
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
    }


def make_audit_row(
    row_id: str,
    source: str,
    img: Image.Image,
    sha: str,
    draft_dictation: str,
    true_caption: str,
    verdict: str,
    true_modality: str = "",
    true_laterality: str = "",
    corrupted_term: str = "",
) -> dict[str, Any]:
    if verdict == "CONSISTENT":
        rationale = (
            "The imaging modality, anatomical laterality, and primary diagnostic findings in the draft "
            "dictation accurately match the visual evidence on the scan."
        )
    elif verdict == "LATERALITY_FLIP":
        rationale = (
            f"The draft dictation states '{corrupted_term}' side, which directly contradicts the scan; "
            f"visual inspection confirms the finding is on the {true_laterality} side."
        )
    elif verdict == "MODALITY_MISMATCH":
        rationale = (
            f"The draft dictation describes a {corrupted_term} study, which contradicts the image; "
            f"the scan is clearly a {true_modality} examination."
        )
    elif verdict == "FINDING_CONTRADICTION":
        rationale = (
            "The anatomical region or primary pathology described in the draft dictation contradicts "
            "the actual visual findings present on the scan."
        )
    else:
        raise ValueError(f"Unknown verdict: {verdict}")

    assistant_text = (
        f"VERDICT: {verdict}\n"
        f"AUDIT_RATIONALE: {rationale}\n"
        f"CORRECTED_IMPRESSION: {true_caption}"
    )
    user_text = format_audit_user_prompt(draft_dictation)

    return {
        "id": row_id,
        "source": source,
        "task": "vision_dictation_audit",
        "answer_type": "AUDIT_4CLASS",
        "gold_answer": verdict,
        "gold_verdict": verdict,
        "true_modality": true_modality,
        "true_laterality": true_laterality,
        "corrupted_term": corrupted_term,
        "image_sha256": sha,
        "images": [img],
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
    }


def build_vqa_rad_splits(
    rng: random.Random,
    n_test: int = 120,
    n_rlvr: int = 60,
    max_train: int = 1400,
) -> tuple[list[dict], list[dict], list[dict]]:
    print("Loading flaviagiammarino/vqa-rad...", flush=True)
    ds_train = load_dataset("flaviagiammarino/vqa-rad", split="train")
    ds_test = load_dataset("flaviagiammarino/vqa-rad", split="test")

    # 1. Held-out test from official test split
    test_candidates: list[dict[str, Any]] = []
    test_hashes: set[str] = set()
    for i, row in enumerate(ds_test):
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        if not q or not a:
            continue
        img, sha = canonicalize_image(row["image"])
        ans_type = "CLOSED" if a.lower() in ("yes", "no") else "OPEN"
        test_candidates.append(make_vqa_row(f"vqarad_test_{i}", "vqa-rad", img, sha, q, a, ans_type))
        test_hashes.add(sha)

    # Balanced closed/open sample for test
    closed_t = [r for r in test_candidates if r["answer_type"] == "CLOSED"]
    open_t = [r for r in test_candidates if r["answer_type"] == "OPEN"]
    rng.shuffle(closed_t)
    rng.shuffle(open_t)
    half = n_test // 2
    test_rows = closed_t[:half] + open_t[: n_test - half]
    rng.shuffle(test_rows)
    used_test_hashes = {r["image_sha256"] for r in test_rows}

    # 2. Group official train by image_sha256, excluding ALL official test image hashes
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, row in enumerate(ds_train):
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        if not q or not a:
            continue
        img, sha = canonicalize_image(row["image"])
        if sha in test_hashes:
            continue
        ans_type = "CLOSED" if a.lower() in ("yes", "no") else "OPEN"
        by_hash[sha].append(make_vqa_row(f"vqarad_train_{i}", "vqa-rad", img, sha, q, a, ans_type))

    unique_hashes = list(by_hash.keys())
    rng.shuffle(unique_hashes)

    # Reserve distinct image hashes for RLVR prompts (zero image overlap with train!)
    rlvr_rows: list[dict[str, Any]] = []
    rlvr_hashes: set[str] = set()
    train_rows: list[dict[str, Any]] = []
    for sha in unique_hashes:
        group = by_hash[sha]
        if len(rlvr_rows) < n_rlvr:
            # Pick 1 question per reserved RLVR image for maximum image diversity
            rlvr_rows.append(rng.choice(group))
            rlvr_hashes.add(sha)
        else:
            train_rows.extend(group)

    rng.shuffle(train_rows)
    train_rows = train_rows[:max_train]
    print(
        f"  VQA-RAD built: train={len(train_rows)}, rlvr={len(rlvr_rows)}, test={len(test_rows)} "
        f"(disjoint hashes: test={len(used_test_hashes)}, rlvr={len(rlvr_hashes)})",
        flush=True,
    )
    return train_rows, rlvr_rows, test_rows


def build_slake_splits(
    rng: random.Random,
    forbidden_hashes: set[str],
    n_test: int = 120,
    n_rlvr: int = 60,
    max_train: int = 1400,
) -> tuple[list[dict], list[dict], list[dict]]:
    print("Downloading BoKelvin/SLAKE metadata + imgs.zip...", flush=True)
    zip_path = hf_hub_download("BoKelvin/SLAKE", "imgs.zip", repo_type="dataset")
    split_files = {
        "train": hf_hub_download("BoKelvin/SLAKE", "train.json", repo_type="dataset"),
        "validation": hf_hub_download("BoKelvin/SLAKE", "validation.json", repo_type="dataset"),
        "test": hf_hub_download("BoKelvin/SLAKE", "test.json", repo_type="dataset"),
    }

    img_cache: dict[str, tuple[Image.Image, str]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf_names = set(zf.namelist())

        def load_slake_img(img_name: str) -> tuple[Image.Image, str] | None:
            if img_name in img_cache:
                return img_cache[img_name]
            candidates = [f"imgs/{img_name}", img_name]
            for c in candidates:
                if c in zf_names:
                    with zf.open(c) as f:
                        im = Image.open(f)
                        im.load()
                        res = canonicalize_image(im)
                        img_cache[img_name] = res
                        return res
            return None

        def parse_split(split_name: str, exclude: set[str]) -> tuple[list[dict[str, Any]], set[str]]:
            raw = json.loads(Path(split_files[split_name]).read_text(encoding="utf-8"))
            rows: list[dict[str, Any]] = []
            hashes: set[str] = set()
            for item in raw:
                if item.get("q_lang") != "en":
                    continue
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if not q or not a:
                    continue
                loaded = load_slake_img(item["img_name"])
                if loaded is None:
                    continue
                img, sha = loaded
                if sha in exclude:
                    continue
                ans_type = str(item.get("answer_type", "OPEN")).upper()
                if ans_type not in ("CLOSED", "OPEN"):
                    ans_type = "CLOSED" if a.lower() in ("yes", "no") else "OPEN"
                rows.append(
                    make_vqa_row(
                        row_id=f"slake_{split_name}_{item.get('qid', len(rows))}",
                        source="slake",
                        img=img,
                        sha=sha,
                        question=q,
                        answer=a,
                        answer_type=ans_type,
                        modality=str(item.get("modality", "")),
                        location=str(item.get("location", "")),
                    )
                )
                hashes.add(sha)
            return rows, hashes

        test_all, test_hashes = parse_split("test", forbidden_hashes)
        val_all, val_hashes = parse_split("validation", forbidden_hashes | test_hashes)
        train_all, _ = parse_split("train", forbidden_hashes | test_hashes | val_hashes)

    def balanced_sample(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        closed = [r for r in pool if r["answer_type"] == "CLOSED"]
        opened = [r for r in pool if r["answer_type"] == "OPEN"]
        rng.shuffle(closed)
        rng.shuffle(opened)
        half = k // 2
        out = closed[:half] + opened[: k - half]
        rng.shuffle(out)
        return out

    test_rows = balanced_sample(test_all, n_test)
    rlvr_rows = balanced_sample(val_all, n_rlvr)
    train_rows = balanced_sample(train_all, min(max_train, len(train_all)))
    print(
        f"  SLAKE built: train={len(train_rows)}, rlvr={len(rlvr_rows)}, test={len(test_rows)}",
        flush=True,
    )
    return train_rows, rlvr_rows, test_rows


def _build_audit_from_pool(
    pool: list[dict[str, Any]],
    per_class: int,
    prefix: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build balanced 4-class Task B rows from a pool of unique-image items.
    Each item has: image, sha, caption, modality, laterality, source.
    Each image is used AT MOST ONCE across all 4 classes.
    """
    rng.shuffle(pool)
    used_sha: set[str] = set()
    rows: list[dict[str, Any]] = []

    # 1. LATERALITY_FLIP: requires unambiguous single laterality (left or right)
    lat_items = [x for x in pool if x["laterality"] in ("left", "right")]
    lat_count = 0
    for item in lat_items:
        if lat_count >= per_class:
            break
        if item["sha"] in used_sha:
            continue
        flipped, wrong_side = flip_laterality(item["caption"], item["laterality"])
        if flipped.lower() == item["caption"].lower():
            continue
        used_sha.add(item["sha"])
        rows.append(
            make_audit_row(
                row_id=f"{prefix}_lat_{lat_count}",
                source=item["source"],
                img=item["image"],
                sha=item["sha"],
                draft_dictation=flipped,
                true_caption=item["caption"],
                verdict="LATERALITY_FLIP",
                true_modality=item["modality"] or "",
                true_laterality=item["laterality"],
                corrupted_term=wrong_side,
            )
        )
        lat_count += 1

    # 2. MODALITY_MISMATCH: requires unambiguous single modality
    mod_items = [x for x in pool if x["modality"] in _MODALITY_REPLACEMENTS and x["sha"] not in used_sha]
    mod_count = 0
    for item in mod_items:
        if mod_count >= per_class:
            break
        swapped, wrong_mod = swap_modality(item["caption"], item["modality"], rng)
        used_sha.add(item["sha"])
        rows.append(
            make_audit_row(
                row_id=f"{prefix}_mod_{mod_count}",
                source=item["source"],
                img=item["image"],
                sha=item["sha"],
                draft_dictation=swapped,
                true_caption=item["caption"],
                verdict="MODALITY_MISMATCH",
                true_modality=item["modality"],
                true_laterality=item["laterality"] or "",
                corrupted_term=wrong_mod,
            )
        )
        mod_count += 1

    # 3. FINDING_CONTRADICTION: pair real scan with a different scan's caption (prefer SAME modality!)
    rem_items = [x for x in pool if x["sha"] not in used_sha]
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in pool:
        by_mod[x["modality"] or "OTHER"].append(x)

    contra_count = 0
    for item in rem_items:
        if contra_count >= per_class:
            break
        mod_key = item["modality"] or "OTHER"
        donors = [d for d in by_mod[mod_key] if d["sha"] != item["sha"] and d["caption"].lower() != item["caption"].lower()]
        if not donors:
            donors = [d for d in pool if d["sha"] != item["sha"] and d["caption"].lower() != item["caption"].lower()]
        if not donors:
            continue
        donor = rng.choice(donors)
        # Ensure low lexical overlap so it's a genuine finding contradiction
        w_true = set(re.findall(r"[a-z]{4,}", item["caption"].lower()))
        w_donor = set(re.findall(r"[a-z]{4,}", donor["caption"].lower()))
        overlap = len(w_true & w_donor) / max(1, min(len(w_true), len(w_donor)))
        if overlap > 0.35:
            # Retry once with another donor
            donor2 = rng.choice(donors)
            w_d2 = set(re.findall(r"[a-z]{4,}", donor2["caption"].lower()))
            if len(w_true & w_d2) < len(w_true & w_donor):
                donor = donor2
        used_sha.add(item["sha"])
        rows.append(
            make_audit_row(
                row_id=f"{prefix}_contra_{contra_count}",
                source=item["source"],
                img=item["image"],
                sha=item["sha"],
                draft_dictation=donor["caption"],
                true_caption=item["caption"],
                verdict="FINDING_CONTRADICTION",
                true_modality=item["modality"] or "",
                true_laterality=item["laterality"] or "",
                corrupted_term="contradictory_finding",
            )
        )
        contra_count += 1

    # 4. CONSISTENT: real scan paired with its own true caption
    rem2 = [x for x in pool if x["sha"] not in used_sha]
    cons_count = 0
    for item in rem2:
        if cons_count >= per_class:
            break
        used_sha.add(item["sha"])
        rows.append(
            make_audit_row(
                row_id=f"{prefix}_cons_{cons_count}",
                source=item["source"],
                img=item["image"],
                sha=item["sha"],
                draft_dictation=item["caption"],
                true_caption=item["caption"],
                verdict="CONSISTENT",
                true_modality=item["modality"] or "",
                true_laterality=item["laterality"] or "",
                corrupted_term="",
            )
        )
        cons_count += 1

    rng.shuffle(rows)
    return rows


def collect_roco_iu_pool(
    split_name: str,
    target_total: int,
    target_lat: int,
    forbidden_hashes: set[str],
    max_roco_scan: int = 8000,
    max_iu_scan: int = 1200,
) -> list[dict[str, Any]]:
    """Stream real scans + captions from ROCOv2-radiology and dz-osamu/IU-Xray for a given split."""
    items: list[dict[str, Any]] = []
    seen_sha: set[str] = set(forbidden_hashes)
    lat_have = 0

    print(f"Streaming eltorio/ROCOv2-radiology ({split_name})...", flush=True)
    roco = load_dataset("eltorio/ROCOv2-radiology", split=split_name, streaming=True)
    for idx, row in enumerate(roco):
        if idx >= max_roco_scan:
            break
        if len(items) >= target_total and lat_have >= target_lat:
            break
        cap = clean_caption(str(row.get("caption", "")))
        if len(cap) < 25:
            continue
        mod = detect_single_modality(cap)
        if mod is None:
            continue
        lat = detect_single_laterality(cap)
        # Once we have enough general items, only collect laterality items until lat_have >= target_lat
        if len(items) >= target_total and lat is None:
            continue
        try:
            img, sha = canonicalize_image(row["image"])
        except Exception:
            continue
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        if lat is not None:
            lat_have += 1
        items.append(
            {
                "image": img,
                "sha": sha,
                "caption": cap,
                "modality": mod,
                "laterality": lat,
                "source": "rocov2",
            }
        )

    # Supplement with real Chest X-Rays from dz-osamu/IU-Xray
    print(f"Streaming dz-osamu/IU-Xray ({split_name})...", flush=True)
    try:
        iu = load_dataset("dz-osamu/IU-Xray", split=split_name, streaming=True)
        iu_added = 0
        iu_cap_target = max(40, target_total // 4)
        for idx, row in enumerate(iu):
            if idx >= max_iu_scan or iu_added >= iu_cap_target:
                break
            resp = clean_caption(str(row.get("response", "")))
            if len(resp) < 35:
                continue
            imgs = row.get("images") or []
            if not imgs:
                continue
            try:
                img, sha = canonicalize_image(imgs[0])
            except Exception:
                continue
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            lat = detect_single_laterality(resp)
            # Prefix "Chest radiograph: " if modality not explicitly stated
            if detect_single_modality(resp) is None:
                resp = f"Chest radiograph: {resp}"
            items.append(
                {
                    "image": img,
                    "sha": sha,
                    "caption": resp,
                    "modality": "X-Ray",
                    "laterality": lat,
                    "source": "iu-xray",
                }
            )
            iu_added += 1
    except Exception as e:
        print(f"  [warn] IU-Xray {split_name} skipped: {e}", flush=True)

    print(
        f"  Pool {split_name}: {len(items)} unique images (lat={sum(1 for x in items if x['laterality'])})",
        flush=True,
    )
    return items


def to_hf_dataset(rows: list[dict[str, Any]]) -> Dataset:
    features = Features(
        {
            "id": Value("string"),
            "source": Value("string"),
            "task": Value("string"),
            "answer_type": Value("string"),
            "gold_answer": Value("string"),
            "gold_verdict": Value("string"),
            "true_modality": Value("string"),
            "true_laterality": Value("string"),
            "corrupted_term": Value("string"),
            "image_sha256": Value("string"),
            "images": [HFImage()],
            "prompt": [{"role": Value("string"), "content": Value("string")}],
        }
    )
    return Dataset.from_list(rows, features=features)


def verify_splits(train_rows: list[dict], rlvr_rows: list[dict], test_rows: list[dict]) -> dict[str, Any]:
    h_train = {r["image_sha256"] for r in train_rows}
    h_rlvr = {r["image_sha256"] for r in rlvr_rows}
    h_test = {r["image_sha256"] for r in test_rows}

    ov_tr_te = len(h_train & h_test)
    ov_tr_rl = len(h_train & h_rlvr)
    ov_rl_te = len(h_rlvr & h_test)
    assert ov_tr_te == 0, f"LEAKAGE train vs test: {ov_tr_te}"
    assert ov_tr_rl == 0, f"LEAKAGE train vs rlvr: {ov_tr_rl}"
    assert ov_rl_te == 0, f"LEAKAGE rlvr vs test: {ov_rl_te}"

    # Verify 100% of gold assistant targets score 1.0 under deterministic verifier
    bad = 0
    for split_name, rows in (("train", train_rows), ("rlvr_prompts", rlvr_rows), ("test", test_rows)):
        for r in rows:
            gold_resp = r["prompt"][-1]["content"]
            sc = score_row(gold_resp, r)
            if sc["reward"] < 0.99:
                bad += 1
                if bad <= 5:
                    print(f"  [WARN gold score < 0.99] {split_name} {r['id']}: {sc}", flush=True)
    assert bad == 0, f"{bad} gold targets failed verifier check!"

    stats = {
        "counts": {"train": len(train_rows), "rlvr_prompts": len(rlvr_rows), "test": len(test_rows)},
        "unique_images": {"train": len(h_train), "rlvr_prompts": len(h_rlvr), "test": len(h_test)},
        "image_overlap": {"train_test": ov_tr_te, "train_rlvr": ov_tr_rl, "rlvr_test": ov_rl_te},
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "train_by_task": dict(Counter(r["task"] for r in train_rows)),
        "train_audit_classes": dict(Counter(r["gold_verdict"] for r in train_rows if r["task"] == "vision_dictation_audit")),
        "rlvr_by_task": dict(Counter(r["task"] for r in rlvr_rows)),
        "rlvr_audit_classes": dict(Counter(r["gold_verdict"] for r in rlvr_rows if r["task"] == "vision_dictation_audit")),
        "test_by_source": dict(Counter(r["source"] for r in test_rows)),
        "test_by_task": dict(Counter(r["task"] for r in test_rows)),
        "test_audit_classes": dict(Counter(r["gold_verdict"] for r in test_rows if r["task"] == "vision_dictation_audit")),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="sanyamkatyal/medgemma2-radiology-vision-audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--stats-out", default="competition/data_gen/gemma_dataset_stats.json")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # 1. Task A: VQA-RAD
    vqarad_tr, vqarad_rl, vqarad_te = build_vqa_rad_splits(rng, n_test=120, n_rlvr=60, max_train=1400)
    used_hashes = {r["image_sha256"] for r in (vqarad_tr + vqarad_rl + vqarad_te)}

    # 2. Task A: SLAKE (English)
    slake_tr, slake_rl, slake_te = build_slake_splits(rng, forbidden_hashes=used_hashes, n_test=120, n_rlvr=60, max_train=1400)
    used_hashes |= {r["image_sha256"] for r in (slake_tr + slake_rl + slake_te)}

    # 3. Task B: Adversarial Vision-vs-Dictation Audit (ROCOv2 + IU-Xray)
    # Build test first, then validation (rlvr), then train — strictly excluding previous hashes!
    test_pool = collect_roco_iu_pool("test", target_total=260, target_lat=55, forbidden_hashes=used_hashes, max_roco_scan=4000)
    audit_te = _build_audit_from_pool(test_pool, per_class=40, prefix="audit_test", rng=rng)
    used_hashes |= {r["image_sha256"] for r in audit_te}

    val_pool = collect_roco_iu_pool("validation", target_total=260, target_lat=55, forbidden_hashes=used_hashes, max_roco_scan=4000)
    audit_rl = _build_audit_from_pool(val_pool, per_class=40, prefix="audit_rlvr", rng=rng)
    used_hashes |= {r["image_sha256"] for r in audit_rl}

    train_pool = collect_roco_iu_pool("train", target_total=3000, target_lat=680, forbidden_hashes=used_hashes, max_roco_scan=18000)
    audit_tr = _build_audit_from_pool(train_pool, per_class=600, prefix="audit_train", rng=rng)

    train_rows = vqarad_tr + slake_tr + audit_tr
    rlvr_rows = vqarad_rl + slake_rl + audit_rl
    test_rows = vqarad_te + slake_te + audit_te

    rng.shuffle(train_rows)
    rng.shuffle(rlvr_rows)
    rng.shuffle(test_rows)

    stats = verify_splits(train_rows, rlvr_rows, test_rows)
    print("\n=== VERIFIED DATASET STATS (0 IMAGE OVERLAP, 100% GOLD VERIFIER PASS) ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)

    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    ds_dict = DatasetDict(
        {
            "train": to_hf_dataset(train_rows),
            "rlvr_prompts": to_hf_dataset(rlvr_rows),
            "test": to_hf_dataset(test_rows),
        }
    )

    if not args.no_push:
        print(f"\nPushing DatasetDict to HuggingFace Hub: {args.repo_id} ...", flush=True)
        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=False, exist_ok=True)
        ds_dict.push_to_hub(args.repo_id, private=False, max_shard_size="200MB")
        print(f"Successfully pushed https://huggingface.co/datasets/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
