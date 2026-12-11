"""Deterministic clinical + vision-audit verifier for MedGemma-2-26B-A4B (Track #3: ft-gemma).

Scores both:
  - Task A (RADIOLOGY_VQA): VQA-RAD + SLAKE closed-ended & open-ended clinical accuracy
  - Task B (VISION_DICTATION_AUDIT): 4-class adversarial vision-vs-dictation clinical audit
    (CONSISTENT, LATERALITY_FLIP, MODALITY_MISMATCH, FINDING_CONTRADICTION)

100% deterministic, zero LLM-as-a-judge, used identically for:
  1. Stage 2 on-policy RLVR rollout scoring & preference-pair construction (VLM-SMPO)
  2. Base vs Stage 1 SFT vs Stage 2 RLVR held-out evaluation
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

SYSTEM_PROMPT = (
    "You are MedGemma-RadiologyAudit, a board-certified diagnostic radiology vision assistant. "
    "Examine the medical image carefully and follow the requested output format precisely. "
    "Ground every statement strictly in what is visible in the scan."
)

AUDIT_CLASSES = (
    "CONSISTENT",
    "LATERALITY_FLIP",
    "MODALITY_MISMATCH",
    "FINDING_CONTRADICTION",
)

_MODALITY_CANON = {
    "ct": "ct",
    "computed tomography": "ct",
    "cat scan": "ct",
    "ct scan": "ct",
    "mri": "mri",
    "mr": "mri",
    "magnetic resonance": "mri",
    "magnetic resonance imaging": "mri",
    "x-ray": "xray",
    "xray": "xray",
    "x ray": "xray",
    "radiograph": "xray",
    "chest x-ray": "xray",
    "chest xray": "xray",
    "chest radiograph": "xray",
    "cxr": "xray",
    "ultrasound": "ultrasound",
    "us": "ultrasound",
    "sonogram": "ultrasound",
    "sonography": "ultrasound",
    "ultrasonography": "ultrasound",
}

_SYNONYM_MAP = {
    "yes": "yes",
    "yeah": "yes",
    "true": "yes",
    "present": "yes",
    "no": "no",
    "nope": "no",
    "false": "no",
    "absent": "no",
    "none": "no",
    "pa": "pa",
    "posteroanterior": "pa",
    "ap": "ap",
    "anteroposterior": "ap",
    "axial": "axial",
    "transverse": "axial",
    "coronal": "coronal",
    "sagittal": "sagittal",
    "left": "left",
    "right": "right",
    "bilateral": "bilateral",
    "both": "bilateral",
    "both sides": "bilateral",
    "chest": "chest",
    "thorax": "chest",
    "lung": "lung",
    "lungs": "lung",
    "brain": "brain",
    "head": "head",
    "abdomen": "abdomen",
    "abdominal": "abdomen",
    **_MODALITY_CANON,
}

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation.replace("-", ""))


def normalize_clinical_answer(text: str) -> str:
    """Normalize a clinical VQA answer for deterministic comparison."""
    s = (text or "").strip().lower()
    # Strip trailing period or markdown bold/backticks
    s = s.strip("`*\"' \t\r\n.")
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in _SYNONYM_MAP:
        return _SYNONYM_MAP[s]
    # Also check hyphen-collapsed form (e.g. x-ray -> xray)
    s_no_hyphen = s.replace("-", "")
    if s_no_hyphen in _SYNONYM_MAP:
        return _SYNONYM_MAP[s_no_hyphen]
    return s


def strip_thinking_blocks(text: str) -> str:
    """Remove any Gemma 4 <|channel>thought ... <channel|> or <thought> blocks before parsing."""
    if not text:
        return ""
    s = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<thought>.*?</thought>", "", s, flags=re.DOTALL | re.IGNORECASE)
    return s.strip()


def extract_field(text: str, field_name: str) -> str:
    """Extract a single labeled field (e.g. FINAL_ANSWER, VERDICT, REASONING) from structured output."""
    cleaned = strip_thinking_blocks(text)
    pattern = re.compile(
        rf"^\s*\*?\*?{re.escape(field_name)}\*?\*?\s*:\s*(.+?)(?=\n\s*\*?\*?[A-Z_]+\*?\*?\s*:|\Z)",
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    m = pattern.search(cleaned)
    if m:
        return m.group(1).strip()
    return ""


def token_f1(pred: str, gold: str) -> float:
    """Compute token-level F1 between two normalized clinical answers."""
    p_toks = normalize_clinical_answer(pred).split()
    g_toks = normalize_clinical_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def score_vqa_response(
    response: str,
    gold_answer: str,
    answer_type: str = "CLOSED",
) -> dict[str, Any]:
    """Deterministically score a Task A (RADIOLOGY_VQA) response."""
    cleaned = strip_thinking_blocks(response)
    reasoning = extract_field(cleaned, "REASONING")
    final_ans = extract_field(cleaned, "FINAL_ANSWER")
    used_fallback = False
    if not final_ans and cleaned:
        # Fallback to last non-empty line so base model without exact tags is still graded fairly
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        final_ans = lines[-1] if lines else ""
        used_fallback = True

    pred_norm = normalize_clinical_answer(final_ans)
    gold_norm = normalize_clinical_answer(gold_answer)
    ans_type = (answer_type or "CLOSED").upper()

    # For closed yes/no questions, also check leading yes/no word if model wrote "Yes, there is..."
    exact_match = pred_norm == gold_norm
    if not exact_match and ans_type == "CLOSED" and gold_norm in ("yes", "no"):
        first_tok = pred_norm.split()[0] if pred_norm.split() else ""
        if first_tok == gold_norm:
            exact_match = True

    f1 = 1.0 if exact_match else token_f1(final_ans, gold_answer)
    if ans_type == "CLOSED":
        correct = 1.0 if exact_match else 0.0
    else:
        # Open-ended clinical VQA: exact match, containment for short clinical phrases, or token F1 >= 0.5
        contained = bool(gold_norm and pred_norm and (gold_norm in pred_norm or pred_norm in gold_norm))
        correct = 1.0 if (exact_match or contained or f1 >= 0.5) else 0.0

    has_format = (not used_fallback) and bool(reasoning) and (12 <= len(reasoning) <= 600) and bool(final_ans)
    format_score = 1.0 if has_format else 0.0

    # Strict verifier reward: wrong answers capped at 0.15
    if ans_type == "CLOSED":
        reward = 0.85 * correct + 0.15 * format_score
    else:
        acc_component = 1.0 if exact_match else max(f1, 0.85 if correct > 0 else 0.0)
        reward = 0.85 * acc_component + 0.15 * format_score

    return {
        "task": "vqa_radiology",
        "answer_type": ans_type,
        "pred_raw": final_ans,
        "pred_norm": pred_norm,
        "gold_norm": gold_norm,
        "exact_match": float(exact_match),
        "token_f1": round(f1, 4),
        "correct": float(correct),
        "format_ok": float(has_format),
        "reward": round(float(reward), 4),
    }


def parse_audit_verdict(response: str) -> str:
    """Extract canonical 4-class verdict from Task B response."""
    cleaned = strip_thinking_blocks(response)
    raw = extract_field(cleaned, "VERDICT").upper()
    for cls in AUDIT_CLASSES:
        if cls in raw:
            return cls
    # Fallback search in full cleaned text if VERDICT tag was omitted
    upper_all = cleaned.upper()
    for cls in AUDIT_CLASSES:
        if re.search(rf"\b{cls}\b", upper_all):
            return cls
    return "INVALID"


def score_audit_response(
    response: str,
    gold_verdict: str,
    true_modality: str = "",
    true_laterality: str = "",
    corrupted_term: str = "",
) -> dict[str, Any]:
    """Deterministically score a Task B (VISION_DICTATION_AUDIT) response."""
    cleaned = strip_thinking_blocks(response)
    pred_verdict = parse_audit_verdict(cleaned)
    gold_v = (gold_verdict or "").strip().upper()
    verdict_correct = 1.0 if pred_verdict == gold_v else 0.0

    rationale = extract_field(cleaned, "AUDIT_RATIONALE")
    impression = extract_field(cleaned, "CORRECTED_IMPRESSION")

    has_verdict_tag = bool(extract_field(cleaned, "VERDICT"))
    has_rationale = 15 <= len(rationale) <= 700
    has_impression = 15 <= len(impression) <= 700
    format_ok = float(has_verdict_tag and has_rationale and has_impression)

    # Clinical grounding check on CORRECTED_IMPRESSION
    grounding_score = 1.0
    imp_lower = impression.lower()
    if not has_impression:
        grounding_score = 0.0
    elif gold_v == "LATERALITY_FLIP" and true_laterality:
        # Corrected impression should mention the TRUE side (left/right)
        t_lat = true_laterality.lower()
        opp_lat = "right" if t_lat == "left" else "left"
        has_true = bool(re.search(rf"\b{t_lat}\b", imp_lower))
        has_only_opp = bool(re.search(rf"\b{opp_lat}\b", imp_lower)) and not has_true
        grounding_score = 1.0 if has_true else (0.0 if has_only_opp else 0.5)
    elif gold_v == "MODALITY_MISMATCH" and true_modality:
        # Corrected impression should not repeat the wrong modality
        wrong_mod = (corrupted_term or "").lower()
        if wrong_mod and re.search(rf"\b{re.escape(wrong_mod)}\b", imp_lower):
            grounding_score = 0.25
        else:
            grounding_score = 1.0

    # Strict verifier reward: wrong verdict capped at 0.10
    if verdict_correct > 0:
        reward = 0.70 + 0.15 * format_ok + 0.15 * grounding_score
    else:
        reward = 0.10 * format_ok

    return {
        "task": "vision_dictation_audit",
        "pred_verdict": pred_verdict,
        "gold_verdict": gold_v,
        "verdict_correct": verdict_correct,
        "format_ok": format_ok,
        "grounding_score": round(grounding_score, 4),
        "reward": round(float(reward), 4),
    }


def score_row(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Dispatch deterministic scoring by row task metadata."""
    task = meta.get("task", "")
    if task == "vqa_radiology":
        return score_vqa_response(
            response=response,
            gold_answer=str(meta.get("gold_answer", "")),
            answer_type=str(meta.get("answer_type", "CLOSED")),
        )
    if task == "vision_dictation_audit":
        return score_audit_response(
            response=response,
            gold_verdict=str(meta.get("gold_verdict", "")),
            true_modality=str(meta.get("true_modality", "")),
            true_laterality=str(meta.get("true_laterality", "")),
            corrupted_term=str(meta.get("corrupted_term", "")),
        )
    raise ValueError(f"Unknown task type: {task!r}")


def compute_macro_f1(y_true: list[str], y_pred: list[str], labels: tuple[str, ...] = AUDIT_CLASSES) -> dict[str, Any]:
    """Compute per-class precision/recall/F1 and macro-F1 for 4-class audit."""
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cls in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == cls),
        }
        f1s.append(f1)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(len(y_true), 1)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
    }


def format_vqa_user_prompt(question: str, answer_type: str) -> str:
    ans_type = (answer_type or "CLOSED").upper()
    return (
        f"TASK: RADIOLOGY_VQA\n"
        f"Question: {question.strip()}\n"
        f"Answer Type: {ans_type}\n\n"
        f"Respond using this exact format:\n"
        f"REASONING: <1-2 concise sentences describing the relevant visual features on the scan>\n"
        f"FINAL_ANSWER: <concise exact clinical answer; for CLOSED yes/no questions answer exactly \"Yes\" or \"No\">"
    )


def format_audit_user_prompt(draft_dictation: str) -> str:
    return (
        f"TASK: VISION_DICTATION_AUDIT\n"
        f'Draft Dictation: "{draft_dictation.strip()}"\n\n'
        f"Audit the draft dictation strictly against the provided medical image for clinical safety errors. "
        f"Classify into exactly one verdict:\n"
        f"- CONSISTENT: modality, laterality, and primary visual findings match the scan.\n"
        f"- LATERALITY_FLIP: left/right side in the dictation contradicts the scan.\n"
        f"- MODALITY_MISMATCH: imaging modality stated in the dictation contradicts the scan.\n"
        f"- FINDING_CONTRADICTION: anatomical region or primary pathology in the dictation contradicts the scan.\n\n"
        f"Respond using this exact format:\n"
        f"VERDICT: <CONSISTENT | LATERALITY_FLIP | MODALITY_MISMATCH | FINDING_CONTRADICTION>\n"
        f"AUDIT_RATIONALE: <1-2 concise sentences citing the exact visual evidence on the scan vs the dictation>\n"
        f"CORRECTED_IMPRESSION: <concise vision-grounded radiology impression matching the actual scan>"
    )
