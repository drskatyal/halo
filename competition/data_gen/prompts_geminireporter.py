"""Exact port of geminireporter's SMART_REPORTING_PROMPT and buildUserProfileBlock()."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

# Read SMART_REPORTING_PROMPT directly from the sibling geminireporter repo if present,
# or fall back to the bundled copy in smart_reporting_prompt.txt for standalone reproducibility.
_GEMINIREPORTER_SERVER = Path(r"C:\Users\Suneel\geminireporter\server.js")
_LOCAL_PROMPT_TXT = Path(__file__).with_name("smart_reporting_prompt.txt")


def load_smart_reporting_prompt() -> str:
    if _LOCAL_PROMPT_TXT.exists():
        return _LOCAL_PROMPT_TXT.read_text(encoding="utf-8")
    if _GEMINIREPORTER_SERVER.exists():
        text = _GEMINIREPORTER_SERVER.read_text(encoding="utf-8")
        marker = "const SMART_REPORTING_PROMPT = `"
        start = text.index(marker) + len(marker)
        end = text.index("`;", start)
        prompt = text[start:end].replace("\\`", "`").replace("\\${", "${")
        _LOCAL_PROMPT_TXT.write_text(prompt, encoding="utf-8")
        return prompt
    raise FileNotFoundError("Neither smart_reporting_prompt.txt nor geminireporter/server.js found.")


MODALITIES: list[dict[str, Any]] = [
    {"modality": "CT", "region": "Brain / Head", "examples": ["NCCT Head", "CT Brain without contrast", "CTA Head and Neck", "CT Sinuses", "CT Temporal Bones"]},
    {"modality": "CT", "region": "Chest / Cardiac", "examples": ["CT Chest with IV contrast", "CT Chest without contrast", "HRCT Chest", "CTPA", "Coronary CTA"]},
    {"modality": "CT", "region": "Abdomen / Pelvis", "examples": ["CT Abdomen and Pelvis with IV contrast", "CT Abdomen non-contrast KUB", "CT Urogram", "Triphasic CT Liver"]},
    {"modality": "MRI", "region": "Brain / Neuro", "examples": ["MRI Brain without contrast", "MRI Brain with and without contrast", "MRA Brain", "MRI Orbits / IAC"]},
    {"modality": "MRI", "region": "Spine", "examples": ["MRI Cervical Spine", "MRI Thoracic Spine", "MRI Lumbar Spine without contrast", "MRI Whole Spine"]},
    {"modality": "MRI", "region": "MSK", "examples": ["MRI Right Knee", "MRI Left Shoulder", "MRI Hip", "MRI Ankle", "MRI Wrist"]},
    {"modality": "MRI", "region": "Body / Pelvis", "examples": ["MRI Liver with Primovist", "MRCP", "MRI Prostate", "MRI Pelvis Female", "MRI Rectum"]},
    {"modality": "X-Ray", "region": "Chest / MSK / Abdo", "examples": ["CXR frontal", "CXR PA and lateral", "X-Ray Knee", "X-Ray Pelvis / Hip", "X-Ray Abdomen"]},
    {"modality": "Ultrasound", "region": "Abdomen / Small Parts / Doppler", "examples": ["Ultrasound Abdomen", "Ultrasound KUB", "Ultrasound Pelvis", "Ultrasound Thyroid", "Carotid Doppler", "Lower Limb Venous Doppler"]},
    {"modality": "Mammography / PET-CT", "region": "Breast / Oncology", "examples": ["Screening Mammogram", "Diagnostic Mammogram", "Whole-Body FDG PET-CT", "DEXA Bone Densitometry"]},
]

STYLE_AXES = {
    "writingStyle": ["declarative", "narrative"],
    "findingsStructure": ["subheaded", "hybrid", "organ-lines", "paragraph", "narrative"],
    "impressionStyle": ["numbered", "bulleted", "paragraphs"],
    "pertinentNegativeDepth": ["minimal", "standard", "comprehensive"],
    "recommendations": ["inline", "separate", "only_dictated"],
    "categorization": ["always", "mention", "off"],
    "tone": ["subspecialist", "general", "plain"],
    "measurementFormat": ["mm_space", "mm_no_space", "cm"],
    "seriesImageFormat": ["words", "brackets"],
    "locale": ["us", "uk"],
}


def sample_style(rng: random.Random) -> dict[str, Any]:
    """Sample a diverse, realistic per-user preference profile."""
    rec_mode = rng.choices(["inline", "separate", "only_dictated"], weights=[0.45, 0.35, 0.20])[0]
    add_limits = rng.random() < 0.20
    return {
        "writingStyle": rng.choices(["declarative", "narrative"], weights=[0.65, 0.35])[0],
        "findingsStructure": rng.choice(STYLE_AXES["findingsStructure"]),
        "impressionStyle": rng.choice(STYLE_AXES["impressionStyle"]),
        "pertinentNegativeDepth": rng.choice(STYLE_AXES["pertinentNegativeDepth"]),
        "recommendations": rec_mode,
        "sections": {
            "recommendations": {"enabled": rec_mode == "separate", "label": "RECOMMENDATIONS"},
            "limitations": {"enabled": add_limits, "label": "LIMITATIONS"},
        },
        "categorization": rng.choices(["always", "mention", "off"], weights=[0.50, 0.25, 0.25])[0],
        "tone": rng.choices(["subspecialist", "general", "plain"], weights=[0.55, 0.25, 0.20])[0],
        "measurementFormat": rng.choices(["mm_space", "mm_no_space", "cm"], weights=[0.45, 0.35, 0.20])[0],
        "seriesImageFormat": rng.choices(["words", "brackets"], weights=[0.65, 0.35])[0],
        "locale": rng.choices(["us", "uk"], weights=[0.65, 0.35])[0],
    }


def build_user_profile_block(style: dict[str, Any], specialty: str = "radiology") -> str:
    """Exact mirror of geminireporter's buildUserProfileBlock() for smart mode."""
    lines = ["USER PROFILE", f"Specialty: {specialty}", "", "Preferences (apply these — they override any defaults the system instruction states):"]

    imp = style.get("impressionStyle", "paragraphs")
    if imp == "numbered":
        lines.append('- Impression: number every point as "1.", "2.", "3." on separate lines, blank line between.')
    elif imp == "bulleted":
        lines.append('- Impression: "- " bullets, one per line, blank line between.')
    else:
        lines.append("- Impression: plain paragraphs, one finding per paragraph, blank line between. No bullets, no numbers.")

    fs = style.get("findingsStructure", "narrative")
    if fs == "subheaded":
        lines.append("- Findings structure: bold Markdown subheadings per anatomical region (e.g. **Lungs:**), each subheading ALONE on its own line followed by a hard line break, with the 1–3 sentences on the NEXT line (block layout — never inline after the colon). Order the subheadings in canonical anatomical order, NOT the order findings were dictated (formatting only — the FINDINGS ORDER rule still applies).")
    elif fs == "hybrid":
        lines.append("- Findings structure: bold subheadings ONLY for regions with positive findings. Other regions get one-line pertinent negatives under their own specific bold subheading (no generic catch-all). Order everything in canonical anatomical order, NOT dictation order.")
    elif fs == "organ-lines":
        lines.append('- Findings structure: structured paragraphs — one organ per line (plain sentences, no bold subheadings or "Organ:" labels), organs of one region grouped into a block, blank line between blocks. Never merge two organs into one line. Canonical anatomical order, NOT dictation order.')
    elif fs == "paragraph":
        lines.append("- Findings structure: single run-on paragraph, no subheadings. Findings inside still follow canonical anatomical order, NOT the order they were dictated/spoken.")
    else:
        lines.append("- Findings structure: narrative paragraphs grouped by system — group structurally related organs into the same paragraph (2–5 connected sentences each); do NOT emit one finding per line.")

    ws = style.get("writingStyle", "declarative")
    if ws == "declarative":
        lines.append(
            '- Writing style: short, direct radiology statements. Two acceptable forms — pick whichever reads more naturally: '
            '(1) BARE NOUN PHRASE ending with a period — "Right renal calculus." "Diffuse hepatic steatosis." "5 mm right upper lobe nodule." "No focal consolidation." '
            '(2) SUBJECT + STATE VERB when describing a true organ state — "Liver is enlarged, measuring 18 cm." "Heart is normal in size." "Kidneys are normal in size and contour." '
            'HARD-BANNED: "is seen / are seen", "is noted / are noted", "is identified / is observed / is appreciated / is demonstrated / is shown", '
            '"is present / are present", "shows / demonstrates / reveals / displays / exhibits" as introducers, "there is / there are", '
            '"appears / appears to be / can be seen", "exists / occurs / persists / manifests". '
            'Measurements: use "measures" / "measuring" or adjective-style ("4.3 cm lesion"); never bare "dimensions 4.3 cm". '
            'If avoiding a banned verb would produce a malformed sentence, keep the verb. Never produce info-stripped fragments — keep size + laterality + character.'
        )
    else:
        lines.append("- Writing style: narrative / full-sentence in FINDINGS, including linking verbs.")

    secs = style.get("sections", {})
    if style.get("recommendations") == "separate" or secs.get("recommendations", {}).get("enabled"):
        lbl = secs.get("recommendations", {}).get("label", "RECOMMENDATIONS")
        lines.append(f'- Add a "**{lbl}:**" section after IMPRESSION for actionable follow-up; no duplication in IMPRESSION.')
    else:
        lines.append("- Recommendations placement: keep dictated recommendation/suggestion/follow-up INLINE in IMPRESSION. Do NOT emit a separate **RECOMMENDATIONS:** section or heading.")
        if style.get("recommendations") == "only_dictated":
            lines.append("- Recommendations: include only items explicitly dictated. Do not auto-generate.")

    if secs.get("limitations", {}).get("enabled"):
        lbl = secs.get("limitations", {}).get("label", "LIMITATIONS")
        lines.append(f'- Add a "**{lbl}:**" section before IMPRESSION for any study limitations.')

    pnd = style.get("pertinentNegativeDepth", "standard")
    if pnd == "minimal":
        lines.append("- Pertinent negatives: minimal — detail only positives; one concise sentence per remaining region.")
    elif pnd == "standard":
        lines.append('- Pertinent negatives: standard — a positive organ still carries its routine non-contradicted negatives; each silent organ gets a concise sentence NAMING the key excluded items (not a bare "unremarkable"). Content only; do not change findings layout.')
    else:
        lines.append("- Pertinent negatives: comprehensive — full sentence per anatomical structure with adjacent landmarks even when normal; a positive organ states the positive AND its full non-contradicted checklist. Content only; do not change findings layout.")

    cat = style.get("categorization", "always")
    if cat == "off":
        lines.append("- Categorization systems (Lung-RADS, BI-RADS, LI-RADS, etc.): do NOT auto-apply unless the dictation explicitly assigns a category.")
    elif cat == "mention":
        lines.append("- Categorization systems: state the category but do not add management recommendations unless dictated.")

    tone = style.get("tone", "subspecialist")
    if tone == "general":
        lines.append("- Tone: general radiologist voice — shorter sentences, fewer hedges, no academic flourishes.")
    elif tone == "plain":
        lines.append('- Tone: after IMPRESSION, append a "**PATIENT-FRIENDLY SUMMARY:**" at 8th-grade reading level.')

    locale = style.get("locale", "us")
    if locale == "uk":
        lines.append('- Spelling: UK English ("haemorrhage", "oedema", "visualised", "calibre", "tumour", "caecal").')
    else:
        lines.append('- Spelling: US English ("hemorrhage", "edema", "visualized", "caliber", "tumor", "cecal").')

    mf = style.get("measurementFormat", "mm_space")
    if mf == "mm_no_space":
        lines.append('- Measurements: no space between value and unit (e.g. "5.9mm", "2cm").')
    elif mf == "cm":
        lines.append("- Measurements: soft-tissue lesions in cm with one decimal; keep ductal/calculus sizes in mm.")
    else:
        lines.append('- Measurements: single space between value and unit (e.g. "5.9 mm", "2.4 cm").')

    if style.get("seriesImageFormat") == "brackets":
        lines.append('- Series/image numbers: format as "[series/image]" (e.g. [4/102]).')

    return "\n".join(lines)
