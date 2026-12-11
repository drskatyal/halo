# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @drskatyal
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with Halo (`lora_r=32`, `lora_alpha=64`, `max_length=8192`, `packing=true`, `reasoning_effort_field=reasoning_effort`) on 14,996 synthetic de-identified radiology dictations paired with per-user `USER PROFILE` preference directives (writing style, findings layout, impression style, pertinent-negative depth, measurement formatting, US/UK locale, and clinical safety constraints) across all major imaging modalities, including granular MSK and ~30% normal studies. Compacting the system directive allowed 5-6 reports to pack per 8k sequence and enabled 2 full epochs on 1x H200 on Modal. Compared to base `Inkling-2-Mini`, the fine-tuned model eliminates layout and impression-formatting slips while preserving 100% laterality and near-100% declarative banned-verb compliance.

## Result

3-seed evaluation (`seeds 42, 43, 44`, 30 held-out test cases, `1x H200`, `batch_size=10`, `max_new_tokens=1800`, `temperature=0.2`, `reasoning_effort=low`):
- Overall score: **0.9639 -> 0.9843** (Seeds: 0.9840 / 0.9830 / 0.9858 vs. Base 0.9541 / 0.9772 / 0.9604)
- `findings_layout` (subheaded/hybrid/organ-lines): **0.8555 -> 1.0000** (+14.45 pts)
- `number_keep` (measurement & number preservation): **0.8361 -> 0.9139** (+7.78 pts)
- `declarative_clean` (zero banned filler verbs): **0.9833 -> 1.0000**
- `structure` / `impression_style` / `laterality_keep` / `plain_summary` / `measurement_fmt`: **1.0000**
- `MedQA-USMLE` (50-question general clinical QA regression check): **0.8400 -> 0.8600** (zero regression)

## How to reproduce

```bash
python3 competition/data_gen/eval_smart_generate.py --model sanyamkatyal/inkling2-mini-geminireporter-s2 --eval-data sanyamkatyal/geminireporter-smart-generate-15k --max-samples 30 --seeds 42 43 44 --out eval_ft_s2_v2.json
```

1x NVIDIA H200 GPU, ~25 minutes for full 3-seed evaluation.

## What it builds on

- https://huggingface.co/thinkingmachines/Inkling-2-Mini
- https://github.com/whitecircle/halo

## Limits

Trained on synthetic de-identified dictations (no real patient PHI); intended as a developer/research model and not cleared as a standalone medical device. `findings_layout` (0.80) and unit-converted `number_keep` (0.90) leave headroom for Stage 2 preference/RL tuning.

## Acknowledgment

- Rules read and accepted by: @drskatyal, 2026-12-10
