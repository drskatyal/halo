# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @drskatyal
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

We post-trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (31.6B total / 3B active hybrid Mamba-2 + MoE architecture) with Halo EP=8 LoRA SFT (`expert_parallel_size=8`, `lora_r=32`, `lora_alpha=64` across attention `q/k/v/o_proj`, Mamba-2 `in_proj/out_proj`, and 128 routed MoE experts `up_proj/down_proj`, `moe_balancing=bias_update`, `merge_expert_lora_on_save=true`, `packing=true`, `max_length=8192`) on 14,996 synthetic de-identified radiology dictations (`sanyamkatyal/geminireporter-smart-generate-15k`) paired with per-user `USER PROFILE` preference directives (writing style, findings layout, impression style, pertinent-negative depth, measurement formatting, US/UK locale, and clinical safety constraints).

Training ran for 2 full epochs (400 steps, ~50M attended tokens) in **20.9 minutes** on **8x H200 on Modal**, automatically folding both PEFT and native EP expert-LoRA weights into a standard servable `NemotronHForCausalLM` checkpoint (`sanyamkatyal/nemotron-3.5-lightning-geminireporter`). Compared to base `Nemotron-3.5-Lightning`, post-training eliminates layout, impression-formatting, and passive-filler violations while boosting measurement retention (`number_keep`) to 97.10%.

## Result

3-seed evaluation (`seeds 42, 43, 44`, 30 held-out test reports, `1x H200`, `batch_size=10`, `max_new_tokens=1400`, `temperature=0.2`, `top_p=0.95`, `enable_thinking=False`):

- Overall score: **0.8810 -> 0.9844 (+10.34 pts)** (Seeds: Base `0.8798 / 0.8827 / 0.8805` vs. Fine-Tuned `0.9891 / 0.9858 / 0.9784`)
- `findings_layout` (subheaded/hybrid/organ-lines): **0.6667 -> 1.0000 (+33.33 pts)**
- `impression_style` (numbered/bulleted/prose): **0.6889 -> 0.9556 (+26.67 pts)**
- `declarative_clean` (zero banned filler verbs): **0.8305 -> 1.0000 (+16.95 pts)**
- `plain_summary` (patient-friendly tone): **0.9222 -> 1.0000 (+7.78 pts)**
- `number_keep` (measurement & value preservation): **0.9078 -> 0.9710 (+6.32 pts)**
- `structure` (EXAM/FINDINGS/IMPRESSION): **0.9519 -> 1.0000 (+4.81 pts)**
- `measurement_fmt` & `laterality_keep`: **1.0000 -> 1.0000**
- `recommendations_sec`: **0.9611 -> 0.9333**
- `MedQA-USMLE` (50-question general clinical QA regression check): **0.7200 (36/50) -> 0.7000 (35/50)** (within 1-question statistical noise)

## How to reproduce

Training (8x H200, ~21 minutes):
```bash
torchrun --nproc_per_node=8 scripts/training/sft.py competition/configs/nemotron-3.5-lightning-smart-generate.yaml --report_to=none
```

3-seed evaluation (1x H200, ~6–7 minutes per model):
```bash
python3 competition/data_gen/eval_nemotron.py --model sanyamkatyal/nemotron-3.5-lightning-geminireporter --eval-data sanyamkatyal/geminireporter-smart-generate-15k --max-samples 30 --seeds 42 43 44 --out eval_nemotron_ft.json
```

## What it builds on

- https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- https://github.com/whitecircle/halo
- https://huggingface.co/datasets/sanyamkatyal/geminireporter-smart-generate-15k

## Limits

Trained on synthetic de-identified dictations (no real patient PHI); intended as a developer/research model and not cleared as a standalone medical device. `recommendations_sec` dipped slightly (`0.9611 -> 0.9333`) and could be refined further with a short Stage 2 SMPO preference pass.

## Acknowledgment

- Rules read and accepted by: @drskatyal, 2026-12-11
