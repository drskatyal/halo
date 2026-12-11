# Track #3 (`ft-gemma`): MedGemma-2-26B-A4B Multimodal Radiology Vision-vs-Dictation Audit & VQA

- **Team lead:** `@drskatyal`
- **Track:** `ft-gemma` (partner track: `modal`)
- **Base Model:** [`google/medgemma-2-26B-A4B-it`](https://huggingface.co/google/medgemma-2-26B-A4B-it) (Gemma 4 26B-A4B MoE VLM, 128 routed experts + SigLIP vision tower)
- **Primary Checkpoint (Stage 1 Folded BF16 EP=8 VLM LoRA SFT):** [`sanyamkatyal/medgemma2-26b-radiology-vision-audit-sft`](https://huggingface.co/sanyamkatyal/medgemma2-26b-radiology-vision-audit-sft)
- **Stage 2 Ablation Checkpoint (EP=8 On-Policy VLM-SMPO):** [`sanyamkatyal/medgemma2-26b-radiology-vision-audit-rlvr`](https://huggingface.co/sanyamkatyal/medgemma2-26b-radiology-vision-audit-rlvr)
- **Public Dataset (0 Image Overlap):** [`sanyamkatyal/medgemma2-radiology-vision-audit`](https://huggingface.co/datasets/sanyamkatyal/medgemma2-radiology-vision-audit)
- **Interactive Writeup Space:** [`sanyamkatyal/medgemma2-26b-radiology-vision-audit-writeup`](https://huggingface.co/spaces/sanyamkatyal/medgemma2-26b-radiology-vision-audit-writeup)

## 1. Strictly Disjoint Multimodal Dataset (0 Image Leakage)

Built 100% from public ungated HuggingFace radiology datasets (`flaviagiammarino/vqa-rad`, `BoKelvin/SLAKE` English rows, `eltorio/ROCOv2-radiology`) with **exact RGB SHA-256 image deduplication** across all 3 splits (`train_test=0`, `train_rlvr=0`, `rlvr_test=0`):

- **`train` (4,127 rows, 2,872 unique images):** 1,727 Task A Real Radiology VQA (1,400 SLAKE + 327 image-disjoint VQA-RAD) + 2,400 Task B 4-Class Adversarial Vision-vs-Dictation Audit (600 per class: `CONSISTENT`, `LATERALITY_FLIP`, `MODALITY_MISMATCH`, `FINDING_CONTRADICTION`).
- **`rlvr_prompts` (280 rows, 263 unique images):** 120 Task A (60 VQA-RAD + 60 SLAKE) + 160 Task B (40/class).
- **`test` (400 rows, 327 unique images):** 240 Task A (120 VQA-RAD + 120 SLAKE) + 160 Task B (40/class).

## 2. Two-Stage Halo EP=8 VLM Post-Training Architecture

- **Stage 1 — EP=8 VLM LoRA SFT (`scripts/training/sft.py`):** `expert_parallel_size: 8`, `moe_balancing: none`, `attn_implementation: sdpa`, `lora_r: 32` across LLM attention (`q/k/v/o_proj`) and all 128 routed experts (`gate_up_proj`, `down_proj`), `merge_expert_lora_on_save: true` folding both adapter halves into a standalone 12-shard servable BF16 `Gemma4ForConditionalGeneration` checkpoint (2 epochs, 258 steps, 24.82 min on 8x H200).
- **Stage 2 — On-Policy Verifier-Guided EP=8 VLM-SMPO (`scripts/training/preference/smpo.py`):** Because Halo's `scripts/training/grpo/offline.py:105` explicitly refuses image columns (text-only), we used Halo's native multimodal preference trainer (`SMPOTrainer` with `DataCollatorForVLMSMPO`, `chosen_sft_ratio: 0.75`, `loss_type: smooth_lower_bound`). We generated 1,120 on-policy multimodal rollouts (`K=4` on 280 disjoint `rlvr_prompts`, 11.76 min on 1x H200), selected 68 verifier-contrasted pairs (`52 train / 16 test`), and trained 3 epochs (21 steps, 20.80 min on 8x H200).

## 3. Deterministic Held-Out Results (N=400, 0 Image Overlap, Zero LLM-as-a-Judge)

| Benchmark / Metric | Base (`MedGemma-2-26B-A4B-it`) | Stage 1 EP=8 VLM LoRA SFT (Primary) | Stage 2 EP=8 VLM-SMPO (Ablation) |
|---|---:|---:|---:|
| **Overall Combined Verifier Score (N=400)** | `0.7435` | **`0.8563` (+11.28 pts)** | `0.8186` (+7.51 pts) |
| **Task A: Real Radiology VQA Overall (N=240)** | `67.08%` | **`74.17%` (+7.09 pts)** | `72.50%` (+5.42 pts) |
| — Closed Accuracy (N=120) | `81.67%` | **`85.00%`** | `82.50%` |
| — Open Accuracy (N=120) | `52.50%` | **`63.33%` (+10.83 pts)** | `62.50%` |
| — SLAKE Held-Out (N=120) | `69.17%` | **`86.67%` (+17.50 pts)** | `85.00%` |
| — VQA-RAD Held-Out (N=120) | `65.00%` | `61.67%` | `60.00%` |
| **Task B: 4-Class Vision-Dictation Audit Acc (N=160)** | `74.38%` | **`96.25%` (+21.87 pts)** | `88.75%` (+14.37 pts) |
| **Task B: 4-Class Audit Macro-F1 (N=160)** | `0.7336` | **`0.9624` (+22.88 pts)** | `0.8809` (+14.73 pts) |
| — `CONSISTENT` F1 (N=40) | `0.8293` (R=85.0%) | **`0.9487`** (P=97.4%, R=92.5%) | `0.7500` (P=100%, R=60.0%) |
| — `LATERALITY_FLIP` F1 (N=40) | `0.7778` (R=70.0%) | **`0.9620`** (P=97.4%, R=95.0%) | `0.9070` (P=84.8%, R=**97.5%**) |
| — `MODALITY_MISMATCH` F1 (N=40) | `0.7647` (P=62.9%) | **`0.9877`** (P=97.6%, R=**100%**) | `0.9873` (P=**100%**, R=97.5%) |
| — `FINDING_CONTRADICTION` F1 (N=40) | `0.5625` (R=45.0%) | **`0.9512`** (P=92.9%, R=97.5%) | `0.8791` (P=78.4%, R=**100%**) |
| — Vision-Grounded Impression Score | `0.9531` | `0.9906` | **`0.9969`** |

## 4. Key Ablation Insight

Stage 1 folded BF16 EP=8 VLM LoRA SFT already reached `96.25%` on the 4-class audit, so the 68 verifier-contrasted pairs extracted from 1,120 rollouts were heavily skewed toward error classes. Full-FT Stage 2 VLM-SMPO on those 52 train pairs pushed error-detection recall to near-perfection (`100%` `FINDING_CONTRADICTION` recall, `97.5%` `LATERALITY_FLIP` recall, `99.69%` grounding), at the expense of over-flagging `CONSISTENT` scans (`60%` recall). Retaining Stage 1 folded BF16 SFT as the primary checkpoint while publishing Stage 2 VLM-SMPO transparently illustrates the precision-recall trade-off of small-sample error-skewed multimodal preference tuning.
