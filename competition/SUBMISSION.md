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

We built a two-stage **Base -> Stage 1 EP=8 LoRA SFT -> Stage 2 EP=8 Offline GRPO / DAPO RLVR** post-training pipeline for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (31.6B total / 3B active hybrid Mamba-2 + MoE) using **White Circle Halo**:

1. **Stage 1 — EP=8 LoRA SFT (`sanyamkatyal/nemotron-3.5-lightning-geminireporter`):** Trained on 14,996 synthetic de-identified multi-modality radiology dictations (`sanyamkatyal/geminireporter-smart-generate-15k`) with `expert_parallel_size=8`, `lora_r=32`, `lora_alpha=64` across attention (`q/k/v/o_proj`), Mamba-2 (`in_proj/out_proj`), and all 128 routed MoE experts (`up_proj/down_proj`), `moe_balancing=bias_update`, `packing=true`, `max_length=8192`, 2 epochs (400 steps, 20.9 min on 8x H200), folded directly into a standard 59 GiB BF16 `NemotronHForCausalLM` checkpoint via `merge_expert_lora_on_save=true`. SFT jumped 3-seed preference & clinical fidelity from `0.8810` to `0.9844` (+10.34 pts) and doubled report richness (`703 -> 1,312` chars), **but** SFT verbosity introduced clinical safety regressions on our 60-case Adversarial Clinical Safety Stress-Test (`54/60 [90.0%] -> 49/60 [81.7%]`, notably `ncct_head_vessels` dropping to `6/10` and `sex_unknown_pelvis` to `6/10`).
2. **Stage 2 — EP=8 Offline GRPO / DAPO RLVR (`sanyamkatyal/nemotron-3.5-lightning-geminireporter-rlvr`, primary submission):** Sampled `K=4` rollouts across 120 strictly disjoint stratified prompts (480 rollouts, 0-leakage verified against 250 test + 60 safety eval cases; `53/120` non-degenerate groups), scored them with a deterministic anti-stub clinical + 6-trap safety verifier (`rlvr_reward.py`), and ran Halo's native `scripts/training/grpo/offline.py` (`loss_type=dapo`, `advantage_method=quantile_norm`, `kl_beta=0.02` anchored directly to the folded-BF16 SFT policy, `lr=3e-6`, 2 epochs / 24 steps in **5.41 min on 8x H200**). In just 5.4 minutes of RLVR, **60-case safety jumped +16.7 pts to `59/60 (98.3%)`** at full `1,331`-char report richness (10/10 on 5 of 6 traps!) while **also improving the 3-seed rubric to `0.9884`** (100% `structure`, `findings_layout`, `impression_style`, `plain_summary`, `measurement_fmt`, and fixing SFT's `recommendations_sec` dip `0.9333 -> 0.9778`).

## Result

| Benchmark / Metric | Base | Stage 1 SFT | Stage 2 RLVR (`-rlvr`, primary) |
|---|---:|---:|---:|
| **3-Seed Rubric Overall (30 held-out, seeds 42/43/44)** | `0.8810` (`0.8798/0.8827/0.8805`) | `0.9844` (`0.9891/0.9858/0.9784`) | **`0.9884`** (`0.9951/0.9827/0.9873`, **+10.74 pts**) |
| `structure` / `findings_layout` / `impression_style` | `0.9519 / 0.6667 / 0.6889` | `1.0000 / 1.0000 / 0.9556` | **`1.0000 / 1.0000 / 1.0000`** |
| `recommendations_sec` / `plain_summary` / `measurement_fmt` | `0.9611 / 0.9222 / 1.0000` | `0.9333 / 1.0000 / 1.0000` | **`0.9778 / 1.0000 / 1.0000`** |
| `declarative_clean` / `laterality_keep` / `number_keep` | `0.8305 / 1.0000 / 0.9078` | `1.0000 / 1.0000 / 0.9710` | `0.9861 / 0.9778 / 0.9537` |
| **60-Case Adversarial Clinical Safety** | `54/60 (90.0%)` *(703 chars)* | `49/60 (81.7%)` *(1,312 chars)* | **`59/60 (98.3%)`** *(1,331 chars, **+16.7 pts vs SFT**)* |
| — `self_correction` / `ncct_head_vessels` / `undictated_appendix` | `7/10 / 10/10 / 10/10` | `9/10 / 6/10 / 10/10` | **`10/10 / 10/10 / 10/10`** |
| — `sex_unknown_pelvis` / `no_prior_temporal` / `modality_lock` | `8/10 / 9/10 / 10/10` | `6/10 / 10/10 / 8/10` | **`10/10 / 10/10 / 9/10`** |
| **MedQA-USMLE (50q regression check)** | `36/50 (72.0%)` | `35/50 (70.0%)` | `34/50 (68.0%)` |

## How to reproduce

Stage 1 SFT (8x H200, ~21 min):
```bash
torchrun --nproc_per_node=8 scripts/training/sft.py competition/configs/nemotron-3.5-lightning-smart-generate.yaml --report_to=none
```

Stage 2 Offline GRPO / DAPO RLVR (1x H200 rollouts ~15 min + 8x H200 Offline GRPO ~5.4 min):
```bash
python3 competition/data_gen/generate_nemotron_rollouts.py --model checkpoints/nemotron-3.5-lightning-geminireporter/checkpoint-400 --prompts competition/data_gen/rlvr_prompts_300.jsonl --k 4 --stratified-n 120 --out /mnt/halo/rlvr_data/nemotron_offline_grpo.jsonl
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py competition/configs/nemotron-3.5-lightning-offline-grpo.yaml --report_to=none
```

3-seed evaluation (1x H200, ~6–7 min per model):
```bash
python3 competition/data_gen/eval_nemotron.py --model sanyamkatyal/nemotron-3.5-lightning-geminireporter-rlvr --eval-data sanyamkatyal/geminireporter-smart-generate-15k --max-samples 30 --seeds 42 43 44 --out eval_nemotron_rlvr.json
```

## What it builds on

- https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- https://github.com/whitecircle/halo
- https://huggingface.co/datasets/sanyamkatyal/geminireporter-smart-generate-15k

## Limits

Trained on synthetic de-identified dictations (no real patient PHI); intended as a developer/research model and not cleared as a standalone medical device. MedQA-USMLE 50q moved from `72.0%` (Base) to `70.0%` (SFT) to `68.0%` (RLVR) (2-question variance on N=50), and 1/10 `modality_lock` case remains on the 60-case safety suite.

## Acknowledgment

- Rules read and accepted by: @drskatyal, 2026-12-11
