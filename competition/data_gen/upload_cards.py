"""Upload polished HF Model Card and Dataset Card."""

from huggingface_hub import HfApi

MODEL_CARD = """---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: apache-2.0
tags:
  - halo-competition
  - ft-inkling
  - inkling2
  - radiology
  - medical-ai
  - lora
datasets:
  - sanyamkatyal/geminireporter-smart-generate-15k
---

# Inkling-2-Mini: Preference-Controlled Radiology Report Generation (Halo Competition `ft-inkling`)

Post-trained **thinkingmachines/Inkling-2-Mini** LoRA adapter (`r=32, alpha=64`, 2 epochs on 1x NVIDIA H200 via Modal + White Circle Halo) on 14,996 synthetic de-identified multi-modality radiology dictations paired with FlowRad (`geminireporter`) per-user `USER PROFILE` preference directives.

- **Writeup & Side-by-Side Examples:** https://huggingface.co/spaces/sanyamkatyal/inkling2-mini-geminireporter-writeup
- **Dataset (15,246 reports):** https://huggingface.co/datasets/sanyamkatyal/geminireporter-smart-generate-15k
- **Code & Recipe:** https://github.com/drskatyal/halo/tree/work
- **Team Lead:** @drskatyal

## 3-Seed Evaluation Results (Seeds 42, 43, 44 — 30 Held-Out Cases)

| Metric | Base `Inkling-2-Mini` | Epoch 1 SFT | **Epoch 2 SFT (This Checkpoint)** |
|---|---:|---:|---:|
| **Overall Score (Mean 3 Seeds)** | `0.9191` | `0.9400` | **`0.9600`** |
| **Structure (`EXAM`/`FINDINGS`/`IMPRESSION`)** | `0.9407` | `0.9849` | **`1.0000`** |
| **Impression Style (`numbered`/`bulleted`/prose)** | `0.8778` | `0.9548` | **`1.0000`** |
| **Findings Layout (`subheaded`/`hybrid`/`organ-lines`)** | `0.6667` | `0.7977` | **`0.8000`** |
| **Declarative Banned-Verb Compliance** | `0.9695` | `1.0000` | **`0.9972`** |
| **Laterality Preservation** | `0.9593` | `1.0000` | **`1.0000`** |
| **Number / Measurement Preservation** | `0.8743` | `0.8680` | **`0.8984`** |

## Intended Use & Disclaimer
Research and developer checkpoint trained on synthetic de-identified clinical dictations (no real patient PHI). Not cleared as a standalone medical device; all clinical reports require review and sign-off by a qualified radiologist.
"""

DATASET_CARD = """---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo-competition
  - ft-inkling
  - radiology
  - medical-ai
  - synthetic
---

# FlowRad (`geminireporter`) Smart Generate 15K Radiology Dataset

15,246 synthetic, de-identified radiology dictations paired with per-user `USER PROFILE` preference directives and structured reports distilled from `models/gemini-4-hydrogen` (`LOW` thinking with `include_thoughts=True`) for the **White Circle Halo Competition (`ft-inkling`)**.

- **Splits:** `train` (`14,996` rows) / `test` (`250` held-out rows)
- **Writeup:** https://huggingface.co/spaces/sanyamkatyal/inkling2-mini-geminireporter-writeup
- **Trained Checkpoint:** https://huggingface.co/sanyamkatyal/inkling2-mini-geminireporter-e2

## Modality Breakdown (15,246 Total)
- **MRI (incl. granular MSK finger/thumb/hand/wrist/knee/spine):** `5,548`
- **CT (Brain, Chest, Cardiac, Abdo/Pelvis):** `3,074`
- **Ultrasound (Abdo, OB/GYN, Doppler, Small Parts):** `1,750`
- **X-Ray:** `1,025`
- **Mammography / PET-CT:** `1,024`
- **MSK X-Ray / US:** `725`
- **Pediatric Radiology:** `700`
- **Nuclear Medicine / Cardiac MRI:** `700`
- **Fluoroscopy / IR / DEXA:** `700`
- Includes ~30% normal/unremarkable studies across all modalities and zero real patient PHI.
"""

api = HfApi()
api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"), path_in_repo="README.md", repo_id="sanyamkatyal/inkling2-mini-geminireporter-e2", repo_type="model")
api.upload_file(path_or_fileobj=DATASET_CARD.encode("utf-8"), path_in_repo="README.md", repo_id="sanyamkatyal/geminireporter-smart-generate-15k", repo_type="dataset")
print("Updated HF Model Card & Dataset Card!")
