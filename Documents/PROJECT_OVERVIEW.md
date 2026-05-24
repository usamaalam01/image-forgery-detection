# Image Forgery Detection — Project Overview

> A dual-branch CNN that learns from **what an image looks like** *and* **how its compression history is written into it**, then decides: authentic, forged, or uncertain.

[![Status](https://img.shields.io/badge/status-pre--implementation-blue)](#) [![Duration](https://img.shields.io/badge/duration-4--6%20weeks-green)](#) [![Team](https://img.shields.io/badge/team-2%20students-orange)](#) [![Stack](https://img.shields.io/badge/stack-TF%202.17%20·%20Keras%203-yellow)](#)

---

## At a glance

|  |  |
|---|---|
| **Course** | Deep Learning, Postgraduate Diploma |
| **Type** | Group project (2 students), pair-programmed |
| **Timeline** | 4–6 weeks from 2026-05-19 |
| **Compute** | Google Colab Free / Kaggle (T4 GPU) |
| **Deliverable** | One hosted HuggingFace Space — a live web demo |
| **Source of truth** | [PROJECT_SCOPE.md](PROJECT_SCOPE.md) |

---

## The problem we're solving

Image editing tools — including AI-powered ones — have made it trivial to splice, copy, paste, and re-touch photographs. Spotting a manipulated image with the naked eye is hard, and the cost of being wrong can be reputational, legal, or evidentiary.

Pixel-level forensic cues survive even when the visible edit is convincing. Our model looks at **both** the pixels *and* a hidden forensic residual to decide whether an image is what it claims to be.

---

## The approach — one picture

```
                 ┌──────────────────────────────────────────┐
                 │            INPUT  (single JPG / PNG)      │
                 └──────────────────────────────────────────┘
                                    │
              ┌─────────────────────┴─────────────────────┐
              │                                             │
              ▼                                             ▼
   ┌──────────────────────┐                  ┌────────────────────────┐
   │  RGB pixels          │                  │  ELA residual          │
   │  224 × 224 × 3       │                  │  | img − jpeg_q90(img)│
   │                      │                  │                        │
   │  ResNet50            │                  │  3-block CNN           │
   │  (ImageNet pretrained)                 │  (from scratch)         │
   │  → 2048-d features   │                  │  → 128-d features      │
   └──────────────────────┘                  └────────────────────────┘
              │                                             │
              └─────────────────────┬─────────────────────┘
                                    ▼
                       ┌──────────────────────┐
                       │  Concatenate 2176-d  │
                       │  Dense(256) + Dropout│
                       │  Dense(1, sigmoid)   │
                       └──────────────────────┘
                                    │
                                    ▼
                  ┌──────────────────────────────────────┐
                  │  authentic   |   forged   |  uncertain │
                  │   + confidence + Grad-CAM heatmap     │
                  └──────────────────────────────────────┘
```

**Why two branches?**
- The **RGB branch** sees what humans see — shapes, textures, edges.
- The **ELA branch** sees what JPEG sees — compression error patterns that get scrambled where an image has been edited and re-saved.

Splicing two photographs leaves both branches with something to talk about: the spatial branch may spot semantic seams; the ELA branch sees the discontinuity in compression history.

---

## What we'll prove (the 3-way ablation)

We train **three** models on the same data, same seed, same schedule:

| Model | Sees | Purpose |
|:---:|---|---|
| **M1** | RGB only | Spatial-only baseline — how far you get with semantic features alone |
| **M2** | ELA only | Forensic-only baseline — how far you get with the residual alone |
| **M3** | RGB + ELA | The deployed model — the fused architecture |

**The thesis:** if the noise-fingerprint signal really carries new information, **M3 should beat M1 by at least 3 AUC points** on a held-out test set, with bootstrap confidence intervals that don't overlap zero.

If it does, the ablation chart speaks for itself.

---

## Dataset

**[CASIA v2.0](https://github.com/namtpham/casia2groundtruth)** (research-use license) via the Kaggle mirror `divg07/casia-20-image-tampering-detection-dataset`.

| | Count |
|---|---:|
| Authentic images | ~7,491 |
| Tampered images (splicing + copy-move) | ~5,123 |
| **Total** | **~12,614** |

Split **70 / 15 / 15** (train / val / test), grouped by the **first source-image ID** parsed from each filename. This stops near-duplicate authentic / tampered pairs from leaking across splits — a subtle trap that has inflated published numbers on this dataset for years.

---

## What you'll see at submission

The demo is a **live HuggingFace Space**. Two pages:

### Page 1 — Predict
- Drag-and-drop an image (JPG or PNG, ≤ 10 MB).
- Get back: a label (**authentic** / **forged** / **uncertain**), a confidence bar, and a Grad-CAM heatmap showing where the model is paying attention.
- Three curated "try me" sample images for instant validation.

### Page 2 — Training Metrics
- Pick M1, M2, or M3 from a dropdown.
- See: training-vs-validation loss curves, per-epoch AUC / precision / recall / F1, the confusion matrix, overlaid ROC and PR curves, and a summary metrics table with bootstrap 95% CIs.
- Reads cached artefacts committed to the repo — no live retraining.

---

## Acceptance criteria

| # | Criterion |
|:---:|---|
| 1 | Demo URL live on HuggingFace Spaces, returns a prediction in **≤ 3 seconds** on CPU |
| 2 | **M3 test AUC ≥ 0.90** |
| 3 | **M3 test F1 ≥ 0.85** |
| 4 | **(M3 − M1) test AUC ≥ 0.03** — the dual-branch thesis is empirically defensible |
| 5 | Bootstrap 95% CI on the M3 − M1 advantage excludes zero |
| 6 | `pytest tests/ -q` is green on a fresh clone |
| 7 | Anyone can clone the repo and run inference in **three shell commands** |

---

## Six-week plan

| Week | Goal |
|:---:|---|
| **1** | Data pipeline, ELA caching, M1 baseline trains end-to-end, hello-world HF Space deployed. |
| **2** | M2 and M3 trained on validation; Grad-CAM working; pytest suite expanded. |
| **3** | Hyperparameter tuning, bootstrap CIs computed, ablation report notebook populated, weights pushed to HF Hub. |
| **4** | Streamlit Predict page + Training Metrics page built; demo Space loads real weights; latency profiled. |
| **5** | README, model card, documentation polish; optional robustness study if buffer remains. |
| **6** | Pre-warm Space, walk the acceptance checklist, hand over the demo URL. |

---

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| Framework | TensorFlow 2.17 / Keras 3 (Functional API, mixed precision) |
| Backbone | ResNet50 (ImageNet-pretrained) |
| Forensic feature | Error Level Analysis (ELA) at JPEG quality 90 |
| Demo | Streamlit (multi-page) on HuggingFace Spaces, free tier |
| Code | GitHub (public, MIT license), `ruff` formatter, Google-style docstrings |
| Weights | HuggingFace Hub with model card |
| Tracking | `run_log.csv` per training run; `pytest` for tests |
| Determinism | Seed = 42 everywhere, op determinism enabled |

---

## Honest framing

This is a research demonstration, **not a forensic tool**. A few points we'll state plainly in the model card and the app's About section:

- The model is trained on **splicing and copy-move** forgeries from CASIA v2. It is **not** trained for deepfake faces, in-painting, or contrast-only edits.
- Our forensic branch uses **ELA** (compression-history residual), which is related to but distinct from **PRNU** (sensor-noise fingerprinting). ELA finds JPEG compression inconsistencies; it does not authenticate camera origin.
- False positives are expected. The output is **not** suitable for legal, journalistic, or evidentiary use without expert manual review.
- We report single-seed point estimates with bootstrap confidence intervals. This is a class project, not a multi-seed peer-reviewed study.

---

## Risks we've already named (and how we'll handle them)

| Risk | How we'll catch it |
|---|---|
| CASIA v2 source-image leakage inflating metrics | First-source-ID grouped split + a pytest assertion that no source ID appears in two splits |
| M3 fails to beat M1 by 3 AUC points | A documented diagnostic playbook with six overfit and four underfit escalations; stop-rule at three attempts |
| Colab session disconnects mid-training | Per-epoch checkpointing to Google Drive; documented one-line resume command |
| HuggingFace Space cold-start on grading day | Pre-warm 30 minutes ahead; keep a screenshot and the GitHub repo as fallback |
| ELA forensic signal accidentally killed by augmentation | A pytest test that snapshots the augmentation list and rejects any JPEG / Gaussian-noise transform |

The full risk register (R1–R13) lives in [PROJECT_SCOPE.md §7](PROJECT_SCOPE.md#7-risks--mitigations).

---

## Where to read next

| If you want… | Read |
|---|---|
| The full engineering spec | [PROJECT_SCOPE.md](PROJECT_SCOPE.md) |
| Architectural decisions and why we made them | [PROJECT_SCOPE.md §9 Decision Log](PROJECT_SCOPE.md#9-decision-log) (R1 through R7) |
| What's deliberately out of scope | [PROJECT_SCOPE.md §4 Non-Goals](PROJECT_SCOPE.md#4-non-goals-explicit) |
| The diagnostic playbook for tuning | [PROJECT_SCOPE.md §5.9](PROJECT_SCOPE.md#59-overfit--underfit-playbook) |
| The original (over-scoped) brief from the syllabus | [DL Project Evaluation_Selection and Plan.md](DL%20Project%20Evaluation_Selection%20and%20Plan.md) |
