# Image Forgery Detection — CNN + Noise Fingerprint

A dual-branch CNN (ImageNet-pretrained ResNet50 over RGB + small CNN over ELA residuals) for detecting splicing and copy-move manipulation in JPEG images. Trained on **CASIA v2**, deployed as a **HuggingFace Space** with an upload UI and a training-metrics dashboard.

> Deep Learning class project · Team of 2 · 4–6 weeks · TensorFlow 2.17 / Keras 3 · Python 3.11

---

## Status

**Pre-implementation.** Scope is locked through Decision Log rounds R1–R8 (see `Documents/PROJECT_SCOPE.md` §9). Code begins per the Week 1 Day 1 gating tasks in §8 Phase Plan.

## What's in this repo right now

| File | Purpose |
|---|---|
| [`Documents/PROJECT_SCOPE.md`](Documents/PROJECT_SCOPE.md) | **Source of truth** — engineering spec, success criteria, constraints, non-goals, architecture, training/eval protocol, test plan, decision log, code/logging/comment conventions. Read this before implementing anything. |
| [`Documents/PROJECT_SCOPE.html`](Documents/PROJECT_SCOPE.html) | Rendered HTML view of the scope (self-contained — open in any browser). |
| [`Documents/PROJECT_OVERVIEW.md`](Documents/PROJECT_OVERVIEW.md) | Stakeholder-friendly one-pager (problem framing, architecture sketch, acceptance criteria, phase plan, honest framing). |
| [`Documents/DL Project Evaluation_Selection and Plan.md`](Documents/DL%20Project%20Evaluation_Selection%20and%20Plan.md) | The original syllabus brief that ranked 17 candidate projects. Image Forgery Detection scored 105/120. Preserved for traceability. |

## What the project does (TL;DR)

1. **Input:** a single JPG/PNG image.
2. **Pipeline:**
   - RGB branch — ResNet50 looks at the visible pixels.
   - ELA branch — a small CNN looks at the **JPEG compression-error residual** (regions tampered after the original capture leave a different compression history).
3. **Fusion:** concatenate both branches' GAP features → Dense head → sigmoid.
4. **Output:** `authentic` / `forged` / `uncertain` + confidence + a Grad-CAM attention overlay.

The empirical contribution is a **3-way ablation**: M1 (spatial only) vs M2 (ELA only) vs M3 (fused). Acceptance requires M3 to beat M1 by ≥ 0.03 test AUC.

## Quickstart (will populate as implementation lands)

```bash
# Once src/ exists
pip install -r requirements.txt
python -m src.infer path/to/image.jpg
```

## Team

Two contributors, pair-programming the Day 1 kickoff and end-of-Week-4 / Week-6 reviews, parallel-tracked otherwise. Track-split, file ownership, hand-off milestones, and conflict-avoidance rules are in [`Documents/PROJECT_SCOPE.md`](Documents/PROJECT_SCOPE.md) §8.1.

## License

MIT — see [LICENSE](LICENSE).
