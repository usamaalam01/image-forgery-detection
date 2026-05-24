# PROJECT_SCOPE.md — Image Forgery Detection (CNN + Noise Fingerprint)

> Deep Learning Class Project · Team of 2 · 4–6 weeks · Colab Free / Kaggle · TensorFlow / Keras · CASIA v2
> Last updated: 2026-05-24 (R8 — roles & responsibilities track split)
> Source brief (deprecated, over-scoped): [DL Project Evaluation_Selection and Plan.md](DL%20Project%20Evaluation_Selection%20and%20Plan.md)

## 1. Intent

Build a working, hosted image-forgery-detection web app, backed by a **dual-branch CNN** that fuses:

- a **spatial branch** (ImageNet-pretrained ResNet50 over RGB pixels), and
- an **ELA forensic branch** (small CNN over Error Level Analysis residuals),

trained and evaluated on **CASIA v2**, deployed as a **HuggingFace Space** that accepts an image upload and returns a label (authentic / forged), a confidence score, and a Grad-CAM attention overlay. A second Streamlit page presents the training-metrics dashboard (loss/AUC/PR curves, confusion matrices, summary table) for the M1/M2/M3 ablation.

The project's contribution is empirical: demonstrate, via a 3-way ablation, that the fused dual-branch model outperforms either branch alone on the same test split — i.e., that the noise-fingerprint signal carries information the spatial backbone misses.

The project is **not** a production system. The source brief's FastAPI/Neon/K8s scaffolding is explicitly excluded; the deployable artefact is a HuggingFace Space.

## 2. Success Criteria

### 2.1 Academic (deliverable)
- Working, publicly accessible **HuggingFace Space** demonstrating M3 (fused dual-branch) at a stable URL, with a **Predict** page and a **Training Metrics** page (multi-page Streamlit).
- App accepts a single JPG/PNG ≤ 10 MB upload and returns label, confidence, and Grad-CAM overlay within ≤ 3 s on the Space's CPU runtime.
- 3–4 curated sample images embedded as "try me" buttons in the Predict page.
- Training Metrics page renders per-model curves, ROC/PR, confusion matrix, and a summary table with bootstrap 95% CIs.

### 2.2 Technical (measurable)
- **M3 test AUC ≥ 0.90** on the held-out CASIA v2 test split.
- **M3 test F1 ≥ 0.85** (at the val-tuned threshold, applied frozen to test).
- **(M3 − M1) test AUC ≥ 0.03** — the fused model must beat the spatial-only baseline by ≥ 3 AUC points to validate the dual-branch thesis.
- All three models (M1, M2, M3) evaluated on the identical, locked test split with the same seed.
- **Pytest suite green** (`pytest tests/ -q`) before submission.

### 2.3 Communication
- Public GitHub repo with quickstart README, pinned `requirements.txt`, runnable inference command, and `pytest` command.
- Trained M3 weights hosted on HuggingFace Hub with a model card.
- Notebook `03_ablation_report.ipynb` rendering the M1/M2/M3 comparison table and confusion matrices.

## 3. Constraints

| Axis | Value |
|---|---|
| Timeline | 4–6 weeks from 2026-05-19 |
| Effort | ~10 hrs/week per person, pair-programmed → ~10 hrs/week of throughput |
| Team | 2 students, pair programming on every component |
| Compute | Google Colab Free / Kaggle (T4 GPU, ~15 GB VRAM, session limits) |
| Framework | TensorFlow / Keras (Functional API) |
| Python | 3.11 |
| TensorFlow | 2.17.x (Keras 3 default) |
| License (repo) | MIT |
| Formatter | `ruff format` (see §15) |
| Backbone | ResNet50, ImageNet-pretrained |
| Dataset | CASIA v2.0 (≈ 12.6k images), Kaggle-hosted, research-use license |
| Demo host | HuggingFace Spaces (Streamlit SDK, multi-page), free tier |
| Code host | Public GitHub repo |
| Weights host | HuggingFace Hub |
| Determinism | seed = 42 everywhere; op determinism enabled |

## 4. Non-Goals (explicit)

These items appeared in the source brief or are common scope-creep traps. They are **explicitly out of scope** unless reinstated:

- **User-managed FastAPI gateway, Neon Postgres, Dockerfile, local Kubernetes** — the source brief's "MaaS" deployment scaffold. Replaced by HuggingFace Spaces. (Note: HF Spaces builds your app inside a managed Docker container under the hood — that managed build is allowed; we just don't author or maintain a Dockerfile.)
- **XLA `jit_compile=True`** — fragile on Colab with dynamic preprocessing; marginal speedup at our scale.
- **Pixel-level localization / segmentation head** — Grad-CAM visualization only, no trained mask output.
- **Multi-class forgery-type classification** — binary detection only.
- **Cross-dataset evaluation** (e.g., Coverage, IMD2020) — CASIA v2 only.
- **Forensic branches beyond ELA** — no FFT/DCT branch, no SRM noise filters, no PRNU.
- **Backbones other than ResNet50** — no EfficientNet/MobileNet ablations.
- **JPEG-quality sweep on ELA** — not part of core ablations.
- **Real-time / video forgery detection** — single-image only.
- **Robustness tests (JPEG/resize/noise)** — STRETCH only; if buffer remains in Weeks 5–6.
- **Written report (PDF / IEEE format), slide deck, recorded video** — class only requires a hosted demo.
- **From-scratch backbone (no pretrained weights)** — class allows pretrained.
- **CI (GitHub Actions), pre-commit hooks** — student-project scope omits these. Tests run locally (`pytest`) before pushing.
- **Test coverage > 60% or unit tests on every helper** — only the high-risk pure functions get tests; see §13.

## 5. Technical Specification

### 5.1 Task formulation
- **Input:** single RGB image, geometry-normalized to 224 × 224 (see §5.2 for the exact recipe).
- **Output:** `{ label: 'authentic' | 'forged', confidence: float ∈ [0,1], display: 'authentic' | 'forged' | 'uncertain' }` — the model outputs a binary sigmoid; the UI renders an "Uncertain" pill when `confidence` falls in the [0.45, 0.55] band. **"Uncertain" is a UI display state, not a third model class.** Plus a Grad-CAM heatmap (visualization only).
- **Loss:** binary cross-entropy.
- **Class imbalance handling:** Keras `class_weight=` argument with weights from `sklearn.utils.class_weight.compute_class_weight('balanced', ...)`. No oversampling, no focal loss.
- **Decision threshold:** sweep thresholds 0.05–0.95 (step 0.01) on the validation set, pick the one maximizing F1, lock that value, apply frozen to the test set. Reported in the model card.
- **Confidence band UI:** score ∈ [0.45, 0.55] → app shows an "Uncertain" pill (not a binary label).

### 5.2 Dataset (CASIA v2)
- **Source:** Kaggle dataset `divg07/casia-20-image-tampering-detection-dataset`. Download via `scripts/download_data.py` (uses `kaggle` CLI) into `data/raw/` (gitignored). Expected layout post-extract: `data/raw/CASIA2.0/Au/` (authentic JPGs) + `data/raw/CASIA2.0/Tp/` (tampered JPGs). Roughly 3.5 GB.
- **Composition:** ~7,491 authentic + ~5,123 tampered (splicing + copy-move).
- **Split:** 70 / 15 / 15 (train / val / test), grouped by **first source ID** parsed from filename (e.g., `arc20069` from `Tp_D_NRN_S_N_arc20069_arc20069_01010_0006.jpg`, or `ani00018` from authentic `Au_ani_00018.jpg`). All images sharing a first-source-ID stay in the same split. Stratified on the binary label at the group level. Split derived deterministically using `seed = 42` (the project-wide seed; see §3). **Known limitation:** a tampered image whose first source ID is unique but whose *second* source ID appears elsewhere can still leak. Accepted as known limitation; documented in `data/README.md`.
- **Known issues to document in `data/README.md`:**
  - Filename-encoded source IDs can leak across splits if naive random-shuffled — must group by first source ID before splitting (above).
  - Sporadic label noise reported in the literature (one famous "authentic" file is actually tampered). Spot-check on a small random sample (n=50) and document any corrections.
  - Mixed source resolutions (240×160 up to 900×600). Handled by the resize-shortest-side + center-crop pipeline below.
- **Preprocessing pipeline (cached to disk before training):**
  1. **Geometry:** resize-shortest-side to 256, then center-crop to 224×224. **No padding** — avoids "pad detector" shortcut and aligns with ResNet50's ImageNet preprocessing distribution.
  2. **ELA computation:**
     - If input is not JPEG (PNG, TIF, BMP): encode in-memory to JPEG quality 95 and decode, then proceed (standardizes the starting compression state).
     - Compute `ela = |img − jpeg_recompress(img, q=90)|`. **No pre-save amplification factor** — raw diff values (typically 0–20) preserved.
     - Save as a 3-channel PNG alongside the RGB crop in `data/processed/`.
  3. **Demo viz only:** at inference time, the displayed ELA panel multiplies by ×15 and clips to 255 for human readability — this is a viz-only transform, not applied to the model input.
- **Output layout (cached):** `data/processed/rgb/<basename>.png` and `data/processed/ela/<basename>.png`, where `<basename>` is the original CASIA filename with extension stripped (e.g., `Au_ani_00018`, `Tp_D_NRN_S_N_arc20069_arc20069_01010_0006`). Two parallel subfolders make per-branch inspection easy and let `data.py` pair files by basename without subfolder logic. Both files are 224×224×3 PNG, uint8.
- **Normalization at training time:**
  - RGB branch → ImageNet mean/std (because ResNet50 is pretrained).
  - ELA branch → min-max [0, 1] per batch (because the ELA CNN is from scratch and ELA inputs are domain-specific).

### 5.3 Model architectures
- **M1 — Spatial-only baseline.**
  - Input: RGB (224×224×3).
  - ResNet50 (`include_top=False`, ImageNet weights, `pooling='avg'`) → Dropout(0.3) → Dense(256, ReLU) → Dropout(0.3) → Dense(1, sigmoid).
- **M2 — ELA-only baseline.**
  - Input: ELA (224×224×3).
  - 3 conv blocks (Conv2D 3×3 + BN + ReLU + MaxPool 2×2) with widths [32, 64, 128] → GlobalAvgPool → Dense(128, ReLU) → Dropout(0.3) → Dense(1, sigmoid).
- **M3 — Fused dual-branch (deployed model).**
  - Two inputs: RGB and ELA.
  - Spatial branch = ResNet50 architecture up to the 2048-d GAP output (no head).
  - ELA branch = 3 conv blocks up to the 128-d GAP output (no head).
  - Concatenate (2176-d) → Dense(256, ReLU) → Dropout(0.3) → Dense(1, sigmoid).
  - **Initialization:** M3 is trained from scratch independently of M1 and M2. Its ResNet50 loads fresh ImageNet weights (NOT a warm start from M1's checkpoint); its ELA branch is randomly initialized (NOT from M2's checkpoint); its fusion head is randomly initialized. This keeps the ablation interpretation clean: M3's edge over M1/M2 is attributable to the FUSED ARCHITECTURE, not to re-combining trained knowledge. As a consequence, M1, M2, and M3 can train in any order, including in parallel sessions if Colab availability permits.
- **Functional API:** `tf.keras.Model(inputs=[rgb_in, ela_in], outputs=score_out)`.

### 5.4 Training protocol
- **Per-model schedule (10 epochs each):**

  | Model | Epochs 1–3 | Epochs 4–10 |
  |---|---|---|
  | M1 (Spatial-only) | ResNet50 frozen; only head trains; LR 1e-3 | ResNet50 `conv5_*` unfrozen + head; LR 1e-4 with cosine decay, `eta_min=1e-6`, `T_max = remaining_epochs * steps_per_epoch` |
  | M2 (ELA-only) | All params trainable from epoch 1 (no freeze concept — nothing pretrained to gate); single cosine schedule across all 10 epochs: LR 1e-3 → `eta_min=1e-6` | (continues the single cosine schedule) |
  | M3 (Fused) | ResNet50 frozen; ELA branch + fusion head trainable; LR 1e-3 | ResNet50 `conv5_*` unfrozen + ELA branch + fusion head; LR 1e-4 with cosine decay, `eta_min=1e-6` |

- **Layer freeze cutoff (M1, M3):** unfreeze ResNet50 layers whose name starts with `conv5_block1_`, `conv5_block2_`, or `conv5_block3_` (the entire `conv5_*` residual stage). Earlier blocks remain frozen.
- **Optimizer:** Adam (β₁=0.9, β₂=0.999), **no weight decay**.
- **Batch size:** **32** for all three models with mixed precision. If a run OOMs at B=32, `train.py` catches `tf.errors.ResourceExhaustedError`, logs a WARNING, and retries at B=16. The actual batch size used is recorded in `run_log.csv` for that run.
- **Mixed precision:** `tf.keras.mixed_precision.set_global_policy('mixed_float16')`. Loss scaled automatically.
- **Augmentation (training only):** horizontal flip, ±5° rotation, mild brightness/contrast jitter.
- **NO JPEG augmentation, NO Gaussian-noise augmentation in training** — both would scramble the ELA forensic signal. This is a critical decision; documented inline in `src/data.py`.
- **Callbacks:** `ModelCheckpoint` writing per-epoch `.keras` files to `{--ckpt-dir}` (a `train.py` CLI flag; auto-default: `/content/drive/MyDrive/DL-Project/checkpoints/` if `/content/drive` is mounted, else `./checkpoints/`); `EarlyStopping(monitor='val_auc', patience=3, min_delta=0.005, restore_best_weights=True)`; `CSVLogger` writing `app/artefacts/{model}_history.csv`.
- **Determinism:** `tf.keras.utils.set_random_seed(42)`, `tf.config.experimental.enable_op_determinism()` at script start.
- **Logging:** every training script obtains a logger via `src/log_utils.get_logger(__name__)` and emits INFO-level lines for: run start (with full hyperparams), epoch start/end (loss + val_auc + val_f1 + epoch time), checkpoint saved (path), early-stop fired (reason), run end (total wall-clock). See §15 for format.
- **Per-model training-time estimate on T4:** 25–35 min × 3 models ≈ 1.5 h end-to-end.

### 5.5 Evaluation protocol
- **Metrics on the locked test split:** accuracy, precision, recall, F1, AUC-ROC, confusion matrix — reported for M1, M2, M3 side-by-side.
- **Test-set threshold:** the val-tuned threshold from §5.1, applied frozen.
- **Bootstrap 95% confidence intervals** (1000 resamples, sampled from test predictions) reported alongside point estimates for AUC and F1. ~30 lines in `src/eval.py`.
- **Reporting artefacts** (all written by `src/eval.py` to `app/artefacts/`, then consumed by both `notebooks/03_ablation_report.ipynb` and the Training-Metrics Streamlit page).

**Artefact schemas (locked R6):**

- `{model}_history.csv` — written by Keras `CSVLogger`. Columns: `epoch, loss, val_loss, auc, val_auc, precision, val_precision, recall, val_recall`. We do not customize these.
- `{model}_roc.json` — `{ "fpr": [float, ...], "tpr": [float, ...], "thresholds": [float, ...], "auc": float }`. Arrays are equal length and aligned by index.
- `{model}_pr.json` — `{ "recall": [float, ...], "precision": [float, ...], "thresholds": [float, ...], "average_precision": float }`. Arrays equal length, aligned by index.
- `{model}_confmat.json` — `{ "tn": int, "fp": int, "fn": int, "tp": int, "threshold": float }`. The `threshold` field records which decision threshold produced this matrix (the val-tuned threshold from §5.1).
- `metrics_summary.csv` — one row per model. Columns: `model, seed, threshold, accuracy, accuracy_lo, accuracy_hi, precision, precision_lo, precision_hi, recall, recall_lo, recall_hi, f1, f1_lo, f1_hi, auc, auc_lo, auc_hi, training_time_sec`. `*_lo` and `*_hi` are bootstrap 95% CI bounds. AUC is threshold-independent; accuracy/precision/recall/F1 are computed at the locked threshold.
- **Test set is touched exactly once per model**, at the end of training, after all hyperparameter decisions are locked against the validation set.
- Single-seed point estimates are a known limitation, disclosed in the model card.
- **Logging:** `src/eval.py` logs (INFO) the loaded checkpoint, threshold used, per-metric values, and CI brackets. Errors (e.g., missing checkpoint) at ERROR level.

### 5.6 Explainability
- **Grad-CAM on M3's spatial-branch final conv block** (ResNet50's `conv5_block3_out`). Standard `tf.GradientTape` recipe (~40 lines in `src/viz.py`).
- App displays: original | ELA branch input (×15 amplified for viz) | Grad-CAM overlay, side-by-side.
- **Phrased carefully in the UI:** "model attention heatmap" — *not* "tamper localization", to avoid overclaiming what Grad-CAM provides.
- **Scope:** Grad-CAM is generated only for **M3** (the deployed model) in the Page 1 demo. The ablation notebook `03_ablation_report.ipynb` MAY render a comparison Grad-CAM for M1 if time permits in Week 3 — optional, not required. M2 has no spatial Grad-CAM analog because its input is already a residual; a "forensic-CAM" for M2 is explicitly out of scope.

### 5.7 Demo / app (multi-page Streamlit)
- **Framework:** Streamlit (locked R2). HF Space metadata: `sdk: streamlit`, `python_version: 3.11`. Multi-page via Streamlit's `pages/` directory convention.

#### Page 1 — Predict (`app/app.py`)
- Upload zone (single image).
- "Run" button or auto-on-upload.
- Result: label + confidence bar + latency.
- Visualization: original | ELA (×15 viz amplification) | Grad-CAM overlay, side-by-side.
- "Try a sample" buttons: 3–4 curated CASIA test-set images (easy authentic, easy forged, hard forged with subtle splice).
- "About" expander: project summary, repo + model card links, limitations disclaimer.
- **Accepted formats:** JPG, PNG only. Reject HEIC/TIFF/BMP/WebP with an explicit user-facing error message.
- **Max upload size:** 10 MB.
- **Error handling:** catch (a) non-image upload, (b) > 10 MB, (c) decode failure, (d) megapixel count > 50M. Show user-friendly message; never crash. All caught exceptions logged at WARNING level.
- **Uncertain band:** score ∈ [0.45, 0.55] → "Uncertain" pill replacing the binary label.
- **Latency target:** ≤ 3 s end-to-end on CPU for a 224×224 input.
- **Decompression-bomb defense:** `PIL.Image.MAX_IMAGE_PIXELS = 50_000_000` is set at module-load time in `app/app.py`. Pillow's default (~178M) is over-permissive; setting it lower makes the `> 50M megapixel` check enforceable at decode time.

#### Page 2 — Training Metrics (`app/pages/2_Training_Metrics.py`)
- Model selector: M1 (spatial-only) / M2 (ELA-only) / M3 (fused).
- For the selected model, displays (in this order, top-to-bottom):
  1. **Run metadata card:** seed, batch size, head-warmup LR, fine-tune LR, scheduled epochs, actual epochs (post early-stop), wall-clock time, checkpoint path.
  2. **Train vs val loss curve** (per epoch).
  3. **Val metrics curves** (per epoch): AUC, precision, recall, F1.
  4. **Confusion matrix** on test (heatmap with counts + percentages).
  5. **ROC and PR curves** (overlaid for the model, plus optionally a thin "best other model" reference line).
  6. **Summary metrics table** (this model's row of `metrics_summary.csv` with point + 95% CI columns).
- Data source: cached artefact files in `app/artefacts/` (CSVs and JSON), committed to the repo so the Space build picks them up. **No live re-training inside the app.**
- **Run metadata source:** the metadata card pulls from `run_log.csv` (matched on the `model` column, taking the latest row for that model).
- **Streamlit page ordering note:** `app/app.py` is the implicit home page (Predict). Files in `app/pages/` are picked up automatically and ordered by filename prefix — `2_Training_Metrics.py` becomes "Page 2: Training Metrics" in the sidebar. No extra registration required.
- Plots: Plotly (interactive, free CPU-friendly). Falls back to matplotlib PNG if Plotly fails to render.

### 5.8 Logging conventions
See §15 for the full convention. Summary: every script uses `src/log_utils.get_logger(__name__)`; INFO for milestones, DEBUG for shape/internals, WARNING for caught-and-handled errors, ERROR for unrecoverable; output to stdout + rotating file `logs/{script}_{timestamp}.log` (keep last 5).

### 5.9 Overfit / Underfit Playbook

This subsection consolidates the regularization controls already specified across §5.1–§5.4 and adds an explicit symptom→escalation decision tree. Intent: when training symptoms appear during Weeks 2–3, the team has a documented order of operations instead of ad-hoc tuning.

**Baseline controls already in place (no action needed if training is healthy):**

| Lever | Default | Section |
|---|---|---|
| Dropout in heads | 0.3 | §5.3 (M1, M2, M3) |
| Augmentation | hflip + ±5° rotation + brightness/contrast jitter | §5.4 |
| EarlyStopping | val_auc, patience=3, min_delta=0.005, restore_best | §5.4 |
| Backbone freeze (M1, M3) | epochs 1–3 | §5.4 |
| LR schedule | 1e-3 head → 1e-4 fine-tune cosine, eta_min=1e-6 | §5.4 |
| Class weights | sklearn balanced | §5.1 |
| Source-ID-grouped split | 70/15/15 | §5.2 |
| Bootstrap 95% CIs | 1000 resamples on test | §5.5 |

**Diagnosis — what to look for on Page 2 / in `{model}_history.csv`:**

| Symptom | Probable cause |
|---|---|
| train_loss << val_loss, val_auc plateaus or declines | **Overfitting** |
| train_loss high and val_loss high; neither improves | **Underfitting** |
| val metrics oscillate epoch-to-epoch | LR too high (or batch too small) |
| val_loss drops then climbs sharply at epoch 4 | Catastrophic forgetting from too-aggressive unfreeze LR |
| val_auc improves but val_f1 doesn't | Threshold drift — revisit §5.1 threshold sweep timing |

**Escalation for OVERFITTING (apply ONE change per training run, in order):**

1. Bump head dropout `0.3 → 0.5` in `src/model.py`.
2. Switch optimizer to **AdamW with `weight_decay=1e-4`** (escape hatch — overrides §5.4 "no weight decay").
3. Add **label smoothing** to BCE: `tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05)`.
4. Add `tf.keras.layers.RandomTranslation(0.05)` to the augmentation pipeline. **Still no JPEG / Gaussian-noise augmentation** — that rule from §5.4 is permanent.
5. Reduce fine-tune LR `1e-4 → 5e-5`.
6. Reduce unfrozen scope — only `conv5_block3_*` instead of the full `conv5_*` stage.

**Escalation for UNDERFITTING (apply ONE change per training run, in order):**

1. Unfreeze `conv4_block6_*` in addition to `conv5_*`.
2. Raise head-warmup LR `1e-3 → 2e-3` for **M2 only** (M1/M3 use pretrained backbones; higher LR damages them).
3. Extend total epochs `10 → 15` as a one-time exception (logged in `run_log.csv` and disclosed in the model card).
4. Widen the fusion `Dense(256, ReLU) → Dense(512, ReLU)` in **M3 only**.

**Escape hatches NOT on by default** (each turns on only when its symptom triggers it):
`AdamW(weight_decay=1e-4)`, `label_smoothing=0.05`, `dropout=0.5` (heads), `RandomTranslation(0.05)`.

**Logging escape-hatch activations:** `run_log.csv` is extended (see §12) with columns `dropout_used, weight_decay_used, label_smoothing_used, extra_aug_used` so every run is fully reproducible from the log.

**Stop-escalating rule:** if 3 escalation attempts don't move M3's val_auc by ≥ 0.01, fall back to R2 round 22's existing escape hatch ("M3 only + cite literature" framing). Don't burn the Week 4 demo budget chasing diminishing returns.

## 6. Deliverables & Artefacts

**Namespace:** a shared team account (GitHub org + HuggingFace org) will be created in Week 1 Day 1. The org name is TBD by the team and will be filled into the URLs below once created. All three URLs (repo, Space, model) use the same org name and identical project slugs.

| # | Artefact | Location | Required? |
|---|---|---|---|
| 1 | Hosted demo app (multi-page) | `huggingface.co/spaces/<team>/image-forgery-detector` | **Required** (the only formally graded deliverable) |
| 2 | GitHub repo | `github.com/<team>/image-forgery-detection` | Required (supporting) |
| 3 | Trained M3 weights | `huggingface.co/<team>/image-forgery-detector` | Required (supporting) |
| 4 | README quickstart | repo root | Required |
| 5 | `requirements.txt` (pinned) | repo root | Required |
| 6 | Ablation report notebook | `notebooks/03_ablation_report.ipynb` | Required |
| 7 | Model card | HF Hub model page | Required |
| 8 | Pytest suite (high-risk pure functions) | `tests/` | Required |
| 9 | Training Metrics page artefacts | `app/artefacts/` | Required (consumed by Page 2) |
| 10 | Robustness study | `notebooks/04_robustness.ipynb` | **Stretch** (Week 5–6 if buffer) |

### Repo skeleton

```
<repo-root>/
  README.md
  requirements.txt
  .gitignore
  LICENSE                       # MIT
  MODEL_CARD.md                 # repo-resident copy of the HF Hub model card
  pyproject.toml                # ruff config (line length, etc.)
  run_log.csv                   # one row per training run; see §12
  data/
    README.md
    raw/                        # gitignored; download_data.py target
    processed/                  # gitignored; cached RGB + ELA crops
  scripts/
    download_data.py            # kaggle CLI wrapper
  src/
    __init__.py
    log_utils.py                # get_logger(name); see §15
    data.py                     # tf.data pipeline, first-source-ID split
    ela.py                      # ELA preprocessing + cache
    model.py                    # build_m1, build_m2, build_m3 Functional builders
    train.py                    # CLI: --model {m1,m2,m3} --epochs N --seed 42 ...
    infer.py                    # load checkpoint, predict on single image
    viz.py                      # Grad-CAM
    eval.py                     # confusion matrix + metrics + bootstrap CIs + artefact writer
  tests/
    __init__.py
    test_split.py               # first-source-ID parsing, leakage-free assertion
    test_ela.py                 # ELA shape/range, PNG resave path
    test_geometry.py            # resize-shortest-side + center-crop correctness
    test_threshold.py           # val-PR-curve max-F1 sweep
    test_data_pipeline.py       # tf.data shapes match model input signatures
    test_model_build.py         # M1/M2/M3 build + forward pass on dummy input
    conftest.py                 # shared fixtures (tiny synthetic image, dummy ELA)
  notebooks/
    01_explore_casia.ipynb
    02_train_all_three.ipynb
    03_ablation_report.ipynb
    04_robustness.ipynb         # stretch
  app/
    app.py                      # Page 1: Predict (Streamlit entry)
    pages/
      2_Training_Metrics.py     # Page 2: Training Metrics dashboard
    samples/                    # 3-4 curated images
    artefacts/                  # committed: history CSVs, ROC/PR/CM JSONs, summary
      m1_history.csv
      m2_history.csv
      m3_history.csv
      m1_roc.json
      m1_pr.json
      m1_confmat.json
      ...                       # (same for m2, m3)
      metrics_summary.csv
  checkpoints/                  # gitignored; weights live on HF Hub
  logs/                         # gitignored; rotating training/eval/app logs
```

## 7. Risks & Mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | CASIA v2 source-image leakage from naive split → inflated metrics | High if not guarded | High | First-source-ID grouped split implemented in `src/data.py`; documented in `data/README.md`. **`tests/test_split.py` asserts** no source ID appears in two splits. |
| R2 | M3 fails to beat M1 by ≥ 0.03 AUC | Medium | High (invalidates thesis) | Escape hatches in §5.4 — widen fusion Dense, revisit augmentation that may be killing ELA signal, ultimately fall back to "M3 only + cite literature" framing if Week 4 still stuck. |
| R3 | Colab session disconnects mid-training, lost progress | High | Medium | Per-epoch checkpoint to Drive; `restore_best_weights=True`; documented one-line resume command. |
| R4 | HuggingFace Space cold-start or outage on grading day | Medium | High (demo IS the deliverable) | Pre-warm the Space 30 min before submission; keep screenshot of working app + GitHub repo with local-run README as backup evidence. |
| R5 | ELA preprocessing accidentally destroyed by JPEG augmentation | Medium | High | No JPEG augmentation in training — enforced as a comment-marked rule in `src/data.py`. `tests/test_data_pipeline.py` snapshots the augmentation list and asserts no JPEG / GaussianNoise transforms. |
| R6 | Pair-programming velocity below 10 hrs/week → timeline slips | Medium | Medium | Drop ablations to "M3 only + cited baselines" by end of Week 3 if velocity is < 7 hrs/week realized. |
| R7 | Pinned dep version conflicts inside HF Space build | Low | Medium | Test the Space build with a hello-world Streamlit multi-page app in Week 1 Day 1 (before model integration), not Week 4. |
| R8 | Mixed precision causes training instability on small ELA branch | Low | Low | Loss-scaled `mixed_float16` is well-behaved on ResNet50; if instability appears, fall back to fp32 (batch 16 still fits T4). |
| R9 | Kaggle dataset removal (DMCA, mirror taken down) | Low | High | Snapshot the full dataset to a shared Drive folder in Week 1 Day 1; document Drive path in `data/README.md` as the fallback. |
| R10 | TF 2.17 / Keras 3 API drift breaks tutorial-based code paths | Medium | Medium | Pin TF and run a smoke training in Week 1 Day 1; permitted fallback to TF 2.15 + Python 3.10. |
| R11 | Training-Metrics page shows stale numbers because artefacts weren't refreshed | Medium | Medium | `src/eval.py` overwrites `app/artefacts/` as its last step. Manual checklist T-MET in §13 verifies date stamps before submission. |
| R12 | Heavy comments rot when code changes | Medium | Low | Code review checkpoint end-of-Week-2 and end-of-Week-4 to delete stale comments. Pair-programming reduces this risk. |
| R13 | M3 OOM on T4 with batch=32 mixed precision (dual-input + ResNet50 unfrozen) | Low–Medium | Low | `train.py` catches `tf.errors.ResourceExhaustedError` and retries at B=16; the actual batch size is recorded in `run_log.csv` and the model card. Won't affect ablation interpretation as long as the same retry behavior applies symmetrically across M1/M2/M3 (and we record what happened). |

## 8. Phase Plan

| Week | Goal | Definition of done |
|---|---|---|
| **1** | Data + baseline + scaffolding | CASIA v2 downloaded, first-source-ID split locked, ELA precomputed and cached. M1 (spatial-only) trains end-to-end, reports baseline AUC on validation. Repo skeleton (incl. `tests/`, `logs/`, `app/pages/`, `app/artefacts/`), pinned deps, hello-world multi-page HF Streamlit Space deployed. **`src/log_utils.py` working.** **First passing pytest test (split logic).** **Day 1 specifically:** (a) create shared team GitHub + HF orgs, (b) snapshot dataset to Drive, (c) smoke-test TF 2.17 multi-input Functional API + `class_weight` on a 100-sample subset, (d) deploy hello-world multi-page Streamlit Space. |
| **2** | Dual-branch + tests | M2 (ELA-only) and M3 (fused) implemented and trained. M3 evaluated on validation. Grad-CAM working on M3. **Pytest suite expanded to cover ELA, geometry, threshold, data pipeline, model build.** End-of-week code review removes stale comments. |
| **3** | Ablation + tuning + artefact writing | All 3 models trained to acceptance metrics or escape-hatch fallback chosen. `03_ablation_report.ipynb` populated. Bootstrap CIs computed. `src/eval.py` writes `app/artefacts/*` for the Training Metrics page. M3 weights pushed to HF Hub. |
| **4** | Demo (both pages) | Streamlit Page 1 (Predict) built. Streamlit Page 2 (Training Metrics) built and reading from `app/artefacts/`. Sample images curated. HF Space updated to load real M3 weights. Latency profiled. About section written with limitations disclaimer. End-of-week code review removes stale comments. |
| **5** | Polish + (optional) robustness | README quickstart finalized, model card written, full pytest pass on clean clone. If buffer ≥ 8 hrs and core results locked, run robustness study (stretch). |
| **6** | Submission | Pre-warm Space, take backup screenshots, sanity-check all links in README, walk the §13 acceptance checklist (incl. T-PYT, T-MET), submit demo URL. |

### 8.1 Roles & Responsibilities (track split)

R8 amends R1 round 13 ("pair programming on everything"). The project is now split into two parallel tracks; pair programming is reserved for the **Day 1 joint kickoff**, the **end-of-Week-4 joint code review**, and the **Week 6 acceptance-checklist walk-through**.

The labels *Project Contributor 1* and *Project Contributor 2* are placeholders. The actual member-to-track assignment is recorded in the team's shared notes, not in this scope document — swapping is a one-line change there.

#### Tracks

| Track | Owner | Headline scope |
|---|---|---|
| **Modeling & Data** | Project Contributor 1 | CASIA v2 ingest, ELA preprocessing, M1/M2/M3 architectures, training, Grad-CAM, weight publication |
| **Demo, Eval & Polish** | Project Contributor 2 | Evaluation + artefact writers, Streamlit app (both pages), HF Space deployment, sample curation, model card, README |

#### File ownership

**Project Contributor 1 (Modeling & Data):**

- `scripts/download_data.py` — Kaggle CLI wrapper.
- `src/data.py` — `tf.data` pipeline + first-source-ID grouped split (§5.2) + augmentation list (§5.4 — no JPEG / no Gaussian-noise).
- `src/ela.py` — ELA preprocessing + non-JPEG re-encode + cache to `data/processed/ela/` (§5.2).
- `src/model.py` — `build_m1`, `build_m2`, `build_m3` Functional builders (§5.3).
- `src/train.py` — training CLI, freeze schedule, OOM fallback (B=32 → B=16), `class_weight=`, per-run `run_log.csv` row writer (§5.4).
- `src/viz.py` — Grad-CAM on M3's `conv5_block3_out` (§5.6).
- `notebooks/01_explore_casia.ipynb` — dataset stats + split sanity-check.
- `notebooks/02_train_all_three.ipynb` — Colab driver that runs `train.py` for M1, M2, M3 in sequence.
- `tests/test_split.py`, `tests/test_ela.py`, `tests/test_geometry.py`, `tests/test_model_build.py` (§13.1).
- `data/README.md` — dataset provenance + Drive fallback path + known issues.
- Publishing `m1_best.keras`, `m2_best.keras`, `m3_best.keras` to HuggingFace Hub at end of Week 3.

**Project Contributor 2 (Demo, Eval & Polish):**

- `src/eval.py` — metrics, bootstrap 95% CIs (1000 resamples), val-PR-curve threshold sweep, artefact writers matching §5.5 schemas.
- `src/infer.py` — load best checkpoint from HF Hub, single-image inference path used by Streamlit Page 1.
- `app/app.py` — Streamlit Page 1 (Predict): upload zone, format/size guardrails, 3-panel viz (RGB | ELA | Grad-CAM), Uncertain band (§5.7).
- `app/pages/2_Training_Metrics.py` — Streamlit Page 2: model selector + curves + ROC/PR + confusion matrix + summary table with CIs (§5.7).
- `app/samples/` — 3–4 curated CASIA test-set images, curated POST-training per §13.3 U7.
- `notebooks/03_ablation_report.ipynb` — M1/M2/M3 comparison with bootstrap CIs.
- `notebooks/04_robustness.ipynb` — stretch only, Week 5 buffer (§5.5).
- `tests/test_threshold.py`, `tests/test_data_pipeline.py`, `tests/conftest.py` (§13.1).
- `README.md` — quickstart + install + 3-command inference + demo link.
- `MODEL_CARD.md` + HF Hub model card — intended use, training data, metrics, limitations + ethics framing per §10.
- HF Space deployment configuration (`README.md` Space frontmatter, weight-pull at startup via `huggingface_hub.hf_hub_download`).

**Pair-edited (coordinate before commit):**

| File | Why both touch |
|---|---|
| `src/log_utils.py` | Contributor 1 writes Day 1; both reuse the same `get_logger` (§5.8, §15.7) |
| `requirements.txt` | Contributor 1 pins TF/Keras/numpy/sklearn/PIL/kaggle; Contributor 2 adds streamlit/plotly/huggingface_hub |
| `pyproject.toml` | `ruff format` config — Day 1 lock |
| `.gitignore`, `LICENSE`, `src/__init__.py`, `tests/__init__.py` | Day 1 scaffolding |
| `run_log.csv` | Append-only — Contributor 1 writes via `train.py`; Contributor 2 reads on Page 2; never hand-edited |

#### Hand-off milestones

| When | Hand-off | Owners |
|---|---|---|
| **Day 1** (joint kickoff) | GitHub + HF Hub orgs created; CASIA snapshot copied to Drive; `requirements.txt` v0 locked; hello-world multi-page Streamlit Space deployed. | Both |
| **End of Week 1** | Contributor 1 → Contributor 2: M1 baseline trains end-to-end on Colab; `data/processed/` populated; first row written to `run_log.csv`. | Contributor 1 hands; Contributor 2 verifies via `pytest tests/test_data_pipeline.py` on the new dataset. |
| **End of Week 2** | Contributor 1 → Contributor 2: M2 + M3 weights on Drive (not yet HF Hub); Contributor 2 starts wiring `app/app.py` against local `m3_best.keras`. | Contributor 1 hands; Contributor 2 integrates. |
| **Mid Week 3** | `src/eval.py` interface frozen; artefact JSON/CSV schemas (§5.5) match what Page 2 expects. | Contributor 2 confirms with a smoke render. |
| **End of Week 3** | Final M3 weights pushed to HF Hub; HF Space updated to pull from Hub at startup. | Both |
| **End of Week 4** | Both Streamlit pages live on the HF Space; **joint code review** to prune stale comments (R12 mitigation). | Both |
| **Week 5** | Parallel: Contributor 1 finalizes ablation notebook + (optional) robustness study; Contributor 2 finalizes README + model card. | Parallel |
| **Week 6** | **Joint** acceptance-checklist walk-through (§13.2 T1–T8, T-PYT, T-MET); submit demo URL. | Both |

#### Conflict-avoidance rules

1. `requirements.txt` and `pyproject.toml` are pair-edited. One commits at a time; the other pulls before touching.
2. `run_log.csv` is append-only — written by `src/train.py` only; never hand-edited.
3. `app/artefacts/*` files are written by `src/eval.py` only; never hand-edited (per R11 mitigation).
4. Branch naming (per §12): Contributor 1 uses `feat/data-*`, `feat/model-*`, `feat/train-*`, `data/*`. Contributor 2 uses `app/*`, `feat/eval-*`, `feat/infer-*`, `docs/*`, `test/*`.
5. Notebooks: Run-All before commit (per §12). If both touch the same notebook, the second to commit rebases.
6. Daily 5-minute async standup in the shared Drive folder: "what I'm touching today, what I need from you."

## 9. Decision Log

Each numbered round below is one clarifying-interview Q&A. Kept for traceability — if a downstream implementation decision feels surprising, the round that justified it is recorded here.

### R1 — Initial scoping (2026-05-19)

1. **Deliverables.** Working demo only.
2. **Timeline.** 4–6 weeks, ~10 hrs/week per person.
3. **Compute.** Google Colab Free / Kaggle T4.
4. **Team.** Group of 2.
5. **Task.** Binary detection + Grad-CAM visualization.
6. **Dataset.** CASIA v2 only.
7. **Forensic feature.** ELA only.
8. **Backbone.** ResNet50, ImageNet-pretrained.
9. **Framework.** TensorFlow / Keras.
10. **Demo format.** Hosted live web app only.
11. **Ablation depth.** Standard 3-way: M1, M2, M3.
12. **Acceptance.** M3 ≥ 0.90 AUC, F1 ≥ 0.85, (M3 − M1) AUC ≥ 0.03.
13. **Roles.** Pair programming on everything.
14. **Code hosting.** Public GitHub repo + HuggingFace Hub.
15. **Robustness tests.** Stretch goal.
16. **Class restrictions.** None additional.

### R2 — Implementation-readiness audit (2026-05-19)

17. **Dataset source.** Kaggle `divg07/casia-20-image-tampering-detection-dataset`.
18. **Split algorithm.** First-source-ID grouping.
19. **Image geometry.** Resize-shortest-side to 256, center-crop to 224.
20. **ELA recipe.** Raw diff (no amplification); PNG/TIF inputs resaved as JPEG q=95 first; demo amplifies ×15 for viz only.
21. **Class imbalance.** Keras `class_weight=` with sklearn balanced weights.
22. **Threshold.** Optimal threshold from val PR-curve at max-F1, applied frozen to test.
23. **Demo framework.** Streamlit.
24. **Versions.** Python 3.11 + TensorFlow 2.17.
25. **Namespace.** Shared team GitHub + HuggingFace org, name TBD in Week 1 Day 1.
26. **Tier-2 defaults accepted:** MIT, `conv5_block1_*` unfreeze, patience=3 min_delta=0.005, JPG+PNG only / 10 MB / Uncertain band [0.45, 0.55].

### R3 — Student-grade code, logging, comments, testing, metrics UI (2026-05-19)

27. **Testing scope.** Lightweight pytest unit tests covering high-risk pure functions (split, ELA, geometry, threshold, data pipeline shapes, model build). Plus expanded manual UI test scenarios in §13. No CI. **"Unit tests" removed from Non-Goals; "CI" and "pre-commit hooks" stay non-goals.**
28. **Logging.** Python `logging` module via `src/log_utils.get_logger(__name__)`. INFO/DEBUG/WARNING/ERROR levels. Stdout + rotating file logs in `logs/`. Human-readable text format. See §15.
29. **Comments.** Heavy: Google-style docstrings on every function/class **plus line-by-line inline comments** explaining each non-trivial step. Forensic-specific decisions get explicit warning-style comments (e.g., "do NOT add JPEG augmentation"). End-of-Week-2 and end-of-Week-4 code review checkpoints remove stale comments (R12 mitigation).
30. **Metrics UI.** Streamlit multi-page app. New page `app/pages/2_Training_Metrics.py` with model selector (M1/M2/M3), training curves, ROC/PR, confusion matrix, summary table with bootstrap CIs, run metadata. Reads cached artefacts from `app/artefacts/` (committed to repo). No live retraining.
31. **Code style.** `ruff format` enforced; type hints on public function signatures; PEP-8 names; functions ≤ 50 lines, modules ≤ 300 lines; no metaprogramming beyond `@tf.function` / `@dataclass`; meaningful identifiers; named constants over magic numbers; prefer pure functions for testability. See §15.

### R4 — Resolved without scope amendment (2026-05-19)

Informational: user asked whether REST API exposure is in scope. **Answer: no.** §4 Non-Goal "FastAPI gateway…" remains in force. Streamlit (locked R2) has no REST surface. If REST is ever needed, switching to Gradio (auto-exposes `/api/predict`) is the cheapest fallback. No scope edit performed.

### R5 — Resolved without scope amendment (2026-05-19)

Informational: user asked the model save format. **Answer: `.keras`** (TF/Keras 3 native zip archive), already locked in §5.4 and §12. Pickle deliberately avoided due to fragility across Python/TF versions. No scope edit performed.

### R6 — Cross-section consistency audit (2026-05-19)

32. **Cache layout.** `data/processed/rgb/` + `data/processed/ela/` parallel subfolders; pair files by basename.
33. **Per-model training schedule.** M1/M3 freeze-then-unfreeze; M2 single-phase 10-epoch end-to-end with cosine decay across all 10 epochs.
34. **Batch size.** 32 for all three models with mixed precision; `train.py` catches OOM and retries at B=16. Actual batch recorded per run.
35. **Artefact schemas locked.** ROC/PR JSON include thresholds arrays; confmat JSON includes the threshold that produced it; `metrics_summary.csv` has bootstrap `_lo`/`_hi` columns per metric.
36. **M3 initialization.** Independent training from scratch: ImageNet ResNet50 + random ELA branch + random head. No warm-start from M1/M2 checkpoints. Enables parallel training across the three models.
37. **Decorator allow-list.** §15.8 extended to permit `@st.cache_data`, `@st.cache_resource`, `@functools.lru_cache`.
38. **Tier-2 batch.** "Uncertain" = UI-only rendering (not a model class); Docker non-goal clarified as user-managed only; Grad-CAM scope = M3 only with M1 optional; `--ckpt-dir` CLI flag for portable checkpoint location; `PIL.Image.MAX_IMAGE_PIXELS = 50_000_000` at app top; U7 sample test reframed to use post-training-curated samples.

### R7 — Overfit / underfit playbook (2026-05-19)

39. **Diagnostic playbook added (§5.9).** Documents baseline controls already in place + an explicit symptom→escalation decision tree + four escape hatches (AdamW weight_decay=1e-4, label smoothing 0.05, dropout 0.5, RandomTranslation 0.05). Escape hatches do NOT change R2 baseline — they activate only on observed need and are logged per-run in `run_log.csv` via four new columns. Stop-escalating rule: if 3 attempts don't move val_auc by ≥0.01, fall back to "M3 only + cite literature" per R2 round 22.

### R8 — Roles & Responsibilities track split (2026-05-24)

40. **Amends R1 round 13 ("pair programming on everything").** The project moves to a two-track split: *Project Contributor 1* owns the **Modeling & Data** track (data ingest, ELA preprocessing, M1/M2/M3 architectures, training, Grad-CAM, weight publication, and the corresponding tests + notebooks 01–02). *Project Contributor 2* owns the **Demo, Eval & Polish** track (evaluation + artefact writers, Streamlit Page 1 + Page 2, HF Space deployment, sample curation, model card, README, and the corresponding tests + notebooks 03–04). Pair programming is now reserved for the Day 1 joint kickoff, the end-of-Week-4 joint code review, and the Week 6 acceptance-checklist walk-through. Full file ownership, hand-off milestones, and conflict-avoidance rules are in §8.1. The labels "Contributor 1 / Contributor 2" are placeholders — the actual member-to-track assignment lives in the team's shared notes (not in this scope document) so the split can be swapped without amending the scope.

## 10. Ethics & Responsible Use

This is a research demonstration, not a forensic tool.

- **False positives carry real-world cost.** A model labelling an authentic image as "forged" can damage reputations or be misused as evidence. The model card and the app's About section state explicitly: *"Not for legal, journalistic, or evidentiary use. False positives are expected. Always seek expert manual analysis for high-stakes decisions."*
- **Trained on a single distribution.** CASIA v2 forgeries are mostly simple splicing and copy-move at modest resolutions. Out-of-distribution inputs (high-resolution phone photos, AI-generated imagery, deepfake faces, screenshots) will produce unreliable predictions. The About section notes this.
- **No PII handling on the Space.** Uploaded images are processed in memory and not retained or logged. The Space privacy notice states this.

## 11. Data Governance

- **Raw dataset location:** shared Google Drive folder `DL-Project/CASIA2-raw/` (exact path TBD Week 1 Day 1). Mirrors the Kaggle source; primary fallback if Kaggle removes the mirror.
- **Access:** both team members + course instructor only. Not redistributed publicly.
- **Retention:** raw dataset deleted from Drive 30 days after class submission. Processed data similarly purged. Trained weights kept on HF Hub indefinitely.
- **License compliance:** CASIA v2 is research-use; weights are derivative works and can be published. The model card cites the dataset and states the research-use license.

## 12. Experiment Tracking & Naming

- **Experiment log:** lightweight `run_log.csv` in repo root, one row per training run. Columns: `timestamp, model, seed, batch_size, lr_head, lr_finetune, epochs_actual, val_auc, val_f1, test_auc, test_f1, threshold, ckpt_path, dropout_used, weight_decay_used, label_smoothing_used, extra_aug_used`. The last four record any §5.9 playbook escape hatches activated for this run (baseline defaults: `0.3, 0.0, 0.0, none`). No W&B / MLflow.
- **Checkpoint naming:** `checkpoints/{model}_seed{N}_epoch{NN}_valauc{X.XXX}.keras` (e.g., `m3_seed42_epoch07_valauc0.927.keras`). Best epoch is copied to `m{1,2,3}_best.keras` for the app to load.
- **Artefact naming:** see §5.5 — `{model}_history.csv`, `{model}_roc.json`, `{model}_pr.json`, `{model}_confmat.json`, `metrics_summary.csv`. All written to `app/artefacts/` and committed to the repo.
- **Git branch naming:** `feat/<topic>`, `fix/<topic>`, `data/<topic>`, `app/<topic>`, `test/<topic>`. Main branch is `main`. Each PR self-merges (no review gate).
- **Notebook commit policy:** always Run-All before commit so outputs are reproducible in the PR diff. Notebooks with stale outputs are not merged.

## 13. Test Plan

### 13.1 Pytest suite (`tests/`)
Run locally: `pytest tests/ -q`. Must be green before any submission push.

| File | Covers | Key assertions |
|---|---|---|
| `test_split.py` | `src/data.py:parse_source_id`, `make_splits` | First-source-ID parses correctly for known CASIA filenames; no source ID appears in two splits; group-stratification preserves the binary-label ratio within ±2 percentage points per split. |
| `test_ela.py` | `src/ela.py:compute_ela` | Output shape is `(224, 224, 3)`, dtype uint8, value range [0, 255]; PNG/TIF inputs are resaved as JPEG before diff (smoke test: synthetic PNG → ELA is non-zero); raw diff used (max value typically < 40 on test fixture, not saturated). |
| `test_geometry.py` | `src/data.py:resize_and_center_crop` | Output is exactly 224×224×3; aspect ratio of pre-crop intermediate equals input aspect ratio; horizontal flip + crop are commutative within tolerance. |
| `test_threshold.py` | `src/eval.py:find_max_f1_threshold` | Returns a threshold in [0.05, 0.95]; F1 at returned threshold ≥ F1 at any uniform sample of 20 alternatives on a known-shape synthetic input. |
| `test_data_pipeline.py` | `src/data.py:build_dataset` | Batch shapes match model expected inputs (`(B, 224, 224, 3)` × 2 for M3); augmentation pipeline does NOT contain any JPEG or Gaussian-noise op (string-snapshot the layer names). |
| `test_model_build.py` | `src/model.py:build_m1/m2/m3` | Each model builds without error; forward pass on a `(1, 224, 224, 3)` dummy returns shape `(1, 1)` and sigmoid range [0, 1]; M3 has exactly two input tensors and shared head dimensions match (2176 → 256 → 1). |

**Fixtures (`conftest.py`):** tiny synthetic RGB tensor, tiny synthetic ELA tensor, a CASIA-style filename list with both authentic and tampered examples covering known edge cases.

### 13.2 Acceptance test checklist (manual, pre-submission)
Operationalizes §2 Success Criteria. Each row is a manual verification step.

| # | Criterion | How to verify |
|---|---|---|
| T1 | Demo URL is live and stable | Open the Space URL from a logged-out browser; upload a sample; confirm result within 3 s. Repeat 5 minutes later. |
| T2 | M3 test AUC ≥ 0.90 | Re-run `python -m src.eval --model m3 --split test`; metric file reports ≥ 0.90. |
| T3 | M3 test F1 ≥ 0.85 | Same eval script reports F1 ≥ 0.85 at the locked threshold. |
| T4 | (M3 − M1) test AUC ≥ 0.03 | Compare `metrics_summary.csv` rows for M1 and M3. |
| T5 | Bootstrap CI brackets the M3 advantage | CI lower bound on (M3 − M1) test AUC > 0. |
| T6 | Repo clones and infers in 3 commands | Fresh clone → `pip install -r requirements.txt` → `python -m src.infer path/to/sample.jpg` returns a label. |
| T7 | Model card present | HF Hub model page renders the card without errors; sections present (intended use, training data, metrics, limitations). |
| T8 | Ablation notebook runs end-to-end | `Run All` on `03_ablation_report.ipynb` completes without errors. |
| T-PYT | Pytest suite green | `pytest tests/ -q` exits 0 on a fresh clone. |
| T-MET | Training Metrics page renders | Visit Space Page 2 in logged-out browser. Switch model selector M1 → M2 → M3; each renders all six panels (metadata, loss curve, val curves, confmat, ROC/PR, summary table). Verify `metrics_summary.csv` mtime is from the latest eval run, not stale. |

### 13.3 Manual UI / demo test scenarios (Page 1 — Predict)

| # | Scenario | Expected behavior |
|---|---|---|
| U1 | Upload valid 800×600 JPG | Returns label + confidence + Grad-CAM; latency < 3 s. |
| U2 | Upload valid PNG (no JPEG history) | Pipeline resaves to JPEG q=95 internally; result returned normally. |
| U3 | Upload HEIC/TIFF/BMP/WebP | Explicit error message: "Only JPG and PNG are supported." App does not crash. |
| U4 | Upload 15 MB JPG (over limit) | Explicit error: "File exceeds 10 MB limit." App does not crash. |
| U5 | Upload corrupt / zero-byte file | Explicit error: "Could not decode image." App does not crash. WARNING logged. |
| U6 | Upload decompression-bomb image (claims 100 megapixels) | Explicit error: "Image too large to process." App does not crash. WARNING logged. |
| U7 | Click each "Try a sample" button | Each sample loads and returns its CURATED expected label. (Samples are selected POST-training from CASIA's test split, choosing images for which the deployed M3 model produces a stable, correct prediction at the locked threshold. Curation happens in Week 4 once M3 is final. This test verifies the app plumbing — upload → preprocess → model → display — not model quality.) |
| U8 | Edge-case confidence in [0.45, 0.55] | UI shows the "Uncertain" pill, not a binary label. |

## 14. Open Items (resolve during execution, not blocking start)

- Team org name (GitHub + HF): TBD Day 1.
- Drive folder path for raw dataset snapshot: TBD Day 1.
- Exact deadline date within the 2026-06-16 → 2026-06-30 window: confirm with instructor before Week 1 ends.
- Stretch-goal robustness study scope (R1 round 15): only fires if Week 5 starts with ≥ 8 hrs slack.
- Submission channel — how the team hands the demo URL to the instructor (class portal, email, GitHub link in syllabus?): confirm with instructor by end of Week 1.

## 15. Code Style, Comments & Logging Conventions

These conventions apply to **all Python code** in this project (`src/`, `tests/`, `app/`, `scripts/`). Notebooks follow the same conventions where practical (docstrings on top, comments per cell).

### 15.1 Formatting
- **Formatter:** `ruff format` (configured in `pyproject.toml`, default 88-char line length).
- **Linter:** `ruff check` with default rules. Run before every push: `ruff check src/ tests/ app/ && ruff format src/ tests/ app/`.
- **Encoding & line endings:** UTF-8, LF line endings. `.gitattributes` enforces.

### 15.2 Naming
- `snake_case` for functions, variables, modules.
- `PascalCase` for classes (e.g., `DualBranchModel`).
- `UPPER_CASE` for module-level constants.
- Identifiers must be meaningful. No `x`, `y`, `tmp`, `data` (without context). Loop counters `i, j, k` are OK in narrow scopes.
- Named constants over magic numbers: `IMAGE_SIZE = 224`, `ELA_QUALITY = 90`, `UNCERTAIN_LOW = 0.45`, `UNCERTAIN_HIGH = 0.55`, `BATCH_SIZE = 32`, `OOM_FALLBACK_BATCH = 16`, `MAX_IMAGE_PIXELS = 50_000_000`, `MAX_UPLOAD_MB = 10`, `SEED = 42`.

### 15.3 Function and module size
- Functions ≤ 50 lines (excluding docstring). If longer, split or refactor.
- Modules ≤ 300 lines. If longer, split into sub-modules.
- Prefer pure functions where possible — they are far easier to unit-test.

### 15.4 Type hints
- All **public** function/class signatures (anything imported by another module) must have type hints on parameters and return.
- Internal helpers may omit type hints if the types are obvious from context.
- Use `from __future__ import annotations` at the top of every file to defer evaluation.

### 15.5 Docstrings
- Every public function, class, and module gets a **Google-style** docstring.
- Required sections for functions: short summary, `Args:`, `Returns:`. Add `Raises:` when applicable.
- Example:
  ```python
  def parse_source_id(filename: str) -> str:
      """Extract the first source ID from a CASIA v2 filename.

      Used by data.py to group images by source content, preventing
      train/test leakage from near-duplicate authentic/tampered pairs.

      Args:
          filename: e.g. 'Tp_D_NRN_S_N_arc20069_arc20069_01010_0006.jpg'
                    or 'Au_ani_00018.jpg'.

      Returns:
          The first source ID like 'arc20069' or 'ani', or the literal
          string 'unknown' if the filename cannot be parsed.

      Raises:
          ValueError: if `filename` is empty.
      """
  ```

### 15.6 Inline comments
- Comments at the **start of each logical block** (~5–10 lines) explaining WHY this block exists.
- Comments may explain WHAT a non-obvious line does (e.g., bitwise tricks, broadcasting tricks, framework-specific quirks).
- **Forensic-specific decisions get explicit warning-style comments**, e.g.:
  ```python
  # --- WARNING: do NOT add JPEG or Gaussian-noise augmentation here. ---
  # Both destroy the ELA forensic signal we rely on. See PROJECT_SCOPE.md §5.4.
  augment = tf.keras.Sequential([
      tf.keras.layers.RandomFlip("horizontal"),
      tf.keras.layers.RandomRotation(0.014),     # ±5° (rad: 5/360 * 2π ≈ 0.087, /6 ≈ 0.014)
      tf.keras.layers.RandomBrightness(0.1),
      tf.keras.layers.RandomContrast(0.1),
  ])
  ```
- Stale comments are deleted at the **end-of-Week-2** and **end-of-Week-4** code review checkpoints (R12).

### 15.7 Logging

`src/log_utils.py` exposes a single function:

```python
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger writing to stdout + rotating file under logs/."""
```

Every module starts with:

```python
from src.log_utils import get_logger

logger = get_logger(__name__)
```

**Levels:**
- `DEBUG` — shapes, batch indices, per-batch ELA min/max, tensorflow graph internals. Off by default; enable via `--log-level DEBUG` CLI flag.
- `INFO` — milestones: script start (with hyperparams), epoch start/end (loss + val_auc + val_f1 + duration), checkpoint saved, eval start/end (per-metric values + CI brackets), HF Space request handled.
- `WARNING` — caught-and-handled exceptions (bad upload, decode error, missing optional file).
- `ERROR` — unrecoverable: missing required file, model build failure, OOM, dataset not downloaded.

**Format:** `%(asctime)s  %(levelname)-7s  %(name)s  %(message)s` (e.g., `2026-05-19 14:32:01  INFO     src.train  Epoch 4/10 | train_loss=0.412 | val_auc=0.872 | dur=183s`).

**Destinations:** stdout (color-coded if isatty) + `logs/{script}_{YYYYMMDD_HHMMSS}.log` (rotating, keep last 5). The `logs/` directory is gitignored.

**Boilerplate:** the same `get_logger` is reused in the Streamlit app — Page 1 logs requests, Page 2 logs which model was selected and any artefact-load errors.

### 15.8 Banned patterns (student-grade discipline)
- No `from module import *`.
- No metaclasses, monkey-patching, or `globals()` manipulation.
- No decorators beyond `@tf.function`, `@dataclass`, `@pytest.fixture`, `@staticmethod`, `@classmethod`, `@property`, `@st.cache_data`, `@st.cache_resource`, `@functools.lru_cache`.
- No lambdas longer than one line.
- No silent `try/except` — every caught exception must log at WARNING or ERROR with the message.

---

> **Amendment protocol.** Living document. Any change to §3 (Constraints), §4 (Non-Goals), §2 (Success Criteria), or §10–§15 requires explicit team agreement and a new dated entry appended to §9 (Decision Log). New rounds are numbered sequentially.
