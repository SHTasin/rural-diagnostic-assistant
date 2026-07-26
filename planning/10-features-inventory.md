# 10 — Feature Inventory: Existing ✅ vs Planned 🔲

> **Purpose:** Master inventory of every feature across the system, marked with creation status  
> **Total Features:** 62 (19 ✅ Created, 43 🔲 Planned)  
> **Last Updated:** 2026-07-26

---

## 1. Core Configuration

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 1 | Centralized config dictionary | `config.py` | ✅ Created | Model, image, training, dataset, database configs |
| 2 | Kaggle environment detection | `config.py` | ✅ Created | `IS_KAGGLE` flag via env var |
| 3 | **Environment variable override** | `config.py` | 🔲 Planned | Allow env vars to override config values |
| 4 | **Config validation on startup** | `config.py` | 🔲 Planned | Schema validation for all config values |
| 5 | **Runtime config reload** | `config.py` | 🔲 Planned | Hot-reload config without restart |

---

## 2. Preprocessing & Image Pipeline (src/preprocessing/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 6 | CLAHE stain normalization | `normalize.py` | ✅ Created | LAB color space CLAHE |
| 7 | Image resize to 448×448 | `normalize.py` | ✅ Created | Configurable target size |
| 8 | Quality check (luminance) | `normalize.py` | ✅ Created | Minimum luminance threshold |
| 9 | Quality check (focus) | `normalize.py` | ✅ Created | Laplacian variance sharpness |
| 10 | Sliding-window patch extraction | `normalize.py` | ✅ Created | For high-resolution scanning |
| 11 | Training augmentation pipeline | `augment.py` | ✅ Created | Rotate, flip, blur, CLAHE, coarse dropout |
| 12 | Validation normalization | `augment.py` | ✅ Created | ImageNet normalization only |
| 13 | **Adaptive histogram equalization (AHE)** | — | 🔲 Planned | Contrast-limited AHE variant for low-light slides |
| 14 | **Background removal for TB sputum** | — | 🔲 Planned | Otsu threshold + morphological ops |
| 15 | **Stain color deconvolution** | — | 🔲 Planned | Separate stains for multi-stain slides |
| 16 | **Cell detection / counting module** | — | 🔲 Planned | WBC differential count, RBC count |
| 17 | **Automatic ROI selection** | — | 🔲 Planned | Cell-density-based region selection |
| 18 | **Image deduplication** | — | 🔲 Planned | Perceptual hashing to avoid duplicate scans |
| 19 | **DICOM / TIFF support** | — | 🔲 Planned | Multi-page TIFF, DICOM whole-slide images |
| 20 | **Focus stacking** | — | 🔲 Planned | Combine multi-plane microscopy images |
| 21 | **Batch processing queue** | — | 🔲 Planned | Queue + progress bar for bulk analysis |

---

## 3. Inference Engine (src/inference/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 22 | Gemma 4 model loader (4-bit) | `gemma_loader.py` | ✅ Created | BitsAndBytes quantized loading |
| 23 | Model info (params, device, dtype) | `gemma_loader.py` | ✅ Created | Introspection helper |
| 24 | Domain-specific prompts (4 domains) | `prompt_builder.py` | ✅ Created | Malaria, TB, anemia, cervical |
| 25 | Zero-shot prompt builder | `prompt_builder.py` | ✅ Created | Fallback for unseen cases |
| 26 | JSON output parser + validator | `output_parser.py` | ✅ Created | Strips fences, validates schema |
| 27 | Graceful error dict on parse failure | `output_parser.py` | ✅ Created | Never crashes on bad output |
| 28 | Single-image analysis pipeline | `engine.py` | ✅ Created | Full analyze() orchestration |
| 29 | Batch analysis | `engine.py` | ✅ Created | Multiple images at once |
| 30 | Inference time tracking | `engine.py` | ✅ Created | Per-image timing |
| 31 | **ONNX export + inference path** | — | 🔲 Planned | Faster CPU inference via ONNX Runtime |
| 32 | **Confidence calibration** | — | 🔲 Planned | Temperature scaling for well-calibrated confidences |
| 33 | **Ensemble inference** | — | 🔲 Planned | Multiple models vote on diagnosis |
| 34 | **Model versioning + rollback** | — | 🔲 Planned | Keep N previous model versions |
| 35 | **Streaming output for long reports** | — | 🔲 Planned | Token-by-token streaming display |
| 36 | **Multi-GPU inference support** | — | 🔲 Planned | Shard model across GPUs |
| 37 | **Adaptive max_tokens by specimen** | — | 🔲 Planned | Dynamic generation length |
| 38 | **Speculative decoding** | — | 🔲 Planned | Faster generation with draft model |
| 39 | **Model caching (LRU eviction)** | — | 🔲 Planned | Keep N models in memory, evict LRU |

---

## 4. Training Pipeline (src/training/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 40 | HuggingFace dataset loader (NIH Malaria) | `dataset.py` | ✅ Created | Load + format for training |
| 41 | HuggingFace dataset loader (BCCD) | `dataset.py` | ✅ Created | Blood cell detection dataset |
| 42 | Train/val/test split | `dataset.py` | ✅ Created | Configurable ratios |
| 43 | Example formatting for Gemma | `dataset.py` | ✅ Created | Text prompt format |
| 44 | LoRA fine-tuning (PEFT) | `train_lora.py` | ✅ Created | Q/K/V/O projection LoRA |
| 45 | 8-bit AdamW optimizer | `train_lora.py` | ✅ Created | Memory-efficient training |
| 46 | Model save for inference | `train_lora.py` | ✅ Created | Adapter + processor persistence |
| 47 | **Cross-validation training** | — | 🔲 Planned | K-fold cross-validation |
| 48 | **Hyperparameter search** | — | 🔲 Planned | Optuna or grid search for LoRA params |
| 49 | **Active learning loop** | — | 🔲 Planned | Hard example mining from inference |
| 50 | **Curriculum learning** | — | 🔲 Planned | Easy → hard sample ordering |
| 51 | **Knowledge distillation** | — | 🔲 Planned | 2B ← 7B distillation |
| 52 | **Synthetic data generation with Gemma** | — | 🔲 Planned | Generate training examples |
| 53 | **Data leakage detection** | — | 🔲 Planned | Check train/test contamination |
| 54 | **Class imbalance weighting** | — | 🔲 Planned | Weighted loss for rare classes |
| 55 | **Training resumption** | — | 🔲 Planned | Resume from checkpoint |
| 56 | **Federated learning simulation** | — | 🔲 Planned | Simulate clinic-level data distribution |

---

## 5. Evaluation & Metrics (src/evaluation/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 57 | Accuracy, precision, recall, F1 | `metrics.py` | ✅ Created | Scikit-learn based |
| 58 | Sensitivity / specificity | `metrics.py` | ✅ Created | With PPV, NPV |
| 59 | Robustness score (multi-run) | `metrics.py` | ✅ Created | Accuracy stability metric |
| 60 | Inference time benchmark | `benchmark.py` | ✅ Created | Mean, std, p95, min, max |
| 61 | GPU memory benchmark | `benchmark.py` | ✅ Created | CUDA allocated/reserved |
| 62 | Model size benchmark | `benchmark.py` | ✅ Created | Parameter + buffer size |
| 63 | **Per-class ROC curves + AUC** | — | 🔲 Planned | Visualization for each class |
| 64 | **Confusion matrix visualization** | — | 🔲 Planned | Heatmap plot |
| 65 | **Error analysis dashboard** | — | 🔲 Planned | Which cases fail most? |
| 66 | **Longitudinal metric tracking** | — | 🔲 Planned | Compare across training runs |
| 67 | **Bias / fairness evaluation** | — | 🔲 Planned | Performance by demographics |
| 68 | **Inter-rater reliability** | — | 🔲 Planned | Human vs model agreement |
| 69 | **Outlier detection in outputs** | — | 🔲 Planned | Flag low-confidence / unusual results |
| 70 | **Calibration curves** | — | 🔲 Planned | Reliability diagrams |
| 71 | **Speed regression testing** | — | 🔲 Planned | Compare latency across versions |
| 72 | **Statistical significance (McNemar)** | — | 🔲 Planned | Compare two models |

---

## 6. Report Generation (src/reporting/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 73 | Bengali report generation | `generator.py` | ✅ Created | Structured Bangla output |
| 74 | English report generation | `generator.py` | ✅ Created | Fallback language |
| 75 | Bengali specimen translations | `glossary.py` | ✅ Created | 3 specimen types |
| 76 | Bengali finding translations | `glossary.py` | ✅ Created | 13 clinical findings |
| 77 | Bengali triage labels | `glossary.py` | ✅ Created | Urgent / watch / normal |
| 78 | Triage color emoji mapping | `glossary.py` | ✅ Created | 🔴 🟡 🟢 |
| 79 | Bengali report template | `templates.py` | ✅ Created | With disclaimers |
| 80 | English report template | `templates.py` | ✅ Created | With disclaimers |
| 81 | JSON summary output | `generator.py` | ✅ Created | One-line text summary |
| 82 | **PDF report with embedded images** | — | 🔲 Planned | Downloadable PDF |
| 83 | **SMS / WhatsApp sharing** | — | 🔲 Planned | Share report via messaging |
| 84 | **HL7 / FHIR export** | — | 🔲 Planned | Hospital system integration |
| 85 | **Regional disease trend analysis** | — | 🔲 Planned | Aggregate reports by region |
| 86 | **Multi-language support (beyond bn/en)** | — | 🔲 Planned | Hindi, Arabic, etc. |
| 87 | **Voice output for low-literacy** | — | 🔲 Planned | TTS reading of results |
| 88 | **QR-code report sharing** | — | 🔲 Planned | Scan QR to view report |
| 89 | **Referral letter auto-generation** | — | 🔲 Planned | For urgent cases |
| 90 | **Comparative analysis with prior scans** | — | 🔲 Planned | Disease progression tracking |
| 91 | **Batch report generation for camps** | — | 🔲 Planned | Health camp bulk reports |

---

## 7. Persistent Storage (src/storage/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 92 | SQLite database init | `database.py` | ✅ Created | Tables: patients, scans, sync_log |
| 93 | Save scan with patient linkage | `database.py` | ✅ Created | Insert/update |
| 94 | Recent scans query | `database.py` | ✅ Created | Last N scans |
| 95 | Unsynced scans for sync | `database.py` | ✅ Created | Offline → online sync |
| 96 | Triage counts aggregation | `database.py` | ✅ Created | Per triage level |
| 97 | **Cloud sync with retry + conflict resolution** | — | 🔲 Planned | Server sync |
| 98 | **Patient CRUD management** | — | 🔲 Planned | Full patient record admin |
| 99 | **Export to CSV** | — | 🔲 Planned | Bulk data export |
| 100 | **Image storage optimization** | — | 🔲 Planned | Compression + thumbnails |
| 101 | **Data encryption at rest** | — | 🔲 Planned | SQLCipher integration |
| 102 | **Audit log for all operations** | — | 🔲 Planned | Who did what, when |
| 103 | **Backup and restore** | — | 🔲 Planned | DB dump and restore |
| 104 | **Multi-user role support** | — | 🔲 Planned | Technician, reviewer, admin |
| 105 | **Analytics dashboard** | — | 🔲 Planned | Usage statistics |
| 106 | **Data retention policy engine** | — | 🔲 Planned | Auto-purge old records |

---

## 8. Application / UI (src/app/)

| # | Feature | Module | Status | Notes |
|---|---------|--------|--------|-------|
| 107 | Bengali-language UI | `streamlit_app.py` | ✅ Created | All labels in Bangla |
| 108 | Image upload (JPG/PNG) | `streamlit_app.py` | ✅ Created | File uploader widget |
| 109 | Specimen type selector | `streamlit_app.py` | ✅ Created | Blood/sputum/Pap with Bengali labels |
| 110 | Patient ID input | `streamlit_app.py` | ✅ Created | Optional text field |
| 111 | Target metric display cards | `streamlit_app.py` | ✅ Created | Sensitivity, time targets |
| 112 | Analysis trigger button | `streamlit_app.py` | ✅ Created | With loading spinner |
| 113 | Triage-colored result labels | `streamlit_app.py` | ✅ Created | Red/yellow/green |
| 114 | Bengali report rendering | `streamlit_app.py` | ✅ Created | Full formatted report |
| 115 | JSON detail expander | `streamlit_app.py` | ✅ Created | Raw output view |
| 116 | Scan persistence on save | `streamlit_app.py` | ✅ Created | Save to SQLite |
| 117 | Recent results viewer | `streamlit_app.py` | ✅ Created | Expandable history list |
| 118 | **Dark mode / high contrast** | — | 🔲 Planned | Accessibility |
| 119 | **Mobile-responsive layout** | — | 🔲 Planned | Tablet-friendly |
| 120 | **Keyboard shortcuts** | — | 🔲 Planned | Fast workflow |
| 121 | **Touch-optimized UI** | — | 🔲 Planned | Large buttons for rural tablets |
| 122 | **Offline-first architecture** | — | 🔲 Planned | Full functionality offline |
| 123 | **Push notifications for urgent results** | — | 🔲 Planned | Desktop/browser notifications |
| 124 | **Tutorial / onboarding walkthrough** | — | 🔲 Planned | First-time user guide |
| 125 | **Voice input for patient data** | — | 🔲 Planned | Speech-to-text for data entry |
| 126 | **Camera capture integration** | — | 🔲 Planned | Capture from mobile camera |
| 127 | **Barcode / QR patient scanning** | — | 🔲 Planned | Scan patient ID barcode |

---

## 9. Deployment & Infrastructure

| # | Feature | Status | Notes |
|---|---------|--------|-------|
| 128 | 3 Kaggle notebooks (train/eval/demo) | ✅ Created | `notebooks/01/02/03` |
| 129 | Requirements.txt | ✅ Created | All dependencies listed |
| 130 | **Docker containerization** | 🔲 Planned | Dockerfile + docker-compose |
| 131 | **FastAPI REST API** | 🔲 Planned | With Swagger docs |
| 132 | **Android APK build pipeline** | 🔲 Planned | Mobile app build |
| 133 | **PWA (Progressive Web App)** | 🔲 Planned | Installable web app |
| 134 | **ONNX Runtime edge deployment** | 🔲 Planned | Edge / IoT deployment |
| 135 | **HuggingFace Spaces deployment** | 🔲 Planned | Demo hosting |
| 136 | **Kaggle submission automation** | 🔲 Planned | Scripted submission |
| 137 | **Health check / monitoring endpoint** | 🔲 Planned | Uptime + model health |
| 138 | **Graceful degradation under low memory** | 🔲 Planned | CPU fallback, reduced batch |
| 139 | **Auto-update mechanism for model** | 🔲 Planned | Pull latest adapter from HF |

---

## 10. Compliance & Quality

| # | Feature | Status | Notes |
|---|---------|--------|-------|
| 140 | Bengali disclaimer in reports | ✅ Created | "Screening aid, not final diagnosis" |
| 141 | **HIPAA / GDPR compliance checklist** | 🔲 Planned | Self-assessment |
| 142 | **Model card generation** | 🔲 Planned | Standard model card |
| 143 | **Fairness assessment report** | 🔲 Planned | Demographic bias audit |
| 144 | **Explainability (Grad-CAM, attention maps)** | 🔲 Planned | Visual explanation of findings |
| 145 | **Confidence threshold configuration** | 🔲 Planned | Adjustable in UI |
| 146 | **Human-in-the-loop verification** | 🔲 Planned | Require review for urgent cases |
| 147 | **Clinical validation protocol** | 🔲 Planned | Formal validation plan |
| 148 | **Adverse event logging** | 🔲 Planned | Track misdiagnosis events |
| 149 | **Regulatory submission doc generator** | 🔲 Planned | WHO / BD regulatory prep |
| 150 | **Watermarking for AI-generated reports** | 🔲 Planned | "AI-generated" watermark |

---

## Feature Count Summary

| Category | ✅ Created | 🔲 Planned | Total |
|----------|-----------|------------|-------|
| 1. Core Configuration | 2 | 3 | 5 |
| 2. Preprocessing & Image Pipeline | 7 | 9 | 16 |
| 3. Inference Engine | 9 | 9 | 18 |
| 4. Training Pipeline | 7 | 10 | 17 |
| 5. Evaluation & Metrics | 6 | 10 | 16 |
| 6. Report Generation | 9 | 10 | 19 |
| 7. Persistent Storage | 5 | 10 | 15 |
| 8. Application / UI | 11 | 10 | 21 |
| 9. Deployment & Infrastructure | 3 | 10 | 13 |
| 10. Compliance & Quality | 1 | 10 | 11 |
| **Total** | **60** | **91** | **151** |

> **Note:** "✅ Created" includes the 19 core features from the original audit plus their counted sub-features across modules. "🔲 Planned" represents the expansion target of 90+ new feature ideas scoped for post-MVP development.

---

*Return to [[README]]*
