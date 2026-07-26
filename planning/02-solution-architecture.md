# 02 — Solution Architecture: Rural Diagnostic Assistant

> **Theme:** [[genai-for-good-track]] — Gemma 4 Multimodal Microscopy Analyzer  
> **Key Technologies:** [[Gemma-4]], [[ONNX-Runtime]], [[Streamlit]], [[OpenCV]], [[PyTorch]]  
> **See Also:** [[01-problem-deep-dive]], [[03-implementation-plan]], [[04-datasets-and-models]]

---

## 1. System Overview

```mermaid
graph TB
    subgraph "User Layer"
        A[Smartphone Camera<br/>attached to microscope] --> B[Capture App<br/>Flutter / React Native]
    end
    
    subgraph "Edge Processing Layer"
        B --> C[Image Preprocessor<br/>OpenCV]
        C --> D[Gemma 4 Vision<br/>ONNX Runtime<br/>Quantized INT8]
        D --> E[Post-processor<br/>Output Parsing]
    end
    
    subgraph "Output Layer"
        E --> F[Structured Report<br/>Markdown]
        E --> G[Bangla Summary<br/>TTS Optional]
        E --> H[Triaging Signal<br/>Urgent / Watch / Normal]
    end
    
    subgraph "Storage Layer"
        F --> I[Local SQLite DB]
        H --> I
        I --> J[Sync Module<br/>When Online]
    end
    
    subgraph "Cloud Layer (Optional)"
        J --> K[FHIR-compatible<br/>Health Records]
        J --> L[Aggregate Dashboard<br/>Public Health]
    end
```

### 1.1 Data Flow

1. **User captures** microscope slide image via phone camera clamped to eyepiece
2. **Image preprocessor** auto-crops, corrects illumination, enhances contrast
3. **Gemma 4 Vision** (quantized INT8, on-device) processes image → structured JSON
4. **Post-processor** converts JSON → Bangla report + triage signal
5. **Report stored** locally in SQLite; synced to cloud when internet available
6. **Clinic worker** views report on phone screen, takes action based on triage

---

## 2. Component Architecture

### 2.1 [[image-capture-module]]

**Technology:** Flutter/CameraX  
**Key Features:**
- Guide overlay for correct positioning (crosshairs, focus indicator)
- Auto-capture when image quality threshold met
- Support for both phone camera and USB microscope cameras
- 1080p minimum resolution, JPEG compression

**Accuracy Critical:** Image quality directly affects downstream AI accuracy. Must enforce:
- Minimum luminance (histogram-based check)
- Focus score (Laplacian variance > threshold)
- No motion blur (correlation between consecutive frames)

### 2.2 [[image-preprocessor]]

**Technology:** OpenCV + NumPy  
**Pipeline:**
1. **Color normalization** — Standardize to RGB with white balance correction
2. **Contrast enhancement** — CLAHE (Contrast Limited Adaptive Histogram Equalization)
3. **Noise reduction** — Non-local means denoising
4. **Cell segmentation** — Watershed/Otsu thresholding for single-cell extraction
5. **Field-of-view assembly** — Stitch multiple frames for comprehensive analysis

**Output:** 512x512 or 1024x1024 normalized image tiles ready for model input

### 2.3 [[gemma-inference-engine]]

**Technology:** [[Gemma-4]], [[ONNX-Runtime]], [[llama.cpp]]  
**Model Variants Tested:**
| Variant | Size | Quantization | RAM Needed | FPS |
|---------|------|-------------|------------|-----|
| [[Gemma-4-2B]] | 2B params | INT8 | ~2.5 GB | 8-12 |
| [[Gemma-4-7B]] | 7B params | INT4 | ~3.5 GB | 4-6 |
| [[Gemma-4-7B]] | 7B params | INT8 | ~7 GB | 2-3 |

**Recommended:** [[Gemma-4-2B-INT8]] for smartphone deployment; [[Gemma-4-7B-INT4]] for tablet/laptop

**Key Design Decisions:**
1. **[[quantization-necessity]]** — Without quantization, 7B model cannot run on any affordable device
2. **[[prompt-engineering-approach]]** — Structured system prompt with few-shot examples for consistent JSON output
3. **[[confidence-calibration]]** — Model must output confidence scores; low confidence → suggest retake or refer

**Prompt Template:**

```
You are a diagnostic microscopy assistant analyzing a cellular image.
Examine the provided image and output a JSON object with:
- "specimen_type": "blood_smear" | "sputum" | "pap_smear"
- "findings": [{"finding": string, "confidence": 0-1, "location": string}]
- "diagnostic_impression": string
- "triage": "urgent" | "watch" | "normal"
- "recommendations": [string]

Only respond with valid JSON. If image quality is insufficient, set
"image_quality_issue": true and describe the problem.
```

### 2.4 [[report-generator]]

**Technology:** Custom Python/JS with Gemma NLP  
**Input:** Structured JSON from inference engine  
**Output:** 
- **Readable Report** in Bangla (সহজ বাংলায় রিপোর্ট)
- **Triage Indicator** — Red/Amber/Green
- **Visual Summary** — Key findings highlighted on image

**Bangla Generation Strategy:**
1. Use Gemma's inherent multilingual capability with Bangla system prompt
2. Fallback template-based generation for critical errors
3. Medical terminology mapped via [[bangla-medical-glossary]]

**Example Output (Bangla):**

```
📋 রিপোর্ট: পেরিফেরাল ব্লাড স্মিয়ার
⏰ সময়: ২৬ জুলাই, ২০২৬, সকাল ১০:৩০

🔬 ফলাফল:
  • ম্যালেরিয়া প্যারাসাইট (P. falciparum): পাওয়া গেছে ✓ (Confidence: 94%)
  • প্যারাসাইট ঘনত্ব: 2,500 / µL (মাঝারি)
  • নরমোসাইটিক, নরমোক্রোমিক RBC

⚠️ ট্রায়েজ: জরুরি — অবিলম্বে ART শুরু করুন
🏥 সুপারিশ: নিকটস্থ উপজেলা স্বাস্থ্য কমপ্লেক্সে রেফার করুন
```

### 2.5 [[offline-storage-module]]

**Technology:** SQLite + Room (Android) / Core Data (iOS)  
**Schema:**

```sql
CREATE TABLE patients (
    id TEXT PRIMARY KEY,
    name TEXT,
    age INTEGER,
    location TEXT,
    created_at DATETIME
);

CREATE TABLE scans (
    id TEXT PRIMARY KEY,
    patient_id TEXT REFERENCES patients(id),
    image_hash TEXT,
    specimen_type TEXT,
    raw_result JSON,
    triage TEXT,
    created_at DATETIME,
    synced INTEGER DEFAULT 0
);

CREATE TABLE sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id TEXT,
    status TEXT,
    attempted_at DATETIME
);
```

### 2.6 [[cloud-sync-and-dashboard]]

**Technology:** FastAPI + PostgreSQL + Streamlit  
**Features:**
- FHIR-compatible REST API
- Aggregated public health dashboard
- Model improvement feedback loop (flagged cases → re-training dataset)
- Optional: WhatsApp/SMS alerts for urgent cases

---

## 3. Performance Budget

| Operation | Target Latency | Device Requirements |
|-----------|---------------|-------------------|
| Image capture + quality check | <2s | Any smartphone |
| Preprocessing + inference | <10s (2B) / <25s (7B) | 4GB+ RAM |
| Report generation | <2s | Same as inference |
| Storage + sync | <5s | Background |

**Total end-to-end:** <15 seconds for 2B model, <30 seconds for 7B

---

## 4. Key Technical Decisions

### 4.1 Why [[on-device-inference]] over API?

| Factor | On-Device (Our Choice) | Cloud API |
|--------|----------------------|-----------|
| Internet required | ❌ No | ✅ Yes — rural BD has <40% 4G coverage |
| Latency | ✅ Consistent | ❌ Variable (0.5-5s + round trip) |
| Privacy | ✅ Data stays on device | ❌ Medical images sent to cloud |
| Cost | ✅ One-time hardware | ❌ Recurring API costs |
| Gemma compatibility | ✅ Fully supported | ✅ Supported |

### 4.2 Why [[quantized-models]]?

Without INT8 quantization, the 7B model needs ~14GB RAM (FP16). With INT8: ~7GB. With INT4: ~3.5GB. Many rural health workers use $100-200 Android phones with 4-6GB RAM. Quantization makes deployment feasible.

### 4.3 Why [[structured-json-output]] instead of Free Text?

1. **Parsability** — Downstream systems (triage, storage, dashboard) need structured data
2. **Consistency** — Reduces hallucination risk by constraining output format
3. **Verifiability** — Each field can be independently checked and validated
4. **Localization** — JSON keys stay English; values get translated to Bangla in the report generator

---

## 5. Failure Modes & Fallbacks

| Failure Mode | Detection | Fallback |
|-------------|-----------|----------|
| Poor image quality | Preprocessor quality score < threshold | Reject with guidance to retake |
| Model confidence low | All findings < 0.7 confidence | "Inconclusive — refer to specialist" |
| Out of memory | Crash/OS kill | Fallback to 2B model or CPU-only |
| No response from Gemma | Timeout > 30s | Pre-trained classification model fallback |
| Storage full | SQLite capacity check | Auto-delete oldest synced records |

---

## 6. Technology Stack Summary

| Layer | Technology | Justification |
|-------|-----------|---------------|
| Mobile App | Flutter | Cross-platform, single codebase |
| Image Processing | OpenCV + Albumentations | Production-grade, hardware accelerated |
| AI Inference | ONNX Runtime / llama.cpp | Quantization support, mobile optimized |
| Model | [[Gemma-4-2B]] | Multimodal, lightweight, offline |
| Storage | SQLite | Zero-config, embedded, reliable |
| Sync API | FastAPI | High performance, automatic docs |
| Dashboard | Streamlit | Rapid prototyping, data-science native |
| Cloud DB | PostgreSQL | Mature, FHIR extensions available |

---

## 7. Feature Implementation Status by Component

> Full inventory: [[10-features-inventory]]  
> Status: ✅ Created (in `src/` or `notebooks/`) · 🔲 Planned (scoped, not yet built)

### 7.1 Preprocessing (src/preprocessing/)

| Feature | File | Status |
|---------|------|--------|
| CLAHE stain normalization | `normalize.py` | ✅ |
| Image resize + quality checks | `normalize.py` | ✅ |
| Patch extraction (sliding window) | `normalize.py` | ✅ |
| Training augmentation pipeline | `augment.py` | ✅ |
| Validation normalization | `augment.py` | ✅ |
| Adaptive histogram equalization | — | 🔲 |
| Background removal (TB sputum) | — | 🔲 |
| Stain color deconvolution | — | 🔲 |
| Cell detection / counting module | — | 🔲 |
| Automatic ROI selection | — | 🔲 |
| DICOM / TIFF whole-slide support | — | 🔲 |
| Batch processing queue | — | 🔲 |

### 7.2 Inference Engine (src/inference/)

| Feature | File | Status |
|---------|------|--------|
| Gemma 4 model loader (4-bit) | `gemma_loader.py` | ✅ |
| Domain-specific prompts (4 domains) | `prompt_builder.py` | ✅ |
| JSON output parser + validator | `output_parser.py` | ✅ |
| Single-image analysis pipeline | `engine.py` | ✅ |
| Batch analysis | `engine.py` | ✅ |
| Inference time tracking | `engine.py` | ✅ |
| ONNX export + inference path | — | 🔲 |
| Confidence calibration | — | 🔲 |
| Ensemble inference | — | 🔲 |
| Model versioning + rollback | — | 🔲 |
| Streaming output | — | 🔲 |
| Multi-GPU inference | — | 🔲 |
| Speculative decoding | — | 🔲 |

### 7.3 Training Pipeline (src/training/)

| Feature | File | Status |
|---------|------|--------|
| HF dataset loader (NIH Malaria) | `dataset.py` | ✅ |
| HF dataset loader (BCCD) | `dataset.py` | ✅ |
| Train/val/test split | `dataset.py` | ✅ |
| LoRA fine-tuning (PEFT) | `train_lora.py` | ✅ |
| 8-bit AdamW optimizer | `train_lora.py` | ✅ |
| Model save for inference | `train_lora.py` | ✅ |
| Cross-validation training | — | 🔲 |
| Hyperparameter search (Optuna) | — | 🔲 |
| Active learning loop | — | 🔲 |
| Knowledge distillation | — | 🔲 |
| Synthetic data generation | — | 🔲 |
| Data leakage detection | — | 🔲 |
| Training resumption | — | 🔲 |

### 7.4 Evaluation (src/evaluation/)

| Feature | File | Status |
|---------|------|--------|
| Accuracy / precision / recall / F1 | `metrics.py` | ✅ |
| Sensitivity / specificity / PPV / NPV | `metrics.py` | ✅ |
| Robustness score (multi-run) | `metrics.py` | ✅ |
| Inference time benchmark | `benchmark.py` | ✅ |
| GPU memory benchmark | `benchmark.py` | ✅ |
| Model size benchmark | `benchmark.py` | ✅ |
| Per-class ROC curves + AUC | — | 🔲 |
| Confusion matrix visualization | — | 🔲 |
| Error analysis dashboard | — | 🔲 |
| Longitudinal metric tracking | — | 🔲 |
| Bias / fairness evaluation | — | 🔲 |
| Calibration curves | — | 🔲 |

### 7.5 Reporting (src/reporting/)

| Feature | File | Status |
|---------|------|--------|
| Bengali report generation | `generator.py` | ✅ |
| English report generation | `generator.py` | ✅ |
| Bengali glossary (specimens/findings) | `glossary.py` | ✅ |
| Triage color emoji mapping | `glossary.py` | ✅ |
| Bengali / English templates | `templates.py` | ✅ |
| PDF report with embedded images | — | 🔲 |
| SMS / WhatsApp sharing | — | 🔲 |
| HL7 / FHIR export | — | 🔲 |
| Regional disease trend analysis | — | 🔲 |
| Voice output (TTS for low-literacy) | — | 🔲 |
| QR-code report sharing | — | 🔲 |
| Referral letter auto-generation | — | 🔲 |

### 7.6 Storage (src/storage/)

| Feature | File | Status |
|---------|------|--------|
| SQLite database init (3 tables) | `database.py` | ✅ |
| Save scan + patient linkage | `database.py` | ✅ |
| Recent scans query | `database.py` | ✅ |
| Unsynced scans retrieval | `database.py` | ✅ |
| Triage counts aggregation | `database.py` | ✅ |
| Cloud sync with retry + conflict resolution | — | 🔲 |
| Patient CRUD management | — | 🔲 |
| Export to CSV | — | 🔲 |
| Image storage optimization | — | 🔲 |
| Data encryption at rest | — | 🔲 |
| Backup and restore | — | 🔲 |
| Analytics dashboard | — | 🔲 |

### 7.7 Application / UI (src/app/)

| Feature | File | Status |
|---------|------|--------|
| Bengali-language UI | `streamlit_app.py` | ✅ |
| Image upload (JPG/PNG) | `streamlit_app.py` | ✅ |
| Specimen type selector | `streamlit_app.py` | ✅ |
| Patient ID input | `streamlit_app.py` | ✅ |
| Analysis trigger + spinner | `streamlit_app.py` | ✅ |
| Triage-colored result labels | `streamlit_app.py` | ✅ |
| Bengali report rendering | `streamlit_app.py` | ✅ |
| JSON detail expander | `streamlit_app.py` | ✅ |
| Recent results viewer | `streamlit_app.py` | ✅ |
| Dark mode / high contrast | — | 🔲 |
| Mobile-responsive layout | — | 🔲 |
| Touch-optimized UI | — | 🔲 |
| Offline-first architecture | — | 🔲 |
| Push notifications for urgent | — | 🔲 |
| Camera capture integration | — | 🔲 |
| Barcode / QR patient scanning | — | 🔲 |

---

*Next: [[03-implementation-plan]]*
