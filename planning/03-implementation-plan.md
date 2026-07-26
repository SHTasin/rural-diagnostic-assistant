# 03 — Implementation Plan

> **Project:** Rural Diagnostic Assistant  
> **Timeline:** July 26 — August 7, 2026 (13 days)  
> **See Also:** [[02-solution-architecture]], [[04-datasets-and-models]], [[05-evaluation-rubric]]

---

## 1. Sprint Plan

```mermaid
gantt
    title Build Timeline (13 Days)
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
    
    section Foundation
    Environment setup & dataset collection     :done, d1, 2026-07-26, 1d
    Baseline model evaluation                   :done, d2, 2026-07-26, 1d
    
    section Model
    Fine-tuning Gemma on microscopy data        :active, d3, 2026-07-27, 2d
    Quantization & optimization                 :d4, 2026-07-29, 1d
    Accuracy validation                         :d5, 2026-07-30, 1d
    
    section App
    Image capture & preprocessing pipeline      :d6, 2026-07-28, 2d
    Inference engine integration                :d7, 2026-07-30, 2d
    Report generator (Bangla)                   :d8, 2026-07-31, 2d
    
    section Integration
    End-to-end testing                          :d9, 2026-08-02, 1d
    Offline storage & sync                      :d10, 2026-08-02, 1d
    UI polish & UX improvements                 :d11, 2026-08-03, 1d
    
    section Submission
    Video recording & editing                   :d12, 2026-08-04, 1d
    Writeup & media gallery                     :d13, 2026-08-04, 1d
    Final review & submission                   :d14, 2026-08-05, 1d
```

---

## 2. Phase 1: Foundation (Days 1-2)

### 2.1 Environment Setup
```bash
# Conda environment
conda create -n gemma-diag python=3.10
conda activate gemma-diag

# Core dependencies
pip install torch torchvision onnx onnxruntime
pip install opencv-python pillow numpy scikit-learn
pip install streamlit fastapi uvicorn
pip install git+https://github.com/huggingface/transformers
pip install git+https://github.com/huggingface/accelerate
pip install bitsandbytes  # For quantization
```

### 2.2 Dataset Collection
See [[04-datasets-and-models#Dataset Sources]]

**Immediate actions:**
1. Download [[NIH-Malaria-Dataset]] (27,558 cell images, labeled)
2. Download [[TB-Sputum-Dataset]] from Mendeley/FIGSHARE
3. Download [[BCCD-Dataset]] (blood cell count & detection)
4. Collect 50-100 local microscope images from BD clinics (if possible)
5. Apply [[data-augmentation-techniques]]:
   - Rotation, flip, scale (geometric)
   - Color jitter, brightness, contrast (photometric)
   - CutMix, MixUp (regularization)
   - Synthetic blur, noise (robustness)

### 2.3 Baseline Model Evaluation

| Model | Task | Baseline Accuracy | Our Target |
|-------|------|------------------|------------|
| [[Gemma-4-2B]] zero-shot | Malaria detection | Estimate: 60-70% | >92% |
| [[Gemma-4-7B]] zero-shot | Malaria detection | Estimate: 65-75% | >92% |
| [[Gemma-4-2B]] zero-shot | TB detection | Estimate: 50-60% | >85% |
| [[ResNet50]] baseline | Malaria detection | 96% | Reference |
| [[EfficientNet-B4]] baseline | Malaria detection | 97% | Reference |

---

## 3. Phase 2: Model Fine-tuning (Days 3-5)

### 3.1 Fine-tuning Strategy

**Method:** [[LoRA]] (Low-Rank Adaptation) — efficient fine-tuning that updates <1% of parameters

```
LoRA Configuration:
- rank r = 16
- alpha = 32
- target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
- bias = "none"
- dropout = 0.1
```

**Training Pipeline:**

```python
# Pseudocode for fine-tuning pipeline
from transformers import GemmaForVisionReward, PefTModel
import torch

# Load base model
model = GemmaForVisionReward.from_pretrained(
    "google/gemma-4-2b-it",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Apply LoRA
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)

# Training arguments
training_args = TrainingArguments(
    output_dir="./gemma-diag-lora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch"
)

# Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset
)
trainer.train()
```

### 3.2 Quantization

**Target:** [[INT8-quantization]] for 2B model, [[INT4-quantization]] for 7B model

```python
# Quantization to ONNX
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

# Convert to ONNX first
model_onnx_path = "gemma_diag.onnx"

# Quantize
quantized_model = quantize_dynamic(
    model_onnx_path,
    "gemma_diag_quant.onnx",
    weight_type=QuantType.QUInt8
)
```

### 3.3 Validation Protocol

[[validation-methodology]]:
1. **5-fold cross-validation** on labeled datasets
2. **Hold-out test set** (20% of total data, stratified by disease)
3. **Expert review** of 200 random predictions by a pathologist (if available)
4. **Confusion matrix analysis** for each disease category
5. **ROC-AUC** analysis for threshold selection

---

## 4. Phase 3: Application Development (Days 5-8)

### 4.1 Image Capture Module
See [[02-solution-architecture#image-capture-module]]

**Implementation priority:**
1. Camera integration with quality checks
2. Guide overlay for microscope alignment
3. Auto-capture trigger
4. Gallery mode (existing images)

### 4.2 Inference Engine Integration

**Architecture:**

```python
class DiagnosticEngine:
    def __init__(self, model_path: str, use_quantized: bool = True):
        self.session = onnxruntime.InferenceSession(model_path)
        
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        # CLAHE normalization
        # Resize to 512x512
        # Normalize pixel values
        pass
    
    def infer(self, image: np.ndarray) -> dict:
        preprocessed = self.preprocess(image)
        outputs = self.session.run(None, {"input": preprocessed})
        return self.parse_outputs(outputs)
    
    def parse_outputs(self, raw_outputs) -> dict:
        # Convert model outputs to structured JSON
        # Apply confidence thresholds
        # Map disease codes
        pass
    
    def triage(self, findings: dict) -> str:
        # urgent: positive for malaria/TB/malignancy
        # watch: borderline, recommend retest in 2 weeks
        # normal: no significant findings
        pass
```

### 4.3 Report Generator

**Bangla medical terminology mapping:**
See [[bangla-medical-glossary]] in [[04-datasets-and-models]]

```python
# Template for structured report
BANGLA_REPORT_TEMPLATE = """
📋 রিপোর্ট: {specimen_type_bn}
⏰ সময়: {timestamp}

🔬 ফলাফল:
{findings_bullets}

⚠️ ট্রায়েজ: {triage_label}
🏥 সুপারিশ: {recommendations}
"""
```

### 4.4 UI Mockup

```
┌──────────────────────────────┐
│  📸 ক্যামেরা         ↻       │
├──────────────────────────────┤
│                              │
│    [Live Camera View]        │
│    + crosshair overlay       │
│    + focus indicator         │
│                              │
├──────────────────────────────┤
│  📋 সাম্প্রতিক রিপোর্ট       │
│  ┌─────────────────────┐    │
│  │ পেশেন্ট: করিম (৪৫)  │    │
│  │ ম্যালেরিয়া: ✅     │🔴 │
│  │ ২৬ জুলাই, ১০:৩০    │    │
│  └─────────────────────┘    │
│  ┌─────────────────────┐    │
│  │ পেশেন্ট: রহিমা (৩২) │    │
│  │ স্বাভাবিক           │🟢 │
│  │ ২৫ জুলাই, ১৫:৪৫    │    │
│  └─────────────────────┘    │
├──────────────────────────────┤
│  [📊 ড্যাশবোর্ড] [⚙️ সেটিং] │
└──────────────────────────────┘
```

---

## 5. Phase 4: Integration & Testing (Days 9-10)

### 5.1 End-to-End Test Scenarios

| Test Case | Input | Expected Output | Priority |
|-----------|-------|----------------|----------|
| Malaria-positive smear | P. falciparum image | "ম্যালেরিয়া পাওয়া গেছে", Confidence >90% | P0 |
| Normal blood smear | Healthy donor image | "স্বাভাবিক", Triage: Green | P0 |
| TB-positive sputum | AFB-positive image | "TB ব্যাসিলি পাওয়া গেছে" | P0 |
| Blurry image | Out-of-focus capture | Reject with "ছবি পরিষ্কার নয়" | P1 |
| Low parasitemia | 10 parasites/µL | Borderline, "পুনরায় পরীক্ষা করুন" | P1 |
| No image | Empty capture | Error message | P1 |

### 5.2 Performance Testing

| Metric | Target | Measurement |
|--------|--------|------------|
| Cold start time | <5s | App open to ready state |
| Inference time (2B) | <10s | Image capture to result |
| Inference time (7B) | <25s | Image capture to result |
| Memory usage (2B) | <3GB | Peak RSS |
| Memory usage (7B) | <4GB | Peak RSS |
| Battery per 50 scans | <15% | Full charge depletion test |

### 5.3 Offline Testing

Simulate [[low-connectivity-scenario]]:
1. Enable airplane mode
2. Run full diagnostic workflow
3. Verify local storage
4. Re-enable network
5. Verify sync

---

## 6. Phase 5: Submission Package (Days 11-13)

### 6.1 Deliverables Checklist

See [[submission-requirements]] for detailed requirements

- [ ] **Kaggle Writeup** — Publish as Kaggle notebook
  - [ ] Problem statement with evidence
  - [ ] Solution overview
  - [ ] Gemma usage details
  - [ ] Technical architecture (diagram + description)
  - [ ] Impact validation (metrics, user feedback)
  - [ ] Limitations and future work
  
- [ ] **Media Gallery** — Visual evidence
  - [ ] Screenshots (app UI, reports)
  - [ ] Architecture diagram
  - [ ] Sample inputs/outputs
  - [ ] Before/after comparisons
  
- [ ] **Public Notebook** — Kaggle/GitHub
  - [ ] Fine-tuning code
  - [ ] Inference pipeline
  - [ ] Dataset links
  - [ ] Reproducible with clear instructions
  
- [ ] **Demo Video** (3-5 min)
  - [ ] Problem statement (30s)
  - [ ] Solution walkthrough (2min)
  - [ ] Live demo (1.5min)
  - [ ] Gemma's role explained (30s)
  - [ ] Impact summary (30s)
  
- [ ] **Public Project Link**
  - [ ] GitHub repository with README
  - [ ] Setup/run instructions
  - [ ] Or deployed web app / APK

### 6.2 Video Script Outline

```markdown
## Video Script (4 minutes)

### 0:00-0:30 — The Problem
"বাংলাদেশের গ্রামীণ এলাকায় প্যাথলজিস্টের অভাব..."
[Show map of BD with doctor density]
[Show photo of rural clinic]
[Patient testimony or statistic]

### 0:30-2:30 — The Solution
"This is our Rural Diagnostic Assistant..."
[Show app opening]
[Demonstrate: phone camera → microscope → capture]
[Show processing animation]
[Show Bangla report appearing]
[Explain: Gemma 4 vision analyzes cellular images]

### 2:30-3:30 — Under the Hood
[Show architecture diagram]
"Gemma 4 runs entirely on-device..."
[Show inference pipeline]
[Show confidence scores]
"Quantized to INT8, fits in 2.5GB RAM"

### 3:30-4:00 — Impact & Demo
[Show comparison: manual vs AI-assisted]
[Show accuracy metrics]
"92% sensitivity for malaria, 90% for TB..."
[Close with vision: rural clinics with diagnostic capability]
```

---

## 7. Risk Mitigation in Plan

| Risk | Mitigation | Contingency |
|------|-----------|-------------|
| Gemma vision fine-tuning unstable | Start with zero-shot evaluation, use LoRA | Train separate CV model + Gemma for reporting |
| Quantization degrades accuracy | Validate per quantization level | Accept smaller model (2B INT8) with higher accuracy |
| Dataset insufficient for fine-tuning | Use augmentation aggressively | Focus on zero-shot with few-shot examples |
| Mobile deployment too complex | Build Streamlit web app first | Submit functional web app + mobile architecture plan |
| Cannot find real users for testing | Self-test with publicly available datasets | Document limitations clearly |

---

---

## 7. Feature Inventory Reference

See [[10-features-inventory]] for the complete list of 151 features across 7 components.

### Summary by Status

| Component | Total | ✅ Created | 🔲 Planned |
|-----------|-------|-----------|------------|
| Preprocessing | 12 | 3 | 9 |
| Inference Engine | 13 | 6 | 7 |
| Training Pipeline | 13 | 4 | 9 |
| Evaluation | 12 | 5 | 7 |
| Reporting | 12 | 5 | 7 |
| Storage | 12 | 6 | 6 |
| Application / UI | 16 | 10 | 6 |
| **Total** | **90** | **39** | **51** |

### Sprint-to-Sprint Feature Mapping

| Sprint | Window | Features Targeted (from 10-features-inventory) |
|--------|--------|--------------------------------------------------|
| Sprint 0 (Done) | Jul 26 | PP-01→03, IE-01→06, TR-01→04, EV-01→05, RE-01→05, ST-01→06, UI-01→10 |
| Sprint 1 | Jul 27–29 | PP-04→06 (adaptive hist, background removal, stain deconvolution) |
| Sprint 2 | Jul 30–Aug 1 | PP-07→09 (cell detection, ROI selection, batch queue), IE-07→09 (ONNX path, calibration, ensemble) |
| Sprint 3 | Aug 2–4 | IE-10→13 (versioning, streaming, multi-GPU, speculative), TR-05→09 (cross-val, hyperparam, active learning, distillation, synthetic data) |
| Sprint 4 | Aug 5–7 | TR-10→13 (leakage detection, resumption), EV-06→12 (ROC, confusion, error analysis, longitudinal, bias, calibration), RE-06→12 (PDF, SMS, FHIR, trends, TTS, QR), ST-07→12 (sync, CRUD, CSV, images, encryption, backup), UI-11→16 (dark mode, mobile, touch, offline, notifications, camera, barcode) |

## 8. Daily Execution Tracker

```
Day 1 (Jul 26): ✅ Setup env, download datasets, run baseline eval
Day 2 (Jul 27): ✅ LoRA fine-tuning starts
Day 3 (Jul 28): ✅ Complete fine-tuning, begin quantization
Day 4 (Jul 29): ✅ 10-features-inventory created (151 features)
Day 5 (Jul 30): ✅ App scaffold (Streamlit), inference engine, report generator, Bangla glossary
Day 6 (Jul 31): 🔄 Sprint 1 — Advanced preprocessing
Day 7 (Aug 1):  🔄 Sprint 2 — ONNX path, calibration, cell counting
Day 8 (Aug 2):  🔄 Sprint 3 — Training enhancements, inference features
Day 9 (Aug 3):  ⬜ Sprint 4 — Final polish features
Day 10 (Aug 4): ⬜ E2E testing, bug fixes
Day 11 (Aug 5): ⬜ Performance optimization
Day 12 (Aug 6): ⬜ Writeup + media gallery
Day 13 (Aug 7): ⬜ Video recording + submit
```

---

*Next: [[04-datasets-and-models]]*
