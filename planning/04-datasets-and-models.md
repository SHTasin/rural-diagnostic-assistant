# 04 — Datasets, Models & Fine-Tuning Strategy

> **Purpose:** Comprehensive data and model strategy for training Gemma on microscopy diagnostics  
> **See Also:** [[01-problem-deep-dive]], [[02-solution-architecture]], [[03-implementation-plan]], [[10-features-inventory]]

---

## 1. Dataset Sources

### 1.1 Primary Datasets (Microscopy Images)

| Dataset | Disease | Images | Labels | License | Access |
|---------|---------|--------|--------|---------|--------|
| [[NIH-Malaria-Dataset]] | Malaria | 27,558 | Infected/Uninfected | CC0 | [[link-nih-malaria]] |
| [[TB-Sputum-Mendeley]] | TB | 4,200 | AFB+/AFB- | CC BY 4.0 | [[link-tb-sputum]] |
| [[BCCD-Dataset]] | CBC | 12,400 | Cell type counts | MIT | [[link-bccd]] |
| [[SipakMed-Pap-Smear]] | Cervical | 9,549 | Normal/Abnormal | CC BY-NC | [[link-sipakmed]] |
| [[Raabin-WBC-Dataset]] | WBC | 17,000 | 5 WBC types | Research | [[link-raabin]] |
| [[PBMC-Single-Cell]] | General | 22,000 | Cell morphology | GPL | [[link-pbmc]] |

**Total available labeled microscopy images: ~92,000+**

### 1.2 [[bangla-medical-corpus]]

| Dataset | Content | Size | Type |
|---------|---------|------|------|
| [[Bangla-Medical-Terms]] | 12,000 medical terms with EN-BN mapping | CSV | Translation pairs |
| [[BD-Health-Data-Open]] | Public health surveys, reports | 500+ docs | Text/PDF |
| [[Bangla-Clinical-Notes]] | De-identified clinical notes | ~2,000 | Text |
| [[WHO-Bangla-Translations]] | WHO health guidelines in Bangla | 40+ docs | Text/PDF |

### 1.3 [[synthetic-data-generation]]

**Why synthetic data?**
- Augment rare classes (e.g., early-stage malaria with very low parasitemia)
- Create varied microscopy conditions (different stains, lighting, microscope types)
- Generate edge cases (artifacts, overlapping cells, debris)

**Tools:**
- [[Albumentations]] — Image augmentation library
- [[CellPose]] — Cell segmentation → synthetic rearrangement
- [[CycleGAN]] — Stain normalization and style transfer
- [[Diffusion-Models]] — Generate realistic synthetic cell images (advanced option)

**Target synthetic volume:** 20,000 additional images

### 1.4 [[dataset-split-strategy]]

```mermaid
graph LR
    A[Total: ~112,000 images] --> B[Train: 78,400 (70%)]
    A --> C[Validation: 16,800 (15%)]
    A --> D[Test: 16,800 (15%)]
    
    B --> E[Real: 64,400]
    B --> F[Synthetic: 14,000]
    
    C --> G[Real only]
    D --> H[Real only]
    
    H --> I[Disease-specific subsets]
    I --> I1[Malaria: 5,000]
    I --> I2[TB: 3,000]
    I --> I3[CBC/Anemia: 5,000]
    I --> I4[Cervical: 2,000]
    I --> I5[Mixed/Normal: 1,800]
```

**Stratification:** 
- Maintain disease prevalence ratios
- Ensure minimum 100 images per rare subclass
- Cross-validation folds respect patient-level separation (no same-patient images across folds)

---

## 2. Data Preprocessing Pipeline

### 2.1 [[image-standardization]]

```mermaid
graph LR
    A[Raw Image] --> B[Color Normalization]
    B --> C[Stain Normalization]
    C --> D[Background Removal]
    D --> E[Cell Detection]
    E --> F[Cropping to 512x512]
    F --> G[Normalization]
    G --> H[Model Input]
```

**Stain normalization** is critical because:
- Microscopy images vary dramatically by stain type (Giemsa, Wright, H&E, Pap)
- Different labs use different protocols
- Even same stain varies by batch, age, lighting

**Method:** [[Macenko-Stain-Normalization]] or [[Reinhard-Color-Transfer]]

### 2.2 [[data-augmentation-pipeline]]

```python
import albumentations as A

train_transform = A.Compose([
    A.RandomRotate90(p=0.5),
    A.Flip(p=0.5),
    A.Transpose(p=0.5),
    A.OneOf([
        A.MotionBlur(p=0.2),
        A.MedianBlur(blur_limit=3, p=0.1),
        A.Blur(blur_limit=3, p=0.1),
    ], p=0.3),
    A.OneOf([
        A.OpticalDistortion(p=0.3),
        A.GridDistortion(p=0.1),
    ], p=0.2),
    A.OneOf([
        A.CLAHE(clip_limit=2),
        A.RandomBrightnessContrast(),
    ], p=0.3),
    A.Cutout(num_holes=8, max_h_size=32, max_w_size=32, p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
```

---

## 3. Model Selection

### 3.1 [[gemma-model-variants]]

| Model | Parameters | Vision | Fine-tuning | Memory | Best For |
|-------|-----------|--------|-------------|--------|----------|
| [[Gemma-2-2B]] | 2B | ❌ No | ✅ LoRA | 2GB | Text-only baseline |
| [[Gemma-2-7B]] | 7B | ❌ No | ✅ LoRA | 4GB INT4 | Text-only baseline |
| [[Gemma-4-2B]] | 2B | ✅ Yes | ✅ LoRA | 2.5GB INT8 | **Primary choice** |
| [[Gemma-4-7B]] | 7B | ✅ Yes | ✅ LoRA | 3.5GB INT4 | High-accuracy option |
| [[Gemma-4-12B]] | 12B | ✅ Yes | ✅ LoRA | 7GB INT4 | Tablet/desktop only |

**Primary Choice:** [[Gemma-4-2B]] with INT8 quantization
- Best power-performance trade-off
- Fits on $150+ smartphones (4GB RAM typical)
- Native vision understanding without separate CV model

### 3.2 [[alternative-architectures-considered]]

| Approach | Pro | Con | Verdict |
|----------|-----|-----|---------|
| [[ResNet-50]] + [[Gemma-text]] | Proven CV accuracy, separate concerns | Two models, more complexity, no end-to-end | Fallback |
| [[YOLOv8]] for cell detection + [[Gemma-text]] | Best object detection | Needs two-stage pipeline, harder to deploy | Fallback |
| [[Gemma-4-end-to-end]] | Single model, multimodal understanding | Less tested for diagnostic tasks | **Primary** |
| [[CLIP]] + [[Gemma-text]] | Good zero-shot | CLIP not trained on medical images | Not preferred |

### 3.3 [[model-benchmark-plan]]

```python
# Benchmark template
benchmark_results = {
    "model": "gemma-4-2b",
    "quantization": "int8",
    "malaria": {
        "sensitivity": 0.0,
        "specificity": 0.0,
        "auc_roc": 0.0,
        "avg_inference_time_ms": 0
    },
    "tb": {
        "sensitivity": 0.0,
        "specificity": 0.0,
        "auc_roc": 0.0,
        "avg_inference_time_ms": 0
    },
    "anemia": {
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "avg_inference_time_ms": 0
    },
    "memory_usage_mb": 0,
    "model_size_mb": 0
}
```

---

## 4. Fine-Tuning Strategy

### 4.1 [[lora-configuration]]

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,            # Rank
    lora_alpha=32,   # Scaling factor
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
```

**Why LoRA over full fine-tuning?**
| Factor | Full Fine-Tuning | LoRA (Ours) |
|--------|-----------------|-------------|
| Trainable params | 2B-7B | ~3M-8M |
| GPU memory needed | 40GB+ | 12-16GB |
| Training time (estimate) | 3-5 days | 4-8 hours |
| Overfitting risk | High | Low |
| Model quality | Slightly better | Near-equivalent |

### 4.2 [[training-hyperparameters]]

```yaml
hyperparameters:
  learning_rate: 2e-4
  lr_scheduler: cosine
  warmup_steps: 100
  batch_size: 4
  gradient_accumulation_steps: 4
  effective_batch_size: 16
  num_epochs: 3
  optimizer: AdamW
  weight_decay: 0.01
  max_grad_norm: 1.0
  fp16: true
```

### 4.3 [[prompt-format]]

```
System: You are a diagnostic microscopy assistant. Analyze the given 
microscope image of a {specimen_type} specimen. Return findings in JSON format.

User: [IMAGE: blood_smear_microscopy.jpg]
Analyze this blood smear. Is there evidence of malaria parasites? 
If so, identify species and estimate parasitemia.

Assistant:
{
  "specimen_type": "blood_smear",
  "findings": [
    {"finding": "Plasmodium falciparum trophozoites detected", "confidence": 0.94},
    {"finding": "Parasitemia: moderate (~2,500 parasites/µL)", "confidence": 0.88},
    {"finding": "Normocytic, normochromic RBCs", "confidence": 0.95}
  ],
  "diagnostic_impression": "P. falciparum malaria, moderate parasitemia",
  "triage": "urgent",
  "recommendations": ["Start ART immediately", "Refer to district hospital"]
}
```

### 4.4 [[few-shot-examples]]

Include 5-10 high-quality few-shot examples in the prompt covering:
- Malaria-positive (P. falciparum and P. vivax)
- Malaria-negative (normal blood smear)
- TB-positive (AFB in sputum)
- TB-negative
- Various artifact types (stain precipitate, air bubbles, overlapping cells)
- Low-quality images (out of focus, too dark)

---

## 5. Evaluation Protocol

### 5.1 [[accuracy-metrics]]

| Disease | Primary Metric | Target | Secondary Metric | Target |
|---------|---------------|--------|-----------------|--------|
| Malaria | Sensitivity | >92% | Specificity | >95% |
| TB | Sensitivity | >90% | Specificity | >85% |
| Anemia type | Accuracy | >95% | F1-macro | >0.93 |
| Cervical | Sensitivity | >90% | Specificity | >85% |
| Overall | AUC-ROC | >0.95 | - | - |

### 5.2 [[calibration-metrics]]

| Metric | Target | Method |
|--------|--------|--------|
| ECE (Expected Calibration Error) | <0.05 | Reliability diagram |
| Brier Score | <0.10 | Mean squared error |
| AUPRC (Average Precision) | >0.90 | Precision-recall curve |

### 5.3 [[error-analysis-protocol]]

```python
def error_analysis(predictions, ground_truth):
    errors = {
        "false_positives": analyze_by_type(predictions, ground_truth, "FP"),
        "false_negatives": analyze_by_type(predictions, ground_truth, "FN"),
        "low_confidence_correct": analyze_low_conf_correct(predictions, ground_truth),
        "high_confidence_wrong": analyze_high_conf_wrong(predictions, ground_truth)
    }
    
    # Confusion matrix
    cm = confusion_matrix(ground_truth, predictions)
    
    # Error clustering
    # Group errors by image characteristics (stain type, lighting, cell density)
    error_clusters = cluster_errors(errors)
    
    return errors, cm, error_clusters
```

---

## 6. Deployment Optimization

### 6.1 [[model-compression-timeline]]

| Step | Size Before | Size After | Accuracy Impact | Time |
|------|------------|-----------|-----------------|------|
| Base Gemma-4-2B (BF16) | 4.0 GB | - | Baseline | - |
| ONNX export | 4.0 GB | 3.8 GB | <0.1% | 10 min |
| INT8 quantization | 3.8 GB | 1.9 GB | <1% | 30 min |
| Weight pruning (10%) | 1.9 GB | 1.7 GB | <0.5% | 20 min |
| **Final target** | | **<2 GB** | **<2% degradation** | |

### 6.2 [[caching-strategy]]

- Cache model weights on first launch (cold start heavier)
- Cache common inference results (normal blood smear template)
- Cache Bangla medical terms in memory

---

## 7. Data Privacy & Ethics

| Concern | Mitigation |
|---------|-----------|
| Patient identification | All images processed on-device; no PII sent to cloud |
| Data ownership | Patient data belongs to clinic / Ministry of Health |
| Model bias | Stratified training across demographics, balanced classes |
| False reassurance | Confidence thresholds enforced; low confidence → refer |
| Clinical validation | Not a diagnostic device — "assistive tool" disclaimer |

---

## 8. Key Links

| Resource | URL |
|----------|-----|
| [[Kaggle-Malaria-Dataset]] | https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria |
| [[NIH-Malaria-Dataset-Download]] | https://lhncbc.nlm.nih.gov/publication/pub9932 |
| [[TB-Sputum-Dataset]] | https://data.mendeley.com/datasets/ |
| [[Gemma-4-HuggingFace]] | https://huggingface.co/google/gemma-4 |
| [[LoRA-HuggingFace-Guide]] | https://huggingface.co/docs/peft/en/developer_guides/lora |

---

*Next: [[05-evaluation-rubric]]*
