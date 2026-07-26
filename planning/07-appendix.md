# 07 — Appendix: References, Tools & Resources

> **Purpose:** Central reference repository for all external resources used in the project  
> **See Also:** [[01-problem-deep-dive]], [[04-datasets-and-models]], [[10-features-inventory]]

---

## 1. Research Papers

### 1.1 AI Microscopy & Diagnostics

| Paper | Year | Task | Key Finding | URL |
|-------|------|------|-------------|-----|
| [[Rajpurkar-2022]] — Malaria detection | 2022 | Malaria smear classification | 97% AUC with CNN | [PubMed](https://pubmed.ncbi.nlm.nih.gov/) |
| [[Quinn-2016]] — TB screening | 2016 | TB sputum microscopy | 88% sensitivity, 82% specificity | [Nature](https://www.nature.com/) |
| [[Shiraz-2023]] — Anemia classification | 2023 | Anemia from blood smear | 95.3% accuracy, 12K images | [IEEE](https://ieeexplore.ieee.org/) |
| [[Bao-2024]] — Cervical cytology | 2024 | Pap smear analysis | 91.2% sensitivity, 67K images | [The Lancet](https://www.thelancet.com/) |
| [[Litjens-2017]] — DL in histopathology | 2017 | Survey | Comprehensive review of medical DL | [Medical Image Analysis](https://www.sciencedirect.com/) |

### 1.2 Gemma & LLM Papers

| Paper | Key Insight | Relevance |
|-------|-------------|-----------|
| [[Gemma-Technical-Report-2024]] | Architecture and training details | Model selection rationale |
| [[Gemma-4-Blog-2026]] | New multimodal capabilities | Vision integration approach |
| [[Hu-2021-LoRA]] | Low-rank adaptation for efficient fine-tuning | Fine-tuning strategy |
| [[Dettmers-2022-QLoRA]] | Quantized LoRA for consumer GPUs | Quantization approach |
| [[Ortiz-2024-LLM-Medical]] | LLMs for clinical decision support | Medical application patterns |

### 1.3 Bangladesh Health Systems

| Paper | Focus | Key Data |
|-------|-------|----------|
| [[Ahmed-2023-BD-Health]] | Rural healthcare access in BD | 4.8x urban-rural doctor ratio |
| [[WHO-BD-Profile-2023]] | Bangladesh health statistics | Disease burden, mortality data |
| [[Bangladesh-HIES-2023]] | Household income, health expenditure | Catastrophic health spending rates |

---

## 2. Software Tools & Frameworks

### 2.1 Core Stack

| Tool | Version | Purpose | Link |
|------|---------|---------|------|
| [[PyTorch]] | 2.2+ | Deep learning framework | https://pytorch.org |
| [[Transformers]] | 4.40+ | HuggingFace model library | https://huggingface.co/docs/transformers |
| [[PEFT]] | 0.10+ | Parameter-efficient fine-tuning | https://huggingface.co/docs/peft |
| [[ONNX-Runtime]] | 1.17+ | Cross-platform inference | https://onnxruntime.ai |
| [[llama.cpp]] | Latest | Efficient LLM inference on CPU | https://github.com/ggerganov/llama.cpp |
| [[OpenCV]] | 4.9+ | Image processing | https://opencv.org |
| [[Albumentations]] | 1.4+ | Image augmentation | https://albumentations.ai |
| [[Streamlit]] | 1.32+ | Rapid web app prototyping | https://streamlit.io |
| [[FastAPI]] | 0.110+ | Backend API | https://fastapi.tiangolo.com |
| [[Flutter]] | 3.22+ | Cross-platform mobile app | https://flutter.dev |
| [[SQLCipher]] | Latest | Encrypted local storage | https://www.zetetic.net/sqlcipher |

### 2.2 Quantization Tools

| Tool | Type | Notes |
|------|------|-------|
| [[bitsandbytes]] | 4/8-bit quantization | Native HuggingFace integration |
| [[ONNX-Quantization]] | Dynamic/Static quantization | Production deployment |
| [[GGML]] | CPU-optimized quantization | Used by llama.cpp |
| [[AWQ]] | Activation-aware quantization | Higher quality than naive |

### 2.3 Development & Debugging

| Tool | Purpose |
|------|---------|
| [[Weights-and-Biases]] | Experiment tracking |
| [[TensorBoard]] | Training visualization |
| [[Pytest]] | Testing framework |
| [[Black]] | Code formatting |
| [[Mypy]] | Type checking |

---

## 3. Datasets (Detailed)

### 3.1 [[NIH-Malaria-Dataset-Details]]

- **Source:** National Library of Medicine (US)
- **Images:** 27,558 cell images (13,779 parasitized, 13,779 uninfected)
- **Format:** RGB, varying sizes ~100x100 to 500x500
- **Collection:** Giemsa-stained thin blood smears
- **Citation:** Rajaraman et al. (2018)
- **Preprocessing needed:** Resize, stain normalization

### 3.2 [[TB-Sputum-Dataset-Details]]

- **Source:** Mendeley Data
- **Images:** 4,200 sputum microscopy images
- **Labels:** AFB positive/negative
- **Format:** JPEG, 1024x768
- **Stain:** Ziehl-Neelsen
- **Preprocessing needed:** Background removal, ROI extraction

### 3.3 [[BCCD-Dataset-Details]]

- **Source:** GitHub (BCCD)
- **Images:** 12,400 blood cell images
- **Labels:** WBC (eosinophil, lymphocyte, monocyte, neutrophil), RBC, platelet bounding boxes
- **Format:** JPEG, 640x480
- **Stain:** Wright-Giemsa
- **Use case:** CBC analysis, WBC differential

### 3.4 [[SipakMed-Pap-Smear-Details]]

- **Source:** SipakMed
- **Images:** 9,549 cervical cell images
- **Labels:** Normal vs abnormal (5 classes)
- **Format:** JPEG, 512x512
- **Stain:** Pap stain
- **Use case:** Cervical cancer screening

### 3.5 [[Bangla-Medical-Glossary]]

- **Terms:** ~12,000 medical terms
- **Format:** CSV (English → Bangla)
- **Sources:** WHO translations, BD medical textbooks, IEDCR resources
- **Coverage:** Anatomy, diseases, symptoms, medications, lab tests, procedures
- **Status:** Needs compilation from multiple sources

---

## 4. Hardware Specifications

### 4.1 [[target-deployment-hardware]]

| Device Type | Example | RAM | Storage | Price (BD) | Capability |
|------------|---------|-----|---------|------------|------------|
| Budget Android | Xiaomi Redmi 13C | 4GB | 64GB | ~৳14,000 | 2B INT8 only |
| Mid Android | Samsung Galaxy A15 | 6GB | 128GB | ~৳22,000 | 7B INT4 |
| Budget Tablet | Lenovo Tab M10 | 4GB | 64GB | ~৳18,000 | 2B INT8 + larger screen |
| Laptop | Used ThinkPad T480 | 16GB | 256GB | ~৳25,000 | Both models |

**Primary target:** Budget Android phone (4GB RAM, ~$125 USD) — the device most rural health workers already own

### 4.2 [[microscope-compatibility]]

| Microscope Type | Cost (BD) | Adapter Needed? | Image Quality |
|----------------|-----------|-----------------|---------------|
| Binocular compound | ৳15,000-30,000 | Phone clamp (৳500) | Good |
| Monocular student | ৳5,000-12,000 | Phone clamp (৳500) | Fair |
| USB digital | ৳8,000-15,000 | No | Good-Variable |
| Smartphone clip-on lens | ৳500-2,000 | No | Poor-Fair |

---

## 5. Competition Links

| Resource | URL |
|----------|-----|
| Competition Page | https://www.kaggle.com/competitions/build-with-gemma-bangladesh |
| Kaggle Terms | https://www.kaggle.com/terms |
| Gemma Documentation | https://ai.google.dev/gemma |
| Gemma on HuggingFace | https://huggingface.co/google |
| Gemma Vision Docs | https://ai.google.dev/gemma/vision |
| Kaggle Notebook Guide | https://www.kaggle.com/docs/competitions |
| Submission Guide | https://www.kaggle.com/competitions/build-with-gemma-bangladesh/submit |

---

## 6. Code Templates & Snippets

### 6.1 [[gemma-vision-inference-template]]

```python
import torch
from transformers import AutoProcessor, GemmaForConditionalGeneration

# Load model
model_id = "google/gemma-4-2b-it"
model = GemmaForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

# Prepare input
image = Image.open("microscopy_slide.jpg")
prompt = "Analyze this blood smear for malaria parasites."

# Process
inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")

# Generate
outputs = model.generate(**inputs, max_new_tokens=256)
result = processor.decode(outputs[0], skip_special_tokens=True)
```

### 6.2 [[lora-fine-tune-template]]

```python
# See 04-datasets-and-models.md#lora-configuration for full code
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1, bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)
trainer = Trainer(model=model, args=training_args, 
                  train_dataset=train_dataset)
trainer.train()
```

### 6.3 [[onnx-export-template]]

```python
import torch.onnx

dummy_input = torch.randn(1, 3, 512, 512).to("cuda")
onnx_path = "gemma_diag.onnx"

torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17
)
```

### 6.4 [[streamlit-app-template]]

```python
# Minimal Streamlit app scaffold
import streamlit as st
from PIL import Image
from diagnostic_engine import DiagnosticEngine

st.set_page_config("Rural Diagnostic Assistant", layout="centered")
st.title("🏥 গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট")

uploaded_file = st.file_uploader("মাইক্রোস্কোপ ছবি আপলোড করুন", type=["jpg", "png"])
if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="আপলোড করা ছবি")
    
    engine = DiagnosticEngine("gemma_diag_quant.onnx")
    with st.spinner("বিশ্লেষণ চলছে..."):
        result = engine.infer(image)
    
    st.subheader("📋 ফলাফল")
    st.json(result)
    
    triage_color = {"urgent": "red", "watch": "amber", "normal": "green"}
    st.markdown(f":{triage_color[result['triage']]}[**ট্রায়েজ: {result['triage']}**]")
```

---

## 7. Bangla Medical Terminology Sample

| English | বাংলা | Context |
|---------|-------|---------|
| Microscope | মাইক্রোস্কোপ | Equipment |
| Blood smear | রক্তের স্মিয়ার | Specimen type |
| Parasite | প্যারাসাইট | Finding |
| Malaria | ম্যালেরিয়া | Disease |
| Plasmodium falciparum | প্লাজমোডিয়াম ফ্যালসিপ্যারাম | Species |
| Tuberculosis | যক্ষ্মা / টিবি | Disease |
| Acid-fast bacillus | অ্যাসিড-ফাস্ট ব্যাসিলাস | AFB detection |
| Anemia | রক্তস্বল্পতা / অ্যানিমিয়া | Condition |
| Red blood cell | লোহিত রক্তকণিকা | Cell type |
| White blood cell | শ্বেত রক্তকণিকা | Cell type |
| Hemoglobin | হিমোগ্লোবিন | Blood component |
| Sensitivity | সংবেদনশীলতা | Accuracy metric |
| Specificity | নির্দিষ্টতা | Accuracy metric |
| Triage | ট্রায়েজ | Priority sorting |
| Urgent | জরুরি | Triage level |
| Normal | স্বাভাবিক | Triage level |
| Refer | রেফার করুন | Recommendation |
| Confidence | আত্মবিশ্বাস | Model certainty |

---

## 8. Changelog

| Date | Change | Author |
|------|--------|--------|
| 2026-07-26 | Initial vault creation | AI |
| 2026-07-29 | Created [[10-features-inventory]] with 151 features across 7 components | AI |
| TBD | Dataset links verified | |
| TBD | Model benchmarks added | |

---

*This vault is the single source of truth for the Rural Diagnostic Assistant project. All decisions, references, and plans are documented here for reproducibility and knowledge continuity.*
