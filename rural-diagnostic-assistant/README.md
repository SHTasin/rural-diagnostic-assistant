# 🏥 Rural Diagnostic Assistant

**AI-powered microscopy diagnostics for rural Bangladesh — running fully offline on-device using Google Gemma 4.**

---

## The Problem

Bangladesh faces a severe shortage of diagnostic specialists:

- **0.6 physicians per 1,000 people** in rural areas (vs. 8.2 in urban)
- **10× fewer pathologists** than needed
- Diseases like **malaria, tuberculosis, anemia, and cervical cancer** are detectable through light microscopy — but go undiagnosed without trained experts

## The Solution

An **on-device application** combining a smartphone camera + standard light microscope with **Google Gemma 4 (2B)** — fine-tuned via LoRA and 4-bit quantized — to analyze microscopy images and generate structured diagnostic reports in **Bangla (Bengali)** with triage recommendations.

**Fully offline.** No cloud dependency. No patient data leaves the device.

---

## Target Diseases

| Disease | Specimen | Detection |
|---------|----------|-----------|
| **Malaria** | Blood smear | Species ID, parasitemia estimation |
| **Tuberculosis** | Sputum | AFB detection, WHO grading |
| **Anemia** | Blood smear | RBC morphology (normocytic/microcytic/macrocytic) |
| **Cervical Cancer** | Pap smear | Bethesda system classification |

## Performance Targets

| Metric | Target |
|--------|--------|
| Malaria sensitivity | >92% |
| TB sensitivity | >90% |
| Anemia accuracy | >95% |
| Cervical accuracy | >88% |
| Inference time | <15s per image |

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Model** | Google Gemma 4 2B IT (Gemma 2 2B fallback) |
| **Fine-tuning** | LoRA (r=8, α=32), PEFT, Hugging Face Trainer |
| **Quantization** | 4-bit NF4 (bitsandbytes), target INT8 for edge |
| **Image Processing** | OpenCV, Albumentations, CLAHE normalization |
| **App** | Streamlit (Bangla UI), SQLite |
| **Evaluation** | scikit-learn, SciPy, pandas |
| **Platform** | Python 3.13, PyTorch 2.4+, Kaggle T4 GPU |

---

## Project Structure

```
rural-diagnostic-assistant/
├── src/
│   ├── config.py                  # Central configuration
│   ├── preprocessing/
│   │   ├── normalize.py           # CLAHE normalization, quality checks
│   │   └── augment.py             # Albumentations augmentations
│   ├── training/
│   │   ├── dataset.py             # Multi-dataset loader (4 diseases)
│   │   └── train_lora.py          # LoRA fine-tuning pipeline
│   ├── inference/
│   │   ├── gemma_loader.py        # 4-bit quantized model loader
│   │   ├── prompt_builder.py      # 4 disease-specific clinical prompts
│   │   ├── output_parser.py       # JSON extraction + validation
│   │   └── engine.py              # DiagnosticEngine orchestrator
│   ├── evaluation/
│   │   ├── metrics.py             # Sensitivity, specificity, etc.
│   │   └── benchmark.py           # Inference time, memory benchmarks
│   ├── reporting/
│   │   ├── generator.py           # Bangla/English report generation
│   │   ├── templates.py           # Report templates
│   │   └── glossary.py            # Medical term translations
│   ├── storage/
│   │   └── database.py            # SQLite patient/scan storage
│   └── app/
│       └── streamlit_app.py       # Bangla-language Streamlit UI
├── notebooks/
│   ├── 01-training-pipeline.py    # End-to-end training
│   ├── 02-evaluation-benchmark.py # Full evaluation suite
│   └── 03-streamlit-demo.py       # Streamlit demo test
├── requirements.txt
├── TEAM_TASKS.md
└── README.md
```

---

## Getting Started

```bash
pip install -r requirements.txt
streamlit run src/app/streamlit_app.py
```

---

## Architecture

1. **Upload** — User captures a microscopy image via smartphone + microscope
2. **Preprocess** — CLAHE normalization, quality check, resize to 448×448
3. **Infer** — Gemma 4 2B (4-bit quantized) analyzes the image
4. **Parse** — Structured JSON extracted from model output
5. **Report** — Bangla-language diagnostic report with triage (URGENT / WATCH / NORMAL)
6. **Store** — Saved to local SQLite database

---

## Built For

**[Build With Gemma @Bangladesh](https://www.kaggle.com/competitions/build-with-gemma-bangladesh)** — Kaggle hackathon, GenAI for Good track.
