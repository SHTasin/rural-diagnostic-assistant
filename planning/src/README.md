# Source Code — Rural Diagnostic Assistant

> **Purpose:** Modular Python package for Gemma-powered microscopy diagnostics  
> **See Planning:** [[02-solution-architecture]], [[03-implementation-plan]], [[04-datasets-and-models]]

---

## Module Structure

```
src/
├── README.md
├── requirements.txt
├── config.py                  # Configuration & paths
├── main.py                    # Entry point (Streamlit/CLI)
├── capture/                   # Image capture module
│   └── camera.py
├── preprocessing/             # Image preprocessing pipeline
│   ├── normalize.py           # Color & stain normalization
│   └── augment.py             # Augmentation pipeline
├── inference/                 # Gemma inference engine
│   ├── engine.py              # Core inference orchestrator
│   ├── gemma_loader.py        # Model loading & quantization
│   ├── prompt_builder.py      # Prompt template construction
│   └── output_parser.py       # JSON parsing & validation
├── reporting/                 # Report generation
│   ├── generator.py           # Bangla report builder
│   ├── templates.py           # Report templates
│   └── glossary.py            # Bangla medical term mapping
├── storage/                   # Data persistence
│   └── database.py            # SQLite operations
├── app/                       # Application UI
│   ├── streamlit_app.py       # Web UI (Streamlit)
│   └── mobile/                # Flutter app (separate repo)
├── training/                  # Fine-tuning
│   ├── train_lora.py          # LoRA fine-tuning script
│   └── dataset.py             # Dataset preparation
├── evaluation/                # Validation & metrics
│   ├── metrics.py             # Accuracy, sensitivity, specificity
│   └── benchmark.py           # Performance benchmarks
└── utils/                     # Utilities
    └── helpers.py             # Common helper functions
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Quick Start

```python
from src.inference.engine import DiagnosticEngine
from PIL import Image

engine = DiagnosticEngine(model_path="models/gemma_diag_quant.onnx")
image = Image.open("sample_microscopy.jpg")
result = engine.analyze(image)
print(result["report_bn"])  # Bangla report
```

---

*See full implementation in individual module files.*
