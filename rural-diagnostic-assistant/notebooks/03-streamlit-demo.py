# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 🌐 Rural Diagnostic Assistant — Streamlit Demo
#
# Run this notebook to start a Streamlit-based diagnostic assistant.
# On Kaggle, use Kaggle Notebook API or run locally with:
#
# ```
# streamlit run src/app/streamlit_app.py
# ```
#
# This notebook serves as a **demonstration script** that exercises all components.

# %%
import os
import sys
import json
import time
import warnings
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import io
import base64

import cv2
import torch
from transformers import (
    GemmaForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    set_seed,
)
from peft import PeftModel

sys.path.insert(0, "..")
from src.inference.engine import DiagnosticEngine
from src.inference.output_parser import OutputParser
from src.reporting.generator import ReportGenerator
from src.preprocessing.normalize import Preprocessor
from src.evaluation.metrics import DiagnosticMetrics

warnings.filterwarnings("ignore")
set_seed(42)

print("✅ All modules imported")

# %% [markdown]
# ## 1. Initialize Engine

# %%
print("=" * 60)
print("Initializing diagnostic engine...")
print("=" * 60)

engine = DiagnosticEngine()
engine.load()

print("Engine ready")

# %% [markdown]
# ## 2. Test with Sample Images

# %%
print("\n" + "=" * 60)
print("Testing with sample images...")
print("=" * 60)

# Create test images (synthetic, since we may not have real ones loaded)
def create_synthetic_smear(disease="malaria", positive=True):
    img = np.ones((448, 448, 3), dtype=np.uint8) * 220
    if positive:
        if disease == "malaria":
            for _ in range(30):
                cx, cy = np.random.randint(50, 398, 2)
                cv2.circle(img, (cx, cy), np.random.randint(3, 7), (180, 100, 120), -1)
                cv2.circle(img, (cx+1, cy+1), np.random.randint(1, 3), (60, 30, 80), -1)
        elif disease == "tb":
            for _ in range(15):
                cx, cy = np.random.randint(50, 398, 2)
                cv2.circle(img, (cx, cy), np.random.randint(2, 4), (200, 50, 50), -1)
    return Image.fromarray(img)

test_cases = [
    ("malaria", True),
    ("malaria", False),
    ("tb", True),
    ("anemia", True),
]

for disease, positive in test_cases:
    img = create_synthetic_smear(disease, positive)
    result = engine.analyze(img, specimen_type=disease)
    status = "✅" if result and result.get("parsed") else "❌"
    triage = result.get("parsed", {}).get("triage", "N/A") if result else "N/A"
    print(f"  {status} {disease:<10} positive={positive:<5} → triage: {triage}")

# %% [markdown]
# ## 3. Generate Report

# %%
print("\n" + "=" * 60)
print("Generating diagnostic reports...")
print("=" * 60)

img = create_synthetic_smear("malaria", True)
result = engine.analyze(img, specimen_type="malaria")

if result and result.get("parsed"):
    report_gen = ReportGenerator()
    en_report = report_gen.generate(result["parsed"], language="en")
    bn_report = report_gen.generate(result["parsed"], language="bn")

    print("\n  --- English ---")
    print(en_report)
    print("\n  --- বাংলা ---")
    print(bn_report)
else:
    print("  ❌ Could not generate report — inference failed")

# %% [markdown]
# ## 4. Performance Check

# %%
print("\n" + "=" * 60)
print("Performance check...")
print("=" * 60)

img = create_synthetic_smear("malaria", True)
times = []

for _ in range(5):
    start = time.perf_counter()
    engine.analyze(img, specimen_type="malaria")
    elapsed = time.perf_counter() - start
    times.append(elapsed * 1000)

print(f"  Mean: {np.mean(times):.0f} ms")
print(f"  P95:  {np.percentile(times, 95):.0f} ms")
print(f"  Range: {np.min(times):.0f} – {np.max(times):.0f} ms")
print(f"  ✅ {'Pass' if np.mean(times) < 15000 else '⚠️ Needs optimization'}")

if torch.cuda.is_available():
    mem = torch.cuda.memory_allocated() / 1e9
    print(f"  GPU memory: {mem:.2f} GB / 16 GB")
    print(f"  {'✅' if mem < 15 else '⚠️'} {'Within T4 limits' if mem < 15 else 'Near limit'}")

# %% [markdown]
# ## 5. UI Mockup

# %%
print("\n" + "=" * 60)
print("Streamlit UI will show:")
print("=" * 60)

# Simulate what the Streamlit app renders
ui_html = f"""
<style>
body {{ font-family: sans-serif; background: #f0f4f8; }}
.card {{ background: white; border-radius: 12px; padding: 20px; margin: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
.header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 12px; }}
.badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: bold; }}
.urgent {{ background: #ff4757; color: white; }}
.watch {{ background: #ffa502; color: white; }}
.normal {{ background: #2ed573; color: white; }}
</style>
<div class="header">
<h1>🏥 গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট</h1>
<p>Rural Diagnostic & Cellular Analysis Assistant</p>
</div>
<div class="card">
<h3>📋 Latest Scan Result</h3>
<p><strong>Disease:</strong> Malaria</p>
<p><strong>Finding:</strong> Ring forms detected</p>
<p><strong>Triage:</strong> <span class="badge urgent">🚨 URGENT</span></p>
<p><strong>Confidence:</strong> 92.3%</p>
</div>
"""

# Display as plain text (since we can't render HTML in terminal)
print("""
┌────────────────────────────────────────────────────────┐
│  🏥 গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট              │
│  Rural Diagnostic & Cellular Analysis Assistant        │
├────────────────────────────────────────────────────────┤
│                                                        │
│  📋 LATEST SCAN RESULT                                 │
│  ─────────────────────                                 │
│  Disease:    Malaria                                   │
│  Finding:    Ring forms detected                       │
│  Triage:     🚨 URGENT                                │
│  Confidence: 92.3%                                     │
│                                                        │
└────────────────────────────────────────────────────────┘
""")

print("""
✅ Demo notebook complete.
Run the Streamlit app for full UI:
  streamlit run src/app/streamlit_app.py
""")
