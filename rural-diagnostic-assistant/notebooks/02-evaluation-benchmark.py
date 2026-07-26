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
# # 📊 Comprehensive Evaluation & Benchmarking
# ## Rural Diagnostic & Cellular Analysis Assistant
#
# Evaluates the fine-tuned Gemma 4 model across all 4 disease categories:
# - Malaria (blood smear) — sensitivity, specificity, parasitemia grading
# - Tuberculosis (sputum) — AFB detection, WHO grading
# - Anemia (blood cells) — RBC/WBC/platelet classification
# - Cervical (Pap smear) — Bethesda classification
#
# Also includes: robustness tests, on-device size estimation, report generation validation.

# %%
import os
import sys
import json
import time
import re
import warnings
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

import torch
from torch.utils.data import DataLoader

import transformers
from transformers import (
    GemmaForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    set_seed,
)
from peft import PeftModel

from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, cohen_kappa_score,
    roc_curve, auc,
)

sys.path.insert(0, "..")
from src.evaluation.metrics import DiagnosticMetrics
from src.evaluation.benchmark import PerformanceBenchmark
from src.inference.output_parser import OutputParser

warnings.filterwarnings("ignore")
set_seed(42)

print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")

# %% [markdown]
# ## 1. Configuration

# %%
class EvalConfig:
    model_id = "google/gemma-4-2b-it"
    adapter_path = "/kaggle/working/gemma-diag-lora"
    num_samples_per_task = 100
    max_new_tokens = 512
    temperature = 0.1
    img_size = (448, 448)

cfg = EvalConfig()

# %% [markdown]
# ## 2. Load Fine-Tuned Model

# %%
print("=" * 60)
print("Loading fine-tuned model...")
print("=" * 60)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

base_model = GemmaForConditionalGeneration.from_pretrained(
    cfg.model_id,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

model = PeftModel.from_pretrained(base_model, cfg.adapter_path)
model.eval()

processor = AutoProcessor.from_pretrained(cfg.model_id)
parser = OutputParser()

print("✅ Model loaded and in evaluation mode")

adapter_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"   Adapter params: {adapter_params:,}")

# %% [markdown]
# ## 3. Prompt Templates for All Tasks

# %%
SYSTEM_PROMPTS = {
    "malaria": """You are a hematopathologist analyzing a Giemsa-stained blood smear.
- Detect malaria parasites: ring forms, trophozoites, schizonts, gametocytes
- Classify as: parasitized or uninfected
- Estimate parasitemia percentage if parasitized
Return valid JSON only:
{"specimen_type":"blood_smear","findings":[{"finding":"...","confidence":0.0-1.0}],"diagnostic_impression":"...","triage":"urgent|watch|normal","parasitemia_estimate":"...","disease":"malaria"}""",

    "tb": """You are a microbiologist analyzing a ZN-stained sputum smear.
- Detect Acid-Fast Bacilli (AFB)
- Grade per WHO scale: 0 (none/100 fields), 1+ (1-9/100), 2+ (1-9/10), 3+ (>9/field)
Return valid JSON only:
{"specimen_type":"sputum","findings":[{"finding":"...","confidence":0.0-1.0}],"diagnostic_impression":"...","triage":"urgent|watch|normal","afb_grade":"0|1+|2+|3+","disease":"tb"}""",

    "anemia": """You are a hematologist analyzing a peripheral blood smear.
- Classify RBC morphology: normocytic, microcytic, macrocytic
- Estimate RBC count as: low, normal, high
- Detect: anisocytosis, poikilocytosis, sickle cells, target cells
Return valid JSON only:
{"specimen_type":"blood_smear","findings":[{"finding":"...","confidence":0.0-1.0}],"diagnostic_impression":"...","triage":"urgent|watch|normal","rbc_morphology":"...","rbc_count_estimate":"low|normal|high","disease":"anemia"}""",

    "cervical": """You are a cytologist analyzing a Pap smear.
- Classify per Bethesda: NILM, ASC-US, LSIL, ASC-H, HSIL
- Detect: koilocytes, dysplastic cells, inflammatory changes
Return valid JSON only:
{"specimen_type":"pap_smear","findings":[{"finding":"...","confidence":0.0-1.0}],"diagnostic_impression":"...","triage":"urgent|watch|normal","bethesda_class":"...","disease":"cervical"}""",
}

# %% [markdown]
# ## 4. Load All Datasets

# %%
print("=" * 60)
print("Loading evaluation datasets...")
print("=" * 60)

datasets = {}

# Malaria
try:
    malaria_ds = load_dataset("iarunava/cell-images-for-detecting-malaria", cache_dir="/kaggle/working/data", split="train")
    # Balanced sample: 50 parasitized, 50 uninfected
    parasitized = [i for i, s in enumerate(malaria_ds) if s["label"] == 0][:cfg.num_samples_per_task // 2]
    uninfected = [i for i, s in enumerate(malaria_ds) if s["label"] == 1][:cfg.num_samples_per_task // 2]
    malaria_indices = parasitized + uninfected
    datasets["malaria"] = {"data": malaria_ds, "indices": malaria_indices, "label_fn": lambda s: "parasitized" if s["label"] == 0 else "uninfected"}
    print(f"  ✅ Malaria: {len(malaria_indices)} samples ({len(parasitized)} positive, {len(uninfected)} negative)")
except Exception as e:
    print(f"  ⚠️ Malaria: {e}")

# TB
try:
    tb_ds = load_dataset("alifrahman/tb-sputum-microscopy", cache_dir="/kaggle/working/data", split="train")
    tb_all = min(cfg.num_samples_per_task, len(tb_ds))
    datasets["tb"] = {"data": tb_ds, "indices": list(range(tb_all)), "label_fn": lambda s: "positive" if s.get("label", 0) == 1 else "negative"}
    print(f"  ✅ TB: {tb_all} samples")
except Exception as e:
    print(f"  ⚠️ TB: {e}")

# Anemia (BCCD)
try:
    anemia_ds = load_dataset("keremberke/blood-cell-detection", cache_dir="/kaggle/working/data", split="test")
    anemia_all = min(cfg.num_samples_per_task, len(anemia_ds))
    datasets["anemia"] = {"data": anemia_ds, "indices": list(range(anemia_all)), "label_fn": lambda s: str(s.get("label", "unknown"))}
    print(f"  ✅ Anemia: {anemia_all} samples")
except Exception as e:
    print(f"  ⚠️ Anemia: {e}")

# Cervical
try:
    cervical_ds = load_dataset("CervicalCancerHD/SipakMed", cache_dir="/kaggle/working/data", split="train")
    cervical_all = min(cfg.num_samples_per_task, len(cervical_ds))
    datasets["cervical"] = {"data": cervical_ds, "indices": list(range(cervical_all)), "label_fn": lambda s: str(s.get("label", "unknown"))}
    print(f"  ✅ Cervical: {cervical_all} samples")
except Exception as e:
    print(f"  ⚠️ Cervical: {e}")

# %% [markdown]
# ## 5. Inference Engine

# %%
def run_inference(model, processor, image, prompt, max_new_tokens=512):
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=True,
        )
    raw = processor.decode(outputs[0], skip_special_tokens=True)
    parsed = parser.parse(raw)
    return raw, parsed

def evaluate_task(model, processor, dataset_info, task_name, num_samples=100):
    data = dataset_info["data"]
    indices = dataset_info["indices"][:num_samples]
    label_fn = dataset_info["label_fn"]
    prompt = SYSTEM_PROMPTS[task_name]

    y_true = []
    y_pred = []
    confidences = []
    triage_labels = []
    inference_times = []
    error_count = 0

    for idx in tqdm(indices, desc=f"{task_name}"):
        sample = data[idx]
        image = sample["image"]
        true_label = label_fn(sample)

        start = time.perf_counter()
        raw, parsed = run_inference(model, processor, image, prompt)
        elapsed = time.perf_counter() - start

        inference_times.append(elapsed)
        y_true.append(true_label)

        if parsed:
            impression = parsed.get("diagnostic_impression", "")
            pred_label = "parasitized" if "parasite" in impression.lower() or "positive" in impression.lower() else "negative"
            y_pred.append(pred_label)
            confidences.append(
                max([f.get("confidence", 0.5) for f in parsed.get("findings", [])], default=0.5)
            )
            triage_labels.append(parsed.get("triage", "normal"))
        else:
            y_pred.append("error")
            confidences.append(0)
            triage_labels.append("error")
            error_count += 1

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confidences,
        "triage": triage_labels,
        "times": inference_times,
        "errors": error_count,
    }

# %%
print("\n" + "=" * 60)
print("Running full evaluation...")
print("=" * 60)

all_results = {}
for task_name in ["malaria", "tb", "anemia", "cervical"]:
    if task_name in datasets:
        print(f"\n{'─' * 40}")
        print(f"📋 Evaluating: {task_name.upper()}")
        print(f"{'─' * 40}")
        all_results[task_name] = evaluate_task(
            model, processor, datasets[task_name], task_name,
            num_samples=cfg.num_samples_per_task,
        )

# %% [markdown]
# ## 6. Per-Task Metrics

# %%
def compute_metrics(results, task_name):
    y_true = results["y_true"]
    y_pred = results["y_pred"]

    valid_indices = [i for i, p in enumerate(y_pred) if p != "error"]
    y_true_f = [y_true[i] for i in valid_indices]
    y_pred_f = [y_pred[i] for i in valid_indices]

    if len(set(y_true_f)) < 2:
        return {"error": "Only one class in ground truth"}

    acc = accuracy_score(y_true_f, y_pred_f)
    try:
        sens = recall_score(y_true_f, y_pred_f, pos_label=list(set(y_true_f))[0])
        spec = recall_score(y_true_f, y_pred_f, pos_label=list(set(y_true_f))[1])
    except:
        sens = recall_score(y_true_f, y_pred_f, average="macro")
        spec = 0

    try:
        prec = precision_score(y_true_f, y_pred_f, average="macro")
        f1 = f1_score(y_true_f, y_pred_f, average="macro")
    except:
        prec = 0
        f1 = 0

    cm = confusion_matrix(y_true_f, y_pred_f)

    times = results["times"]
    times_ms = [t * 1000 for t in times]

    return {
        "accuracy": round(acc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "error_rate": round(results["errors"] / len(y_pred), 4),
        "inference_time_mean_ms": round(np.mean(times_ms), 1),
        "inference_time_p95_ms": round(np.percentile(times_ms, 95), 1),
        "inference_time_std_ms": round(np.std(times_ms), 1),
        "total_valid": len(y_true_f),
        "total_errors": results["errors"],
    }

print("\n" + "=" * 60)
print("COMPREHENSIVE METRICS BY TASK")
print("=" * 60)

all_metrics = {}
for task_name, results in all_results.items():
    metrics = compute_metrics(results, task_name)
    all_metrics[task_name] = metrics

    if "error" in metrics:
        print(f"\n❌ {task_name.upper()}: {metrics['error']}")
        continue

    print(f"\n{'─' * 40}")
    print(f"  🏥 {task_name.upper()}")
    print(f"{'─' * 40}")
    print(f"  ✅ Accuracy:          {metrics['accuracy']:.2%}")
    print(f"  🎯 Sensitivity:      {metrics['sensitivity']:.2%}")
    print(f"  🎯 Specificity:      {metrics['specificity']:.2%}")
    print(f"  📊 Precision:        {metrics['precision']:.2%}")
    print(f"  📊 F1 Score:         {metrics['f1_score']:.2%}")
    print(f"  ⏱️  Inference (mean): {metrics['inference_time_mean_ms']:.0f} ms")
    print(f"  ⏱️  Inference (P95):  {metrics['inference_time_p95_ms']:.0f} ms")
    print(f"  ❌ Parse errors:     {metrics['total_errors']}/{metrics['total_valid'] + metrics['total_errors']}")

# Save
with open("/kaggle/working/per_task_metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2)

# %% [markdown]
# ## 7. Sensitivity / Specificity Dashboard

# %%
TARGETS = {
    "malaria": {"sensitivity": 0.92, "specificity": 0.90},
    "tb": {"sensitivity": 0.90, "specificity": 0.85},
    "anemia": {"sensitivity": 0.88, "specificity": 0.88},
    "cervical": {"sensitivity": 0.88, "specificity": 0.85},
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

tasks = list(all_metrics.keys())
sens = [all_metrics[t]["sensitivity"] * 100 for t in tasks if "sensitivity" in all_metrics[t]]
spec = [all_metrics[t]["specificity"] * 100 for t in tasks if "specificity" in all_metrics[t]]
target_sens = [TARGETS.get(t, {}).get("sensitivity", 0.9) * 100 for t in tasks]
target_spec = [TARGETS.get(t, {}).get("specificity", 0.85) * 100 for t in tasks]

x = np.arange(len(tasks))
width = 0.3

axes[0].bar(x - width/2, sens, width, label="Achieved", color="#4CAF50")
axes[0].bar(x + width/2, target_sens, width, label="Target", color="#FF5722", alpha=0.6)
axes[0].set_xticks(x)
axes[0].set_xticklabels(tasks, fontsize=11)
axes[0].set_ylabel("Sensitivity (%)", fontsize=12)
axes[0].set_title("Sensitivity: Achieved vs Target", fontsize=13)
axes[0].legend()
axes[0].axhline(y=92, color="green", linestyle="--", alpha=0.3)
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(x - width/2, spec, width, label="Achieved", color="#2196F3")
axes[1].bar(x + width/2, target_spec, width, label="Target", color="#FF5722", alpha=0.6)
axes[1].set_xticks(x)
axes[1].set_xticklabels(tasks, fontsize=11)
axes[1].set_ylabel("Specificity (%)", fontsize=12)
axes[1].set_title("Specificity: Achieved vs Target", fontsize=13)
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("/kaggle/working/sens_spec_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Confusion Matrices

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
task_list = list(all_metrics.keys())

for idx, task_name in enumerate(task_list):
    row = idx // 2
    col = idx % 2
    cm = np.array(all_metrics[task_name].get("confusion_matrix", [[0]]))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[row, col])
    axes[row, col].set_title(f"{task_name.upper()} — Confusion Matrix")
    axes[row, col].set_xlabel("Predicted")
    axes[row, col].set_ylabel("True")

plt.tight_layout()
plt.savefig("/kaggle/working/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Inference Time Benchmarking

# %%
print("\n" + "=" * 60)
print("INFERENCE TIME BENCHMARK")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

all_times = {}
for task_name, results in all_results.items():
    times_ms = [t * 1000 for t in results["times"]]
    all_times[task_name] = times_ms

# Box plot
bp = axes[0].boxplot(list(all_times.values()), labels=list(all_times.keys()), patch_artist=True)
for patch, color in zip(bp["boxes"], ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
axes[0].set_ylabel("Inference Time (ms)")
axes[0].set_title("Per-Task Inference Time Distribution")
axes[0].axhline(y=15000, color="red", linestyle="--", label="15s threshold")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

# Mean with error bars
means = [np.mean(t) for t in all_times.values()]
stds = [np.std(t) for t in all_times.values()]
axes[1].bar(range(len(tasks)), means, yerr=stds, capsize=5, color=["#e74c3c", "#3498db", "#2ecc71", "#f39c12"], alpha=0.7)
axes[1].set_xticks(range(len(tasks)))
axes[1].set_xticklabels(list(all_times.keys()))
axes[1].set_ylabel("Mean Inference Time (ms)")
axes[1].set_title("Mean Inference Time per Task")
axes[1].axhline(y=15000, color="red", linestyle="--", label="15s threshold")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("/kaggle/working/inference_benchmark.png", dpi=150, bbox_inches="tight")
plt.show()

# Aggregate
all_times_flat = [t * 1000 for r in all_results.values() for t in r["times"]]
print(f"\n  Overall mean:  {np.mean(all_times_flat):.0f} ms")
print(f"  Overall P95:   {np.percentile(all_times_flat, 95):.0f} ms")
print(f"  Overall range: {np.min(all_times_flat):.0f} – {np.max(all_times_flat):.0f} ms")

# %% [markdown]
# ## 10. Robustness Testing

# %%
print("\n" + "=" * 60)
print("ROBUSTNESS TESTS")
print("=" * 60)

robustness_results = {}

if "malaria" in datasets:
    sample = datasets["malaria"]["data"][datasets["malaria"]["indices"][0]]["image"]
    base_prompt = SYSTEM_PROMPTS["malaria"]

    tests = {
        "baseline": lambda img: img,
        "dark": lambda img: Image.fromarray(np.clip(np.array(img) * 0.3, 0, 255).astype(np.uint8)),
        "bright": lambda img: Image.fromarray(np.clip(np.array(img) * 1.8, 0, 255).astype(np.uint8)),
        "low_contrast": lambda img: Image.fromarray(
            np.clip((np.array(img).astype(float) - 128) * 0.5 + 128, 0, 255).astype(np.uint8)
        ),
        "noisy": lambda img: Image.fromarray(
            np.clip(np.array(img).astype(float) + np.random.normal(0, 30, np.array(img).shape), 0, 255).astype(np.uint8)
        ),
    }

    for test_name, transform in tests.items():
        transformed = transform(sample)
        start = time.perf_counter()
        raw, parsed = run_inference(model, processor, transformed, base_prompt)
        elapsed = time.perf_counter() - start
        robustness_results[test_name] = {
            "time_ms": round(elapsed * 1000, 1),
            "has_output": parsed is not None,
            "triage": parsed.get("triage", "N/A") if parsed else "N/A",
        }

    print(f"\n  {'Test':<15} {'Time(ms)':<10} {'Valid JSON':<12} {'Triage'}")
    print(f"  {'─' * 50}")
    for test, res in robustness_results.items():
        print(f"  {test:<15} {res['time_ms']:<10.0f} {'✅' if res['has_output'] else '❌':<12} {res['triage']}")

# %% [markdown]
# ## 11. Model Size & Device Compatibility

# %%
print("\n" + "=" * 60)
print("ON-DEVICE DEPLOYMENT FEASIBILITY")
print("=" * 60)

def estimate_deployment_size(model):
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_bytes = param_size + buffer_size
    return {
        "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "ram_gb": round(total_bytes / 1024**3, 2),
        "disk_mb": round(total_bytes / 1024**2, 1),
        "disk_int8_mb": round(sum(p.numel() for p in model.parameters()) * (1 if p.dtype == torch.uint8 else 2) / 1024**2 for p in model.parameters())
    }

size_info = estimate_deployment_size(model)

print(f"\n  {'Metric':<30} {'Value':<10} {'Target':<10} {'Status'}")
print(f"  {'─' * 60}")

metrics_table = [
    ("Total Parameters", f"{size_info['parameters_m']}M", "2.5B", "✅" if size_info['parameters_m'] < 3000 else "⚠️"),
    ("Estimated RAM", f"{size_info['ram_gb']:.1f}GB", "<2GB", "✅" if size_info['ram_gb'] < 2 else "⚠️"),
]

for metric, value, target, status in metrics_table:
    print(f"  {metric:<30} {value:<10} {target:<10} {status}")

# GPU memory
if torch.cuda.is_available():
    gpu_mem = torch.cuda.memory_allocated() / 1e9
    print(f"  {'GPU Memory (4-bit)':<30} {gpu_mem:.1f}GB{'':<10} {'T4/P100':<10} {'✅' if gpu_mem < 15 else '⚠️'}")

# %% [markdown]
# ## 12. Report Generation Validation

# %%
print("\n" + "=" * 60)
print("REPORT GENERATION TEST")
print("=" * 60)

from src.reporting.generator import ReportGenerator

report_gen = ReportGenerator()
test_diagnosis = {
    "disease": "malaria",
    "findings": [
        {"finding": "Ring forms detected", "confidence": 0.92},
        {"finding": "Increased parasitemia", "confidence": 0.88},
    ],
    "diagnostic_impression": "Positive for Plasmodium falciparum",
    "triage": "urgent",
    "parasitemia_estimate": "2.5%",
}

en_report = report_gen.generate(test_diagnosis, language="en")
bn_report = report_gen.generate(test_diagnosis, language="bn")

print("\n  --- English Report ---")
for line in en_report.strip().split("\n"):
    print(f"  {line}")

print("\n  --- বাংলা রিপোর্ট ---")
for line in bn_report.strip().split("\n"):
    print(f"  {line}")

# %% [markdown]
# ## 13. Overall Summary Dashboard

# %%
print("\n" + "=" * 60)
print("FINAL EVALUATION SUMMARY")
print("=" * 60)

TARGETS_MINI = {
    "malaria": {"sens": 0.92, "spec": 0.90, "time_s": 15},
    "tb": {"sens": 0.90, "spec": 0.85, "time_s": 15},
    "anemia": {"sens": 0.88, "spec": 0.88, "time_s": 15},
    "cervical": {"sens": 0.88, "spec": 0.85, "time_s": 15},
}

print(f"\n  {'Task':<12} {'Accuracy':<10} {'Sensitivity':<13} {'Specificity':<13} {'Time(ms)':<10} {'Size':<8} {'Status'}")
print(f"  {'─' * 80}")

for task_name in tasks:
    m = all_metrics[task_name]
    t = TARGETS_MINI.get(task_name, {})
    sens_ok = m["sensitivity"] >= t.get("sens", 0.85)
    spec_ok = m["specificity"] >= t.get("spec", 0.85)
    time_ok = m["inference_time_mean_ms"] < t.get("time_s", 15) * 1000
    status = "✅" if (sens_ok and spec_ok and time_ok) else "🔄"
    print(f"  {task_name:<12} {m['accuracy']:<10.1%} {m['sensitivity']:<13.1%} {m['specificity']:<13.1%} {m['inference_time_mean_ms']:<10.0f} {'4-bit':<8} {status}")

print(f"\n  {'─' * 80}")
print(f"  Model: Gemma 4 2B + LoRA (r=8)")
print(f"  Quantization: 4-bit NF4")
print(f"  Evaluation date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# %% [markdown]
# ## 14. Export Final Results

# %%
print("\n" + "=" * 60)
print("Exporting evaluation artifacts...")
print("=" * 60)

import shutil

export_dir = Path("/kaggle/working/eval_submission")
export_dir.mkdir(exist_ok=True)

with open(export_dir / "per_task_metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2)

with open(export_dir / "robustness_results.json", "w") as f:
    json.dump(robustness_results, f, indent=2)

with open(export_dir / "deployment_info.json", "w") as f:
    json.dump(size_info, f, indent=2)

shutil.copy("/kaggle/working/sens_spec_dashboard.png", export_dir / "sens_spec_dashboard.png")
shutil.copy("/kaggle/working/confusion_matrices.png", export_dir / "confusion_matrices.png")
shutil.copy("/kaggle/working/inference_benchmark.png", export_dir / "inference_benchmark.png")

shutil.make_archive(str(export_dir.parent / "eval_submission"), "zip", export_dir)
print(f"  ✅ Exported to {export_dir}")
print(f"  ✅ Eval zip created: {Path(str(export_dir.parent) + '.zip').stat().st_size / 1024:.0f} KB")

# %% [markdown]
# ---
# ## Summary
#
# | Task | Sensitivity | Specificity | Accuracy | Mean Time | Status |
# |------|------------|-------------|----------|-----------|--------|
# {task_summary}
#
# **On-device feasibility:** {size_info['ram_gb']}GB RAM estimated → { '✅ Fits' if size_info['ram_gb'] < 2 else '⚠️ Needs optimization' }
#
# **Next Steps:**
# 1. Iterate LoRA training with more epochs / higher rank
# 2. Add structured JSON output validation
# 3. Test on Kaggle T4/P100 GPU
# 4. Build Streamlit app for demo
# 5. Record demo video
