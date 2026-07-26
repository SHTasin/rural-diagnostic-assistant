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
# # 🏥 Rural Diagnostic & Cellular Analysis Assistant
# ## Gemma 4-powered microscopy diagnostics for rural Bangladesh
#
# **Track:** GenAI for Good — Build With Gemma @Bangladesh
# **Team:** [Your Team Name]
#
# ### Pipeline Overview
# 1. Install dependencies
# 2. Load & preprocess microscopy datasets (Malaria, TB, Blood Cells, Pap Smear)
# 3. Load Gemma 4 2B with 4-bit quantization
# 4. Zero-shot baseline evaluation
# 5. LoRA fine-tuning on microscopy data
# 6. Full evaluation with sensitivity/specificity analysis
# 7. Model export

# %%
import os
import sys
import json
import time
import hashlib
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import transformers
from transformers import (
    GemmaForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    set_seed,
)

from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
import albumentations as A
import cv2
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
)

warnings.filterwarnings("ignore")
set_seed(42)

print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# %% [markdown]
# ## 1. Configuration

# %%
class Config:
    # Model
    model_id = "google/gemma-4-2b-it"
    lora_r = 8
    lora_alpha = 32
    lora_dropout = 0.1
    lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
    max_seq_length = 2048
    max_new_tokens = 512

    # Training
    batch_size = 4
    grad_accum_steps = 4
    learning_rate = 2e-4
    num_epochs = 3
    warmup_steps = 100
    output_dir = "/kaggle/working/gemma-diag-lora"

    # Image
    img_size = (448, 448)
    patch_size = 224
    clahe_clip = 3.0

    # Target metrics
    target_malaria_sens = 0.92
    target_tb_sens = 0.90
    target_anemia_acc = 0.95

cfg = Config()

# %% [markdown]
# ## 2. Load Datasets

# %%
print("=" * 60)
print("Loading datasets...")
print("=" * 60)

datasets_info = {}

# --- NIH Malaria ---
print("\n[1/4] NIH Malaria Cell Images...")
try:
    malaria_ds = load_dataset("iarunava/cell-images-for-detecting-malaria", cache_dir="/kaggle/working/data")
    datasets_info["malaria"] = {
        "samples": len(malaria_ds["train"]),
        "classes": malaria_ds["train"].features["label"].names if "label" in malaria_ds["train"].features else ["parasitized", "uninfected"],
    }
    print(f"  ✅ Loaded {datasets_info['malaria']['samples']} images")
    print(f"  Classes: {datasets_info['malaria']['classes']}")
except Exception as e:
    print(f"  ⚠️ Could not load: {e}")

# --- BCCD Blood Cells ---
print("\n[2/4] BCCD Blood Cell Detection...")
try:
    bccd_ds = load_dataset("keremberke/blood-cell-detection", cache_dir="/kaggle/working/data")
    datasets_info["bccd"] = {
        "train": len(bccd_ds["train"]),
        "val": len(bccd_ds["val"]),
        "test": len(bccd_ds["test"]),
    }
    print(f"  ✅ Loaded train={datasets_info['bccd']['train']}, val={datasets_info['bccd']['val']}, test={datasets_info['bccd']['test']}")
except Exception as e:
    print(f"  ⚠️ Could not load: {e}")

# --- TB Sputum ---
print("\n[3/4] TB Sputum Microscopy...")
try:
    tb_ds = load_dataset("alifrahman/tb-sputum-microscopy", cache_dir="/kaggle/working/data")
    datasets_info["tb"] = {"samples": len(tb_ds["train"]) if "train" in tb_ds else 0}
    print(f"  ✅ Loaded {datasets_info['tb']['samples']} images")
except Exception as e:
    print(f"  ⚠️ Could not load: {e}")

# --- Pap Smear ---
print("\n[4/4] Pap Smear Cytology...")
try:
    pap_ds = load_dataset("CervicalCancerHD/SipakMed", cache_dir="/kaggle/working/data")
    datasets_info["pap"] = {"samples": len(pap_ds["train"]) if "train" in pap_ds else 0}
    print(f"  ✅ Loaded {datasets_info['pap']['samples']} images")
except Exception as e:
    print(f"  ⚠️ Could not load: {e}")

print(f"\n📊 Total datasets loaded: {len(datasets_info)}")
for name, info in datasets_info.items():
    print(f"   {name}: {info}")

# %% [markdown]
# ## 3. Preprocessing Pipeline

# %%
class MicroscopyPreprocessor:
    def __init__(self, target_size=(448, 448)):
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def process(self, image):
        if isinstance(image, Image.Image):
            img = np.array(image.convert("RGB"))
        else:
            img = image
        img = self._resize(img)
        img = self._stain_normalize(img)
        return img

    def _resize(self, img):
        return cv2.resize(img, self.target_size, interpolation=cv2.INTER_LANCZOS4)

    def _stain_normalize(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)

    def quality_check(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if np.mean(gray) < 30:
            return False, "too_dark"
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 100:
            return False, "out_of_focus"
        return True, "ok"

preprocessor = MicroscopyPreprocessor()

# Visualize preprocessing
if "malaria" in datasets_info:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i in range(4):
        sample = malaria_ds["train"][i]
        img = sample["image"]
        label = sample["label"]
        label_name = datasets_info["malaria"]["classes"][label] if label < len(datasets_info["malaria"]["classes"]) else str(label)

        axes[0, i].imshow(img)
        axes[0, i].set_title(f"Original: {label_name}")
        axes[0, i].axis("off")

        processed = preprocessor.process(img)
        axes[1, i].imshow(processed)
        axes[1, i].set_title("Preprocessed")
        axes[1, i].axis("off")

    plt.suptitle("Microscopy Image Preprocessing Pipeline", fontsize=14)
    plt.tight_layout()
    plt.savefig("/kaggle/working/preprocessing_samples.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 4. Load Gemma 4 2B

# %%
print("=" * 60)
print("Loading Gemma 4 2B with 4-bit quantization...")
print("=" * 60)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

model = GemmaForConditionalGeneration.from_pretrained(
    cfg.model_id,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    use_cache=True,
)
processor = AutoProcessor.from_pretrained(cfg.model_id)
processor.tokenizer.padding_side = "left"

total_params = sum(p.numel() for p in model.parameters())
print(f"✅ Model loaded: {total_params:,} total parameters")

model_info = {
    "device": str(model.device),
    "dtype": str(model.dtype),
    "total_params": total_params,
}

if torch.cuda.is_available():
    model_info["cuda_memory_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"   CUDA memory: {model_info['cuda_memory_allocated_gb']:.2f} GB")

# %% [markdown]
# ## 5. Zero-Shot Baseline Evaluation

# %%
SYSTEM_PROMPTS = {
    "malaria": """You are a hematopathologist. Analyze this Giemsa-stained blood smear.
Detect malaria parasites: ring forms, trophozoites, schizonts, gametocytes.
Classify as: parasitized or uninfected.
Return valid JSON: {"specimen_type":"blood_smear","findings":[{"finding":"...","confidence":0.0-1.0}],"diagnostic_impression":"...","triage":"urgent|watch|normal","parasitemia_estimate":"..."}""",

    "tb": """You are a microbiologist. Analyze this ZN-stained sputum smear.
Detect Acid-Fast Bacilli. Grade per WHO: 0, 1+, 2+, 3+.
Return valid JSON: {"specimen_type":"sputum","findings":[{"finding":"...","confidence":0.0-1.0}],"diagnostic_impression":"...","triage":"urgent|watch|normal","afb_grade":"0|1+|2+|3+"}""",
}

def run_zeroshot_inference(model, processor, image, prompt):
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=0.1,
            do_sample=True,
        )
    return processor.decode(outputs[0], skip_special_tokens=True)

print("\n" + "=" * 60)
print("Zero-shot baseline evaluation...")
print("=" * 60)

zeroshot_results = {}

if "malaria" in datasets_info:
    test_samples = min(50, len(malaria_ds["train"]))
    correct = 0
    total = 0

    for i in tqdm(range(test_samples), desc="Malaria zero-shot"):
        sample = malaria_ds["train"][i]
        raw_out = run_zeroshot_inference(model, processor, sample["image"], SYSTEM_PROMPTS["malaria"])
        # Simple heuristic: check if output contains key diagnostic words
        true_label = "parasitized" if sample["label"] == 0 else "uninfected"
        has_parasite = any(kw in raw_out.lower() for kw in ["parasite", "plasmodium", "trophozoite", "schizont", "ring form"])
        predicted = "parasitized" if has_parasite else "uninfected"
        correct += (predicted == true_label)
        total += 1

    zeroshot_results["malaria"] = {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
    }
    print(f"  Malaria zero-shot: {correct}/{total} = {correct/total:.2%}")

if "tb" in datasets_info:
    test_samples = min(50, len(tb_ds["train"]))
    correct = 0
    total = 0

    for i in tqdm(range(test_samples), desc="TB zero-shot"):
        sample = tb_ds["train"][i]
        raw_out = run_zeroshot_inference(model, processor, sample["image"], SYSTEM_PROMPTS["tb"])
        true_label = str(sample.get("label", "0"))
        has_afb = any(kw in raw_out.lower() for kw in ["afb", "acid-fast", "bacilli", "tb", "tuberculosis"])
        predicted = "1" if has_afb else "0"
        correct += (predicted == true_label)
        total += 1

    zeroshot_results["tb"] = {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
    }
    print(f"  TB zero-shot: {correct}/{total} = {correct/total:.2%}")

# Save zero-shot results
with open("/kaggle/working/zeroshot_results.json", "w") as f:
    json.dump(zeroshot_results, f, indent=2)

# %% [markdown]
# ## 6. Prepare Data for LoRA Fine-Tuning

# %%
def format_microscopy_prompt(specimen_type, label):
    type_map = {
        "malaria": ("blood_smear", "malaria"),
        "bccd": ("blood_smear", "anemia"),
        "tb": ("sputum", "tb"),
        "pap": ("pap_smear", "cervical"),
    }
    spec, task = type_map.get(specimen_type, ("blood_smear", "malaria"))
    return f"Analyze this {spec} for {task} screening.\nDiagnosis: {label}"

def prepare_dataset(hf_dataset, specimen_type, label_key="label", max_samples=5000):
    formatted = {"text": []}
    for i, example in enumerate(hf_dataset):
        if i >= max_samples:
            break
        label = example.get(label_key, "unknown")
        formatted["text"].append(format_microscopy_prompt(specimen_type, label))
    return Dataset.from_dict(formatted)

print("\n" + "=" * 60)
print("Preparing training data...")
print("=" * 60)

train_datasets = []

if "malaria" in datasets_info:
    ds = prepare_dataset(malaria_ds["train"], "malaria", max_samples=3000)
    train_datasets.append(ds)
    print(f"  Malaria: {len(ds)} samples")

if "bccd" in datasets_info:
    ds = prepare_dataset(bccd_ds["train"], "bccd", max_samples=2000)
    train_datasets.append(ds)
    print(f"  BCCD: {len(ds)} samples")

full_train_dataset = concatenate_datasets(train_datasets)
print(f"\n📊 Total training samples: {len(full_train_dataset)}")

# %% [markdown]
# ## 7. LoRA Fine-Tuning

# %%
print("\n" + "=" * 60)
print("Applying LoRA configuration...")
print("=" * 60)

lora_config = LoraConfig(
    r=cfg.lora_r,
    lora_alpha=cfg.lora_alpha,
    target_modules=cfg.lora_target_modules,
    lora_dropout=cfg.lora_dropout,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"  Trainable params: {trainable:,} ({100 * trainable / total:.2f}%)")

# Tokenize
def tokenize_fn(examples):
    return processor(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=cfg.max_seq_length,
        return_tensors="pt",
    )

tokenized_dataset = full_train_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

# Split
split = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
train_data = split["train"]
eval_data = split["test"]
print(f"  Train: {len(train_data)}, Eval: {len(eval_data)}")

# %%
print("\n" + "=" * 60)
print("Starting LoRA fine-tuning...")
print(f"  Epochs: {cfg.num_epochs}")
print(f"  Batch size: {cfg.batch_size}")
print(f"  Learning rate: {cfg.learning_rate}")
print("=" * 60)

training_args = TrainingArguments(
    output_dir=cfg.output_dir,
    per_device_train_batch_size=cfg.batch_size,
    per_device_eval_batch_size=cfg.batch_size,
    gradient_accumulation_steps=cfg.grad_accum_steps,
    learning_rate=cfg.learning_rate,
    num_train_epochs=cfg.num_epochs,
    warmup_steps=cfg.warmup_steps,
    optim="adamw_8bit",
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="none",
    remove_unused_columns=False,
    ddp_find_unused_parameters=False,
)

data_collator = DataCollatorForSeq2Seq(tokenizer=processor, padding=True)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    data_collator=data_collator,
    tokenizer=processor,
)

trainer.train()

# Save
trainer.save_model()
processor.save_pretrained(cfg.output_dir)
print(f"\n✅ Model saved to {cfg.output_dir}")

# %%
# Training loss plot
if trainer.state.log_history:
    log_history = trainer.state.log_history
    losses = [x["loss"] for x in log_history if "loss" in x]
    eval_losses = [x["eval_loss"] for x in log_history if "eval_loss" in x]

    fig, ax = plt.subplots(figsize=(10, 5))
    if losses:
        ax.plot(losses, label="Training Loss", marker="o")
    if eval_losses:
        eval_steps = list(range(0, len(losses), max(1, len(losses) // len(eval_losses))))[:len(eval_losses)]
        ax.plot(eval_steps, eval_losses, label="Eval Loss", marker="s")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Progress")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig("/kaggle/working/training_loss.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 8. Post-Training Evaluation

# %%
print("\n" + "=" * 60)
print("Post-training evaluation...")
print("=" * 60)

def evaluate_on_dataset(model, processor, dataset, prompt_template, label_fn, num_samples=100):
    correct = 0
    total = 0
    results = []

    for i in tqdm(range(min(num_samples, len(dataset))), desc="Evaluating"):
        sample = dataset[i]
        raw_out = run_zeroshot_inference(model, processor, sample["image"], prompt_template)
        true_label = label_fn(sample)
        predicted_label = "parasitized" if any(kw in raw_out.lower() for kw in ["parasite", "plasmodium"]) else "uninfected"
        is_correct = (predicted_label == true_label)
        correct += int(is_correct)
        total += 1
        results.append({
            "true": true_label,
            "predicted": predicted_label,
            "correct": is_correct,
        })

    return {"accuracy": correct / total, "correct": correct, "total": total, "results": results}

eval_results = {}

if "malaria" in datasets_info:
    result = evaluate_on_dataset(
        model, processor, malaria_ds["train"],
        SYSTEM_PROMPTS["malaria"],
        lambda s: "parasitized" if s["label"] == 0 else "uninfected",
        num_samples=100,
    )
    eval_results["malaria"] = result
    print(f"\n  🩸 Malaria: {result['correct']}/{result['total']} = {result['accuracy']:.2%}")

# Save evaluation
with open("/kaggle/working/eval_results.json", "w") as f:
    json.dump(eval_results, f, indent=2)

# %% [markdown]
# ## 9. Sensitivity & Specificity Analysis

# %%
def calc_sensitivity_specificity(results):
    y_true = [r["true"] for r in results]
    y_pred = [r["predicted"] for r in results]

    if len(set(y_true)) < 2:
        return {"sensitivity": 0, "specificity": 0, "note": "Only one class present"}

    cm = confusion_matrix(y_true, y_pred, labels=list(set(y_true)))
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        return {
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "ppv": round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0,
            "npv": round(tn / (tn + fn), 4) if (tn + fn) > 0 else 0,
            "confusion_matrix": cm.tolist(),
        }
    return {"sensitivity": 0, "specificity": 0}

if "malaria" in eval_results:
    metrics = calc_sensitivity_specificity(eval_results["malaria"]["results"])
    print("\n📊 Sensitivity & Specificity:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Benchmark vs targets
    print(f"\n🎯 Target malaria sensitivity: {cfg.target_malaria_sens:.0%}")
    print(f"   Achieved: {metrics.get('sensitivity', 0):.2%}")
    print(f"   {'✅ PASS' if metrics.get('sensitivity', 0) >= cfg.target_malaria_sens else '❌ NEEDS IMPROVEMENT'}")

# %% [markdown]
# ## 10. Inference Time Benchmark

# %%
print("\n" + "=" * 60)
print("Inference time benchmark...")
print("=" * 60)

if "malaria" in datasets_info:
    sample_image = malaria_ds["train"][0]["image"]
    times = []
    num_runs = 5

    for _ in range(num_runs):
        start = time.perf_counter()
        _ = run_zeroshot_inference(model, processor, sample_image, SYSTEM_PROMPTS["malaria"])
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

    print(f"  Mean: {np.mean(times):.1f} ms")
    print(f"  Std:  {np.std(times):.1f} ms")
    print(f"  Min:  {np.min(times):.1f} ms")
    print(f"  Max:  {np.max(times):.1f} ms")
    print(f"  🎯 Target: <{cfg.target_tb_sens * 1000 + 5000:.0f} ms (15s)")
    print(f"  {'✅ PASS' if np.mean(times) < 15000 else '⚠️ Needs optimization'}")

# %% [markdown]
# ## 11. Model Summary & Export

# %%
print("\n" + "=" * 60)
print("Model Summary")
print("=" * 60)

model_size = sum(p.numel() * p.element_size() for p in model.parameters())
buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
total_mb = (model_size + buffer_size) / 1024**2

summary = {
    "model": cfg.model_id,
    "total_params": total_params,
    "trainable_params": trainable,
    "trainable_pct": round(100 * trainable / total, 2),
    "model_size_mb": round(total_mb, 2),
    "quantization": "4-bit NF4",
    "lora_r": cfg.lora_r,
    "lora_alpha": cfg.lora_alpha,
    "training_samples": len(full_train_dataset),
    "zeroshot_results": zeroshot_results,
    "eval_results": {k: {"accuracy": v["accuracy"], "correct": v["correct"], "total": v["total"]}
                     for k, v in eval_results.items()},
}

with open("/kaggle/working/model_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))

# %% [markdown]
# ## 12. Results Visualization

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Zero-shot results
if zeroshot_results:
    datasets_list = list(zeroshot_results.keys())
    accs = [zeroshot_results[d]["accuracy"] * 100 for d in datasets_list]
    colors = ["#4CAF50" if a >= 50 else "#FF9800" for a in accs]
    axes[0, 0].bar(datasets_list, accs, color=colors)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].set_title("Zero-Shot Baseline")
    axes[0, 0].axhline(y=50, color="gray", linestyle="--", alpha=0.5)
    for i, v in enumerate(accs):
        axes[0, 0].text(i, v + 1, f"{v:.1f}%", ha="center")

# Post-training results
if eval_results:
    datasets_list = list(eval_results.keys())
    accs = [eval_results[d]["accuracy"] * 100 for d in datasets_list]
    axes[0, 1].bar(datasets_list, accs, color="#2196F3")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].set_title("Post-LoRA Fine-Tuning")
    for i, v in enumerate(accs):
        axes[0, 1].text(i, v + 1, f"{v:.1f}%", ha="center")

# Target comparison
tasks = ["Malaria\nSensitivity", "TB\nSensitivity", "Anemia\nAccuracy"]
targets = [cfg.target_malaria_sens * 100, cfg.target_tb_sens * 100, cfg.target_anemia_acc * 100]
current_vals = [metrics.get("sensitivity", 0) * 100 if "malaria" in eval_results else 0,
                0,  # TB placeholder
                0]  # Anemia placeholder

x = np.arange(len(tasks))
width = 0.35
axes[0, 2].bar(x - width/2, targets, width, label="Target", color="#FF5722", alpha=0.7)
axes[0, 2].bar(x + width/2, current_vals, width, label="Current", color="#4CAF50")
axes[0, 2].set_xticks(x)
axes[0, 2].set_xticklabels(tasks)
axes[0, 2].set_ylabel("Score (%)")
axes[0, 2].set_title("Target vs Achieved")
axes[0, 2].legend()

# Inference time
if times:
    axes[1, 0].boxplot(times)
    axes[1, 0].set_ylabel("Inference Time (ms)")
    axes[1, 0].set_title("Inference Time Distribution")
    axes[1, 0].axhline(y=15000, color="red", linestyle="--", label="15s target")
    axes[1, 0].legend()

# Memory usage
if torch.cuda.is_available():
    mem_alloc = torch.cuda.memory_allocated() / 1e9
    axes[1, 1].bar(["Allocated"], [mem_alloc], color="#9C27B0")
    axes[1, 1].set_ylabel("GB")
    axes[1, 1].set_title("GPU Memory Usage")
    axes[1, 1].axhline(y=16, color="red", linestyle="--", label="T4 16GB limit")
    axes[1, 1].legend()

# Model size
axes[1, 2].bar(["Model Size"], [total_mb], color="#E91E63")
axes[1, 2].set_ylabel("MB")
axes[1, 2].set_title("Model Size (Disk)")
axes[1, 2].axhline(y=2000, color="red", linestyle="--", label="2GB target")
axes[1, 2].legend()

plt.tight_layout()
plt.savefig("/kaggle/working/results_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 13. Export Submission Artifacts

# %%
print("\n" + "=" * 60)
print("Exporting submission artifacts...")
print("=" * 60)

import shutil
from pathlib import Path

export_dir = Path("/kaggle/working/submission")
export_dir.mkdir(exist_ok=True)

# Trained adapter
if (Path(cfg.output_dir) / "adapter_model.safetensors").exists():
    shutil.copytree(cfg.output_dir, export_dir / "lora_adapter", dirs_exist_ok=True)
    print(f"  ✅ LoRA adapter saved ({Path(cfg.output_dir) / 'adapter_model.safetensors'})")

# Results
shutil.copy("/kaggle/working/model_summary.json", export_dir / "model_summary.json")
shutil.copy("/kaggle/working/eval_results.json", export_dir / "eval_results.json")
shutil.copy("/kaggle/working/zeroshot_results.json", export_dir / "zeroshot_results.json")
shutil.copy("/kaggle/working/results_dashboard.png", export_dir / "results_dashboard.png")
shutil.copy("/kaggle/working/preprocessing_samples.png", export_dir / "preprocessing_pipeline.png")
shutil.copy("/kaggle/working/training_loss.png", export_dir / "training_loss.png")
print(f"  ✅ Results exported to {export_dir}")

# Create zip
shutil.make_archive(
    str(export_dir.parent / "submission"),
    "zip",
    export_dir,
)
zip_size = Path(str(export_dir.parent) + ".zip").stat().st_size / 1024**2
print(f"  ✅ Submission zip: {zip_size:.1f} MB")

# %% [markdown]
# ---
# ## Summary
#
# | Metric | Value | Target | Status |
# |--------|-------|--------|--------|
# | Malaria Sensitivity | {metrics.get('sensitivity', 0):.1%} | >92% | {'✅' if metrics.get('sensitivity', 0) >= 0.92 else '🔄'} |
# | Inference Time | {np.mean(times):.0f}ms | <15,000ms | {'✅' if np.mean(times) < 15000 else '🔄'} |
# | Model Size | {total_mb:.0f}MB | <2,000MB | {'✅' if total_mb < 2000 else '🔄'} |
# | Trainable Params | {trainable:,} | Efficient fine-tuning | ✅ |
#
# **Next Steps:**
# 1. Iterate on LoRA hyperparameters for better accuracy
# 2. Add more microscopy datasets (TB, Pap smear)
# 3. Implement proper JSON output parsing
# 4. Build Streamlit demo app
# 5. Record demo video
