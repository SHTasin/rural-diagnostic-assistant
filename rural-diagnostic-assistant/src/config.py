from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).parent.parent

IS_KAGGLE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None

MODEL_CONFIG = {
    "model_id": "google/gemma-4-2b-it",
    "lora_r": 8,
    "lora_alpha": 32,
    "lora_dropout": 0.1,
    "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "max_seq_length": 2048,
    "loading_kwargs": {
        "torch_dtype": "bfloat16",
        "device_map": "auto",
    },
    "quantization": {
        "enabled": True,
        "method": "bitsandbytes",
        "load_in_4bit": True,
        "bnb_4bit_compute_dtype": "bfloat16",
        "bnb_4bit_quant_type": "nf4",
    },
}

IMAGE_CONFIG = {
    "target_size": (448, 448),
    "clahe_clip_limit": 3.0,
    "focus_threshold": 100.0,
    "min_luminance": 30,
}

TRAINING_CONFIG = {
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "num_epochs": 3,
    "warmup_steps": 100,
    "optimizer": "adamw_8bit",
    "output_dir": str(PROJECT_ROOT / "models" / "gemma-diag-lora"),
}

DATASET_CONFIG = {
    "nih_malaria": "iarunava/cell-images-for-detecting-malaria",
    "bccd": "keremberke/blood-cell-detection",
    "cache_dir": str(PROJECT_ROOT / "data"),
    "test_split": 0.15,
    "val_split": 0.15,
}

DATABASE_CONFIG = {
    "path": str(PROJECT_ROOT / "data" / "diagnostics.db"),
    "max_local_records": 5000,
}

SPECIMEN_TYPES = ["blood_smear", "sputum", "pap_smear"]

TARGET_METRICS = {
    "malaria_sensitivity": 0.92,
    "tb_sensitivity": 0.90,
    "anemia_accuracy": 0.95,
    "cervical_accuracy": 0.88,
    "inference_time_ms": 15000,
}
