import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

MODEL_CONFIG = {
    "gemma_variant": "google/gemma-4-2b-it",
    "quantization": "int8",
    "onnx_path": BASE_DIR / "models" / "gemma_diag_quant.onnx",
    "max_new_tokens": 256,
    "temperature": 0.1,
    "confidence_threshold": 0.7,
}

IMAGE_CONFIG = {
    "target_size": (512, 512),
    "normalization": "macenko",
    "clahe_clip_limit": 2.0,
    "min_luminance": 30,
    "focus_threshold": 100,
}

DATABASE_CONFIG = {
    "path": BASE_DIR / "data" / "diagnostics.db",
    "encryption_key": os.getenv("DB_KEY", "change-me-in-production"),
}

TRIAGE_THRESHOLDS = {
    "urgent": 0.85,
    "watch": 0.60,
    "normal": 0.0,
}
