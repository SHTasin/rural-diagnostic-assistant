import torch
from transformers import (
    GemmaForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from src.config import MODEL_CONFIG, IS_KAGGLE


class GemmaLoader:
    def __init__(self, model_id: str = None):
        self.model_id = model_id or MODEL_CONFIG["model_id"]
        self.model = None
        self.processor = None

    def load_model(self):
        bnb_config = None
        if MODEL_CONFIG["quantization"]["enabled"]:
            quant = MODEL_CONFIG["quantization"]
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=quant["load_in_4bit"],
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type=quant["bnb_4bit_quant_type"],
            )

        self.model = GemmaForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            use_cache=True,
        )

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "left"

        return self.model, self.processor

    def is_model_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def get_model_info(self) -> dict:
        if not self.model:
            return {"loaded": False}
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "loaded": True,
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": 100 * trainable / total if total > 0 else 0,
            "device": str(self.model.device),
            "dtype": str(self.model.dtype),
        }
