import torch
from transformers import (
    GemmaForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

from src.config import BASE_DIR


class GemmaFineTuner:
    def __init__(self, model_id: str = "google/gemma-4-2b-it"):
        self.model_id = model_id
        self.model = None
        self.processor = None

    def load_model(self):
        self.model = GemmaForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def apply_lora(self, r: int = 16):
        lora_config = LoraConfig(
            r=r,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def train(self, train_dataset: Dataset, eval_dataset: Dataset = None):
        training_args = TrainingArguments(
            output_dir=str(BASE_DIR / "models" / "gemma-diag-lora"),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=3,
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch" if eval_dataset else "no",
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.processor,
        )

        trainer.train()
        trainer.save_model()
