import torch
from transformers import (
    GemmaForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

from src.config import MODEL_CONFIG, TRAINING_CONFIG
from src.inference.gemma_loader import GemmaLoader


class GemmaFineTuner:
    def __init__(self):
        self.loader = GemmaLoader()
        self.model = None
        self.processor = None

    def prepare_model(self):
        self.model, self.processor = self.loader.load_model()
        self._apply_lora()
        return self.model, self.processor

    def _apply_lora(self):
        lora_config = LoraConfig(
            r=MODEL_CONFIG["lora_r"],
            lora_alpha=MODEL_CONFIG["lora_alpha"],
            target_modules=MODEL_CONFIG["lora_target_modules"],
            lora_dropout=MODEL_CONFIG["lora_dropout"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def train(self, train_dataset: Dataset, eval_dataset: Dataset = None):
        training_args = TrainingArguments(
            output_dir=TRAINING_CONFIG["output_dir"],
            per_device_train_batch_size=TRAINING_CONFIG["batch_size"],
            gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
            learning_rate=TRAINING_CONFIG["learning_rate"],
            num_train_epochs=TRAINING_CONFIG["num_epochs"],
            warmup_steps=TRAINING_CONFIG["warmup_steps"],
            optim=TRAINING_CONFIG["optimizer"],
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch" if eval_dataset else "no",
            save_total_limit=2,
            load_best_model_at_end=True if eval_dataset else False,
            report_to="none",
            remove_unused_columns=False,
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.processor,
            padding=True,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.processor,
        )

        trainer.train()
        trainer.save_model()

        return trainer

    def save_for_inference(self, output_path: str):
        self.model.save_pretrained(output_path)
        self.processor.save_pretrained(output_path)
