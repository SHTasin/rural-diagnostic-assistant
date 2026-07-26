from datasets import Dataset, DatasetDict, load_dataset, concatenate_datasets
from src.config import DATASET_CONFIG


class MicroscopyDataset:
    KNOWN = {
        "nih_malaria": "iarunava/cell-images-for-detecting-malaria",
        "bccd": "keremberke/blood-cell-detection",
    }

    def load_nih_malaria(self) -> DatasetDict:
        return load_dataset(self.KNOWN["nih_malaria"], cache_dir=DATASET_CONFIG["cache_dir"])

    def load_bccd(self) -> DatasetDict:
        return load_dataset(self.KNOWN["bccd"], cache_dir=DATASET_CONFIG["cache_dir"])

    def format_for_training(self, dataset: Dataset, specimen_type: str) -> Dataset:
        def format_fn(examples):
            texts = []
            for i in range(len(examples.get("image", [None] * len(next(iter(examples.values())))))):
                texts.append(
                    f"Analyze this {specimen_type} specimen.\n"
                    f"Provide findings in JSON format with fields: "
                    f"specimen_type, findings (array of {finding, confidence, location}), "
                    f"diagnostic_impression, triage (urgent/watch/normal), recommendations.\n"
                    f"Image: {examples['image'][i] if 'image' in examples else ''}"
                )
            return {"text": texts}

        return dataset.map(format_fn, batched=True, remove_columns=[c for c in dataset.column_names if c != "label"])

    def train_val_test_split(self, dataset: Dataset) -> DatasetDict:
        split = dataset.train_test_split(
            test_size=DATASET_CONFIG["test_split"],
            seed=42,
        )
        if DATASET_CONFIG.get("val_split"):
            train_val = split["train"].train_test_split(
                test_size=DATASET_CONFIG["val_split"] / (1 - DATASET_CONFIG["test_split"]),
                seed=42,
            )
            return DatasetDict({
                "train": train_val["train"],
                "val": train_val["test"],
                "test": split["test"],
            })
        return DatasetDict({
            "train": split["train"],
            "test": split["test"],
        })
