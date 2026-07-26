from pathlib import Path
from datasets import Dataset, DatasetDict, load_dataset


class MicroscopyDataset:
    KNOWN_DATASETS = {
        "nih_malaria": "iarunava/cell-images-for-detecting-malaria",
        "bccd": "keremberke/blood-cell-detection",
    }

    def load_nih_malaria(self, cache_dir: str = "./data") -> DatasetDict:
        return load_dataset(
            self.KNOWN_DATASETS["nih_malaria"],
            cache_dir=cache_dir,
        )

    def load_bccd(self, cache_dir: str = "./data") -> DatasetDict:
        return load_dataset(
            self.KNOWN_DATASETS["bccd"],
            cache_dir=cache_dir,
        )

    def prepare_for_training(self, dataset: Dataset, specimen_type: str) -> Dataset:
        def format_example(example):
            return {
                "text": f"Analyze this {specimen_type} specimen.\n"
                        f"Return findings in JSON.\n"
                        f"Image: {example['image']}\n"
                        f"Label: {example['labels']}",
            }

        return dataset.map(format_example)
