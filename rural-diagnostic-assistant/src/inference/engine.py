import time

import torch
from PIL import Image

from src.inference.gemma_loader import GemmaLoader
from src.inference.prompt_builder import build_prompt
from src.inference.output_parser import OutputParser
from src.preprocessing.normalize import Preprocessor
from src.config import TARGET_METRICS


class DiagnosticEngine:
    def __init__(self):
        self.loader = GemmaLoader()
        self.model = None
        self.processor = None
        self.parser = OutputParser()
        self.preprocessor = Preprocessor()

    def load(self):
        if not self.loader.is_model_loaded():
            self.model, self.processor = self.loader.load_model()

    def analyze(self, image: Image.Image, specimen_type: str = "blood_smear") -> dict:
        start = time.perf_counter()

        processed = self.preprocessor.process(image)
        quality_ok, quality_msg = self.preprocessor.quality_check(processed)
        if not quality_ok:
            return {
                "error": quality_msg,
                "specimen_type": specimen_type,
                "findings": [],
                "diagnostic_impression": "Analysis aborted due to poor image quality",
                "triage": "unknown",
                "recommendations": [quality_msg],
                "image_quality_issue": True,
            }

        prompt = build_prompt(specimen_type)
        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
            )

        raw_output = self.processor.decode(outputs[0], skip_special_tokens=True)
        result = self.parser.parse(raw_output)

        inference_time = time.perf_counter() - start
        result["inference_time_ms"] = round(inference_time * 1000, 2)
        result["image_quality_issue"] = False

        return result

    def batch_analyze(self, images: list, specimen_types: list[str]) -> list[dict]:
        results = []
        for img, st in zip(images, specimen_types):
            results.append(self.analyze(img, st))
        return results
