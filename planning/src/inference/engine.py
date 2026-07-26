from pathlib import Path
from PIL import Image
import numpy as np

from src.config import MODEL_CONFIG, TRIAGE_THRESHOLDS
from src.inference.gemma_loader import GemmaLoader
from src.inference.prompt_builder import PromptBuilder
from src.inference.output_parser import OutputParser
from src.preprocessing.normalize import Preprocessor


class DiagnosticEngine:
    def __init__(self, model_path: str | Path = None):
        self.model_path = model_path or MODEL_CONFIG["onnx_path"]
        self.loader = GemmaLoader(self.model_path)
        self.preprocessor = Preprocessor()
        self.prompt_builder = PromptBuilder()
        self.parser = OutputParser()

    def analyze(self, image: Image.Image, specimen_type: str = "blood_smear") -> dict:
        preprocessed = self.preprocessor.process(image)
        quality_ok, quality_msg = self.preprocessor.quality_check(preprocessed)
        if not quality_ok:
            return {"error": quality_msg, "image_quality_issue": True}

        prompt = self.prompt_builder.build(specimen_type=specimen_type)
        raw_output = self.loader.infer(preprocessed, prompt)
        parsed = self.parser.parse(raw_output)

        triage = self._determine_triage(parsed)
        parsed["triage"] = triage
        return parsed

    def _determine_triage(self, findings: dict) -> str:
        max_confidence = 0.0
        for finding in findings.get("findings", []):
            conf = finding.get("confidence", 0)
            if conf > max_confidence:
                max_confidence = conf

        if max_confidence >= TRIAGE_THRESHOLDS["urgent"]:
            return "urgent"
        elif max_confidence >= TRIAGE_THRESHOLDS["watch"]:
            return "watch"
        return "normal"
