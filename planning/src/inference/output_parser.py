import json
import re


class OutputParser:
    def parse(self, raw_output: str) -> dict:
        json_match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if not json_match:
            return self._default_output("Failed to parse model output")

        try:
            result = json.loads(json_match.group())
        except json.JSONDecodeError:
            return self._default_output("Invalid JSON from model")

        return self._validate(result)

    def _validate(self, result: dict) -> dict:
        validated = {
            "specimen_type": result.get("specimen_type", "unknown"),
            "findings": [],
            "diagnostic_impression": result.get("diagnostic_impression", ""),
            "triage": result.get("triage", "normal"),
            "recommendations": result.get("recommendations", []),
        }

        for finding in result.get("findings", []):
            if isinstance(finding, dict):
                validated["findings"].append({
                    "finding": finding.get("finding", ""),
                    "confidence": min(max(float(finding.get("confidence", 0)), 0), 1),
                    "location": finding.get("location", ""),
                })

        return validated

    def _default_output(self, error: str) -> dict:
        return {
            "error": error,
            "specimen_type": "unknown",
            "findings": [],
            "diagnostic_impression": "Analysis failed",
            "triage": "unknown",
            "recommendations": ["Retake image and try again"],
        }
