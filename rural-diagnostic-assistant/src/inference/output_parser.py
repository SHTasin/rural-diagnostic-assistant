import json
import re


class OutputParser:
    def parse(self, raw_output: str) -> dict:
        cleaned = self._clean_output(raw_output)
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not json_match:
            return self._error_result("No JSON found in model output")

        try:
            result = json.loads(json_match.group())
        except json.JSONDecodeError as e:
            return self._error_result(f"Invalid JSON: {e}")

        return self._validate(result)

    def _clean_output(self, text: str) -> str:
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*", "", text)
        text = text.strip()
        return text

    def _validate(self, result: dict) -> dict:
        validated = {
            "specimen_type": result.get("specimen_type", "unknown"),
            "findings": [],
            "diagnostic_impression": result.get("diagnostic_impression", ""),
            "triage": result.get("triage", "normal"),
            "recommendations": result.get("recommendations", []),
        }

        extra = {}
        for key in ["parasitemia_estimate", "afb_grade", "anemia_type", "bethesda_category"]:
            if key in result:
                extra[key] = result[key]

        validated.update(extra)

        for finding in result.get("findings", []):
            if isinstance(finding, dict):
                validated["findings"].append({
                    "finding": str(finding.get("finding", "")),
                    "confidence": min(max(float(finding.get("confidence", 0)), 0), 1),
                    "location": str(finding.get("location", "")),
                })

        return validated

    def _error_result(self, error: str) -> dict:
        return {
            "error": error,
            "specimen_type": "unknown",
            "findings": [],
            "diagnostic_impression": "Analysis failed",
            "triage": "unknown",
            "recommendations": ["Retake image and try again"],
        }
