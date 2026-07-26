class PromptBuilder:
    SYSTEM_PROMPT = """You are a diagnostic microscopy assistant. Analyze the provided microscope image and return findings as structured JSON."""

    USER_TEMPLATE = """Analyze this {specimen_type} specimen.
{specimen_hint}

Return a JSON object with:
- specimen_type: string
- findings: array of {{finding, confidence, location}}
- diagnostic_impression: string
- triage: "urgent" | "watch" | "normal"
- recommendations: array of strings

Only respond with valid JSON."""

    SPECIMEN_HINTS = {
        "blood_smear": "Look for malaria parasites, cell morphology abnormalities, and WBC differential.",
        "sputum": "Look for acid-fast bacilli (TB). Report AFB presence/absence.",
        "pap_smear": "Look for abnormal cervical cells. Report any dysplastic changes.",
    }

    def build(self, specimen_type: str = "blood_smear") -> str:
        hint = self.SPECIMEN_HINTS.get(specimen_type, "")
        return self.USER_TEMPLATE.format(
            specimen_type=specimen_type.replace("_", " "),
            specimen_hint=hint,
        )
