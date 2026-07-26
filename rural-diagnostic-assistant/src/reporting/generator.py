from datetime import datetime

from src.reporting.templates import BANGLA_REPORT_TEMPLATE, ENGLISH_REPORT_TEMPLATE
from src.reporting.glossary import SPECIMEN_BN, FINDING_BN, TRIAGE_BN, TRIAGE_COLORS


class ReportGenerator:
    def generate(self, result: dict, language: str = "bn") -> str:
        specimen_bn = SPECIMEN_BN.get(result.get("specimen_type", ""), result.get("specimen_type", ""))
        timestamp = datetime.now().strftime("%d %B %Y, %I:%M %p")

        findings_bn = []
        for f in result.get("findings", []):
            finding_text = FINDING_BN.get(f.get("finding", ""), f.get("finding", ""))
            conf_pct = int(f.get("confidence", 0) * 100)
            findings_bn.append(f"• {finding_text} (আস্থা: {conf_pct}%)")

        triage = result.get("triage", "normal")
        triage_color = TRIAGE_COLORS.get(triage, "")
        triage_bn = TRIAGE_BN.get(triage, "স্বাভাবিক")
        triage_label = f"{triage_color} {triage_bn}"

        recs = result.get("recommendations", [])
        recs_text = "\n".join(f"• {r}" for r in recs) if recs else "কোনো বিশেষ সুপারিশ নেই"

        template = BANGLA_REPORT_TEMPLATE if language == "bn" else ENGLISH_REPORT_TEMPLATE
        return template.format(
            specimen_type_bn=specimen_bn,
            timestamp=timestamp,
            findings_bullets="\n".join(findings_bn) if findings_bn else "কোনো অস্বাভাবিকতা পাওয়া যায়নি",
            triage_label=triage_label,
            recommendations=recs_text,
        )

    def generate_json_summary(self, result: dict) -> str:
        triage = result.get("triage", "normal")
        n_findings = len(result.get("findings", []))
        top_finding = result["findings"][0]["finding"] if n_findings > 0 else "none"
        return f"[{triage.upper()}] {n_findings} finding(s). Top: {top_finding}. {result.get('diagnostic_impression', '')[:100]}"
