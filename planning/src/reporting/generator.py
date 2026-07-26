from datetime import datetime

from src.reporting.templates import BANGLA_REPORT_TEMPLATE
from src.reporting.glossary import SPECIMEN_BN, FINDING_BN, TRIAGE_BN


class ReportGenerator:
    def generate(self, result: dict) -> str:
        specimen_bn = SPECIMEN_BN.get(result.get("specimen_type", ""), result.get("specimen_type", ""))
        findings_bn = []
        for f in result.get("findings", []):
            finding_text = FINDING_BN.get(f.get("finding", ""), f.get("finding", ""))
            conf_pct = int(f.get("confidence", 0) * 100)
            findings_bn.append(f"• {finding_text} (আস্থা: {conf_pct}%)")

        triage_bn = TRIAGE_BN.get(result.get("triage", "normal"), "স্বাভাবিক")
        recs_bn = "\n".join(f"• {r}" for r in result.get("recommendations", []))

        return BANGLA_REPORT_TEMPLATE.format(
            specimen_type_bn=specimen_bn,
            timestamp=datetime.now().strftime("%d %B %Y, %I:%M %p"),
            findings_bullets="\n".join(findings_bn) if findings_bn else "কোনো অস্বাভাবিকতা পাওয়া যায়নি",
            triage_label=triage_bn,
            recommendations=recs_bn,
        )
