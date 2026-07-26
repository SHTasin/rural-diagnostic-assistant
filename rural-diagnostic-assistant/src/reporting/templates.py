BANGLA_REPORT_TEMPLATE = """📋 রিপোর্ট: {specimen_type_bn}
⏰ সময়: {timestamp}
🔬 বিশ্লেষণ ইঞ্জিন: Gemma 4 (2B)

===== ফলাফল =====
{findings_bullets}

===== ট্রায়েজ =====
{triage_label}

===== সুপারিশ =====
{recommendations}

⚠️ দ্রষ্টব্য: এই টুল একটি স্ক্রিনিং অ্যাসিস্ট্যান্ট। চূড়ান্ত রোগ নির্ণয়ের জন্য বিশেষজ্ঞ চিকিৎসকের পরামর্শ নিন।
"""

ENGLISH_REPORT_TEMPLATE = """Report: {specimen_type_bn}
Time: {timestamp}
Engine: Gemma 4 (2B)

===== FINDINGS =====
{findings_bullets}

===== TRIAGE =====
{triage_label}

===== RECOMMENDATIONS =====
{recommendations}

NOTE: This tool is a screening assistant. Consult a specialist for final diagnosis.
"""
