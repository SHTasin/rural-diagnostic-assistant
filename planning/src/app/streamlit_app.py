import streamlit as st
from PIL import Image
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.inference.engine import DiagnosticEngine
from src.reporting.generator import ReportGenerator
from src.storage.database import LocalDatabase


def main():
    st.set_page_config(
        page_title="গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট",
        page_icon="🏥",
        layout="centered",
    )

    st.title("🏥 গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট")
    st.markdown("---")
    st.markdown("**Gemma 4** চালিত মাইক্রোস্কোপি বিশ্লেষক — গ্রামীণ স্বাস্থ্যসেবার জন্য")

    uploaded_file = st.file_uploader(
        "মাইক্রোস্কোপের ছবি আপলোড করুন",
        type=["jpg", "jpeg", "png"],
        help="ব্লাড স্মিয়ার, স্পুটাম, বা প্যাপ স্মিয়ারের ছবি",
    )

    specimen_type = st.selectbox(
        "নমুনার ধরন নির্বাচন করুন",
        ["blood_smear", "sputum", "pap_smear"],
        format_func=lambda x: {"blood_smear": "রক্তের স্মিয়ার",
                                "sputum": "থুথু / স্পুটাম",
                                "pap_smear": "প্যাপ স্মিয়ার"}[x],
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="আপলোড করা ছবি", use_container_width=True)

        if st.button("🔬 বিশ্লেষণ শুরু করুন", type="primary"):
            with st.spinner("Gemma 4 বিশ্লেষণ করছে..."):
                engine = DiagnosticEngine()
                result = engine.analyze(image, specimen_type)

                if result.get("image_quality_issue"):
                    st.error(f"ছবির মান পর্যাপ্ত নয়: {result.get('error', '')}")
                    st.info("দয়া করে পুনরায় ছবি তুলুন")
                else:
                    report_gen = ReportGenerator()
                    report_bn = report_gen.generate(result)

                    st.subheader("📋 ফলাফল রিপোর্ট")
                    triage = result.get("triage", "normal")
                    color_map = {"urgent": "🔴", "watch": "🟡", "normal": "🟢"}
                    st.markdown(f"### {color_map.get(triage, '')} ট্রায়েজ: {triage.upper()}")

                    st.markdown(report_bn)

                    with st.expander("📊 বিস্তারিত JSON ফলাফল"):
                        st.json(result)

    st.markdown("---")
    st.caption("⚠️ এই টুল একটি স্ক্রিনিং অ্যাসিস্ট্যান্ট। চূড়ান্ত রোগ নির্ণয়ের জন্য বিশেষজ্ঞ চিকিৎসকের পরামর্শ নিন।")


if __name__ == "__main__":
    main()
