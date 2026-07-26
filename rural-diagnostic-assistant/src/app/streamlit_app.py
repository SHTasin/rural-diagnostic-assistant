import streamlit as st
from PIL import Image
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.inference.engine import DiagnosticEngine
from src.reporting.generator import ReportGenerator
from src.reporting.glossary import SPECIMEN_BN
from src.storage.database import LocalDatabase
from src.config import TARGET_METRICS


def initialize_session():
    if "engine" not in st.session_state:
        st.session_state.engine = None
    if "db" not in st.session_state:
        st.session_state.db = LocalDatabase()


def load_model():
    if st.session_state.engine is None:
        with st.spinner("🔄 Gemma 4 মডেল লোড হচ্ছে..."):
            engine = DiagnosticEngine()
            engine.load()
            st.session_state.engine = engine
        st.success("✅ মডেল লোড সম্পন্ন")
    return st.session_state.engine


def main():
    st.set_page_config(
        page_title="গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট",
        page_icon="🏥",
        layout="centered",
    )

    initialize_session()

    st.markdown("""
        <style>
        .triage-urgent { color: #dc2626; font-weight: bold; font-size: 1.2em; }
        .triage-watch { color: #f59e0b; font-weight: bold; font-size: 1.2em; }
        .triage-normal { color: #16a34a; font-weight: bold; font-size: 1.2em; }
        .report-box {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 20px;
            background: #f9fafb;
            font-family: 'Noto Sans Bengali', sans-serif;
        }
        </style>
    """, unsafe_allow_html=True)

    st.title("🏥 গ্রামীণ ডায়াগনস্টিক অ্যাসিস্ট্যান্ট")
    st.markdown("**Gemma 4** চালিত মাইক্রোস্কোপি বিশ্লেষক — গ্রামীণ স্বাস্থ্যসেবার জন্য")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("ম্যালেরিয়া সংবেদনশীলতা", f">{TARGET_METRICS['malaria_sensitivity']*100:.0f}%", "লক্ষ্য")
    col2.metric("যক্ষ্মা সংবেদনশীলতা", f">{TARGET_METRICS['tb_sensitivity']*100:.0f}%", "লক্ষ্য")
    col3.metric("প্রতি স্ক্যান সময়", f"<{TARGET_METRICS['inference_time_ms']/1000:.0f}সে", "লক্ষ্য")

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📸 মাইক্রোস্কোপের ছবি আপলোড করুন",
        type=["jpg", "jpeg", "png"],
        help="ব্লাড স্মিয়ার, স্পুটাম, বা প্যাপ স্মিয়ারের ছবি",
    )

    specimen_type = st.selectbox(
        "নমুনার ধরন নির্বাচন করুন",
        ["blood_smear", "sputum", "pap_smear"],
        format_func=lambda x: SPECIMEN_BN.get(x, x),
    )

    patient_id = st.text_input("রোগীর আইডি (ঐচ্ছিক)", placeholder="e.g., PAT-001")

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="আপলোড করা ছবি", use_container_width=True)

        if st.button("🔬 বিশ্লেষণ শুরু করুন", type="primary"):
            engine = load_model()

            with st.spinner("🧪 Gemma 4 বিশ্লেষণ করছে..."):
                result = engine.analyze(image, specimen_type)

            if result.get("image_quality_issue"):
                st.error(f"ছবির মান পর্যাপ্ত নয়: {result.get('error', '')}")
                st.info("দয়া করে পুনরায় ছবি তুলুন")
            else:
                report_gen = ReportGenerator()
                report_bn = report_gen.generate(result, language="bn")

                st.markdown("---")
                triage = result.get("triage", "normal")
                triage_class = f"triage-{triage}"
                triage_labels = {"urgent": "🔴 জরুরি", "watch": "🟡 নজরে রাখুন", "normal": "🟢 স্বাভাবিক"}
                st.markdown(f'<p class="{triage_class}">{triage_labels.get(triage, "")}</p>',
                            unsafe_allow_html=True)

                st.markdown(f'<div class="report-box">{report_bn}</div>', unsafe_allow_html=True)

                if result.get("inference_time_ms"):
                    st.caption(f"⏱ বিশ্লেষণ সময়: {result['inference_time_ms']:.1f} ms")

                with st.expander("📊 বিস্তারিত JSON ফলাফল"):
                    st.json(result)

                if patient_id:
                    import uuid, hashlib
                    scan_id = str(uuid.uuid4())
                    image_hash = hashlib.md5(image.tobytes()).hexdigest()
                    st.session_state.db.save_scan(patient_id, scan_id, image_hash, specimen_type, result)
                    st.success(f"✅ ফলাফল সংরক্ষিত হয়েছে (Scan ID: {scan_id[:8]}...)")

    st.markdown("---")
    with st.expander("📋 পূর্ববর্তী ফলাফল"):
        scans = st.session_state.db.get_recent_scans(limit=10)
        if scans:
            for s in scans:
                triage_icon = {"urgent": "🔴", "watch": "🟡", "normal": "🟢"}
                icon = triage_icon.get(s.get("triage", ""), "")
                st.text(f"{icon} {s.get('created_at', '')[:19]} | {s.get('specimen_type', '')} | Scan: {s.get('id', '')[:8]}")
        else:
            st.info("কোনো পূর্ববর্তী ফলাফল নেই")

    st.markdown("---")
    st.caption("⚠️ এই টুল একটি স্ক্রিনিং অ্যাসিস্ট্যান্ট। চূড়ান্ত রোগ নির্ণয়ের জন্য বিশেষজ্ঞ চিকিৎসকের পরামর্শ নিন।")


if __name__ == "__main__":
    main()
