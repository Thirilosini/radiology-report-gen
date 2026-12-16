import os
import streamlit as st
from ingestion.scan_loader import load_scan_image
from vision.report_generator import generate_radiology_report

if not os.environ.get("GEMINI_API_KEY"):
    try:
        if "GEMINI_API_KEY" in st.secrets:
            os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

st.set_page_config(page_title="Radiologist Report Generator", layout="wide")

st.title("Radiologist Report Generator (X-Ray, CT & MRI)")
st.caption("Preliminary drafting aid for educational and clinician-reviewed use — not a standalone medical diagnosis.")

with st.sidebar:
    st.header("Optional Context")
    clinical_history = st.text_area(
        "Clinical History / Indication",
        placeholder="e.g., Persistent cough, rule out consolidation...",
        height=120,
    )

uploaded_file = st.file_uploader(
    "Upload a medical scan (.dcm, .png, .jpg, .jpeg)",
    type=["dcm", "png", "jpg", "jpeg"],
)

if uploaded_file is not None:
    try:
        image, metadata = load_scan_image(uploaded_file.getvalue(), uploaded_file.name)

        col_left, col_right = st.columns([1, 1.3], gap="large")

        with col_left:
            st.subheader("Scan Preview")
            st.image(image, caption=f"{metadata['filename']} ({metadata['modality']})", use_container_width=True)
            st.json(metadata)

        with col_right:
            st.subheader("Draft Radiology Report")
            if st.button("Generate Draft Report", type="primary"):
                with st.spinner("Generating draft report..."):
                    report = generate_radiology_report(
                        image=image,
                        metadata=metadata,
                        clinical_history=clinical_history,
                    )
                    st.session_state["report_text"] = report

            if "report_text" in st.session_state:
                edited_report = st.text_area(
                    "Review & Edit Draft",
                    value=st.session_state["report_text"],
                    height=400,
                )
                st.download_button(
                    label="Download Report (.md)",
                    data=edited_report,
                    file_name="radiology_draft_report.md",
                    mime="text/markdown",
                )
    except Exception as exc:
        st.error(f"Error processing file: {exc}")