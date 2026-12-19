import os
import streamlit as st

from export.report_exporter import build_report_pdf_bytes
from ingestion.scan_loader import load_scan_stack
from models.classifier_gradcam import CxRGradCamAnalyzer
from storage.history_store import CaseHistoryStore
from vision.report_generator import generate_radiology_report
from vision.report_validator import validate_draft_report

st.set_page_config(
    page_title="Radiologist Report Generator",
    page_icon="\U0001FA7A",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

if "active_view" not in st.session_state:
    st.session_state["active_view"] = "Home"

if "right_tab" not in st.session_state:
    st.session_state["right_tab"] = "Draft"

@st.cache_resource
def get_analyzer() -> CxRGradCamAnalyzer:
    return CxRGradCamAnalyzer()

@st.cache_resource
def get_history_store() -> CaseHistoryStore:
    return CaseHistoryStore()

st.markdown(
    '''<style>
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: radial-gradient(circle at 15% 10%, #14224A 0%, #070C1A 55%, #040711 100%) !important;
        color: #F8FAFC !important;
        min-height: 100vh !important;
    }
    header[data-testid="stHeader"] {
        background: rgba(7, 12, 26, 0.92) !important;
        border-bottom: 1px solid rgba(56, 189, 248, 0.14) !important;
    }
    .stToolbar { background: transparent !important; }
    .block-container {
        padding-top: 3.4rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1480px !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1630 0%, #070C1B 100%) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.22) !important;
    }
    .hero-bar {
        background: linear-gradient(95deg, rgba(17, 29, 64, 0.96) 0%, rgba(8, 47, 73, 0.88) 100%);
        border: 1px solid rgba(56, 189, 248, 0.32);
        border-radius: 16px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.05rem;
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.3;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.9rem;
        color: #94A3B8;
        line-height: 1.4;
        margin: 0;
    }
    .sec-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.45rem;
    }
    .info-callout {
        background: rgba(14, 165, 233, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 12px;
        padding: 0.8rem 1.0rem;
        color: #E0F2FE;
        font-size: 0.86rem;
        margin-top: 0.7rem;
        line-height: 1.45;
    }
    .warn-callout {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.40);
        border-radius: 12px;
        padding: 0.85rem 1.0rem;
        color: #FDE68A;
        font-size: 0.86rem;
        margin-top: 0.7rem;
        line-height: 1.45;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 0.42rem 0.6rem;
        min-width: 0;
    }
    </style>''' ,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        "<div style='text-align:center; padding: 0.25rem 0 0.5rem 0;'>"
        "<div style='font-size: 2.3rem; line-height: 1.1; color: #38BDF8;'>\U0001FAC1</div>"
        "<div style='font-size: 1.35rem; font-weight: 800; line-height: 1.2; margin-top: 0.35rem;'>Radiologist<br/>Report Generator</div>"
        "<div style='font-size: 0.82rem; color: #94A3B8; margin-top: 0.45rem;'>AI-Assisted Draft Reports<br/>for Clinical &amp; Academic Review</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    nav_defs = [("Home", "Home"), ("About", "About"), ("How It Works", "How It Works"), ("Disclaimer", "Disclaimer")]
    for view_key, nav_label in nav_defs:
        b_type = "primary" if st.session_state["active_view"] == view_key else "secondary"
        if st.button(nav_label, key=f"nav_{view_key}", type=b_type, use_container_width=True):
            st.session_state["active_view"] = view_key
            st.rerun()
    st.divider()
    st.caption("Preliminary drafting aid only; requires clinician verification.")

st.markdown(
    "<div class='hero-bar'>"
    "<p class='hero-title'>\U0001FA7A Radiologist Report Generator</p>"
    "<p class='hero-sub'>Upload a DICOM or medical scan, inspect ResNet18 + Grad-CAM attention, and draft a structured report with Gemini</p>"
    "</div>",
    unsafe_allow_html=True,
)

current_view = st.session_state["active_view"]

if current_view == "About":
    with st.container(border=True):
        st.markdown("<div class='sec-title'>About Radiologist Report Generator</div>", unsafe_allow_html=True)
        st.write("Radiologist Report Generator is an AI-assisted medical imaging drafting workspace for CSE AIML workflows and clinician-reviewed report preparation.")
        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.markdown("**1. Scan &amp; DICOM Layer**", unsafe_allow_html=True)
                st.write("Loads .dcm, .png, .jpg, and .jpeg scans, applies DICOM windowing/scaling, and supports multi-slice browsing.")
        with c2:
            with st.container(border=True):
                st.markdown("**2. Vision &amp; Explainability**", unsafe_allow_html=True)
                st.write("Runs a PyTorch ResNet18 classifier and generates Grad-CAM spatial activation overlays to highlight focus areas.")
        with c3:
            with st.container(border=True):
                st.markdown("**3. Reporting &amp; Export**", unsafe_allow_html=True)
                st.write("Drafts structured sections via Gemini, checks basic consistency, logs cases in SQLite, and exports .md or .pdf.")

elif current_view == "How It Works":
    with st.container(border=True):
        st.markdown("<div class='sec-title'>How It Works (Step-by-Step Workflow)</div>", unsafe_allow_html=True)
        workflow_steps = [
            ("Step 1: Upload Scan & Add Clinical Context", "Select a .dcm, .png, .jpg, or .jpeg scan in the left column. Optionally add de-identified clinical indication notes and toggle Classifier + Grad-CAM or Case History logging."),
            ("Step 2: Inspect Scan Preview, Metadata & Grad-CAM", "Use the slice slider for multi-slice studies, inspect scan metadata, and review the Grad-CAM heatmap and class probabilities. Check whether custom weights (weights/cxr_resnet18.pt) are loaded."),
            ("Step 3: Generate & Edit Draft Radiology Report", "Click Generate Draft Report to draft structured sections (Technique/View, Clinical Indication, Observations, Preliminary Impression) with Gemini, edit freely in the text box, and review validation warnings."),
            ("Step 4: Review History & Export Report", "Browse logged cases in History and download the reviewed draft as Markdown (.md) or PDF (.pdf) in Export."),
        ]
        for s_title, s_body in workflow_steps:
            with st.container(border=True):
                st.markdown(f"**{s_title}**")
                st.write(s_body)

elif current_view == "Disclaimer":
    with st.container(border=True):
        st.markdown("<div class='sec-title'>Medical, Safety &amp; Educational Disclaimer</div>", unsafe_allow_html=True)
        st.markdown("<div class='warn-callout'><strong>Not a Standalone Medical Device or Diagnosis:</strong><br/>Built strictly for educational exploration, software engineering demonstration, and preliminary drafting support. Not cleared or validated for standalone diagnosis.</div>", unsafe_allow_html=True)
        st.markdown("- **Mandatory Clinician Review:** Every AI draft report and classifier score must be reviewed, edited, and approved by a qualified clinician before clinical use.")
        st.markdown("- **Uncalibrated Weights Notice:** Without custom-trained weights (weights/cxr_resnet18.pt), classifier probabilities are uncalibrated.")
        st.markdown("- **Privacy & De-Identification:** Use de-identified or educational scans only unless your deployment environment is properly secured and authorized.")

else:
    col_left, col_mid, col_right = st.columns([1.05, 1.25, 1.35], gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown("<div class='sec-title'>Upload Medical Scan</div>", unsafe_allow_html=True)
            st.caption("Supported formats: DICOM (.dcm), PNG, JPG, JPEG")
            uploaded_file = st.file_uploader("Upload scan", type=["dcm", "png", "jpg", "jpeg"], label_visibility="collapsed")
        with st.container(border=True):
            st.markdown("<div class='sec-title'>Clinical Context (Optional)</div>", unsafe_allow_html=True)
            clinical_history = st.text_area("Clinical indication", placeholder="e.g., Persistent cough and fever for 3 days; evaluate for consolidation.", height=115, max_chars=500, label_visibility="collapsed")
        with st.container(border=True):
            st.markdown("<div class='sec-title'>Processing Options</div>", unsafe_allow_html=True)
            run_ml = st.checkbox("Run PyTorch Classifier + Grad-CAM", value=True)
            save_to_history = st.checkbox("Save to Case History Log", value=True)

    active_image = None
    metadata = None
    ml_summary = None
    slices = []
    slice_idx = 0

    if uploaded_file:
        file_bytes = uploaded_file.getvalue()
        slices, metadata = load_scan_stack(file_bytes, uploaded_file.name)
        slice_idx = min(st.session_state.get("slice_idx", len(slices) // 2), len(slices) - 1)
        active_image = slices[slice_idx]

    with col_mid:
        with st.container(border=True):
            st.markdown("<div class='sec-title'>Scan Preview</div>", unsafe_allow_html=True)
            if uploaded_file and active_image is not None:
                if len(slices) > 1:
                    slice_idx = st.slider("Select Scan Slice", 0, len(slices) - 1, slice_idx)
                    st.session_state["slice_idx"] = slice_idx
                    active_image = slices[slice_idx]
                st.image(active_image, caption=f"{uploaded_file.name} - Slice {slice_idx + 1}/{len(slices)}", use_container_width=True)
            else:
                st.info("Upload a scan in the left panel to preview the image.")
        with st.container(border=True):
            st.markdown("<div class='sec-title'>Scan Metadata</div>", unsafe_allow_html=True)
            if metadata:
                m_file = metadata.get("filename")
                m_mod = metadata.get("modality")
                m_slc = metadata.get("slices")
                m_w = metadata.get("width")
                m_h = metadata.get("height")
                meta_rows = [
                    f"- **Filename:** `{m_file}`",
                    f"- **Modality:** `{m_mod}`",
                    f"- **Slices:** `{m_slc}`",
                    f"- **Width:** `{m_w} px`",
                    f"- **Height:** `{m_h} px`",
                ]
                st.markdown(chr(10).join(meta_rows))
                with st.expander("Full Metadata JSON"):
                    st.json(metadata)
            else:
                st.caption("No scan metadata loaded yet.")
        with st.container(border=True):
            st.markdown("<div class='sec-title'>AI Analysis (Optional)</div>", unsafe_allow_html=True)
            if uploaded_file and active_image is not None and run_ml:
                try:
                    ml_summary = get_analyzer().analyze(active_image)
                except (RuntimeError, ValueError, OSError) as exc:
                    ml_summary = None
                    st.warning(f"Classifier unavailable: {exc}")
                if ml_summary is not None:
                    top_lbl = ml_summary.get("top_label", "Unknown")
                    top_conf = float(ml_summary.get("top_confidence", 0.0))
                    overlay_img = ml_summary.get("gradcam_overlay")
                    a1, a2 = st.columns([1, 2])
                    with a1:
                        st.image(overlay_img, caption="Grad-CAM Overlay", use_container_width=True)
                    with a2:
                        st.markdown(f"**{top_lbl}**")
                        st.progress(top_conf, text=f"Model score: {top_conf:.1%}")
                        st.caption("Research prototype output only; not a diagnosis.")
            elif uploaded_file and not run_ml:
                st.caption("Classifier + Grad-CAM is unchecked.")
            else:
                st.caption("Grad-CAM overlay and classifier scores appear after scan upload.")

    with col_right:
        with st.container(border=True):
            t1, t2, t3 = st.columns(3, gap="small")
            tab_list = [(t1, "Draft", "Draft"), (t2, "History", "History"), (t3, "Export", "Export")]
            for col_btn, tab_key, tab_label in tab_list:
                with col_btn:
                    b_type = "primary" if st.session_state["right_tab"] == tab_key else "secondary"
                    if st.button(tab_label, key=f"rtab_{tab_key}", type=b_type, use_container_width=True):
                        st.session_state["right_tab"] = tab_key
                        st.rerun()
            st.divider()
            rtab = st.session_state["right_tab"]
            if rtab == "Draft":
                st.markdown("<div class='sec-title'>Generated Draft Report</div>", unsafe_allow_html=True)
                report_text = st.text_area("Editable Draft Report (Clinician Review Required)", value=st.session_state.get("draft_report", ""), height=330, placeholder="Click Generate Draft Report below to create a structured draft...")
                st.session_state["draft_report"] = report_text
                if report_text.strip():
                    for w in validate_draft_report(report_text=report_text, ml_summary=st.session_state.get("last_ml_summary", ml_summary), clinical_history=st.session_state.get("last_history", clinical_history)):
                        st.warning(w)
                st.markdown("<div class='info-callout'><strong>Review Notice:</strong> Preliminary AI-assisted draft report. Must be reviewed and validated by a qualified clinician before clinical use.</div>", unsafe_allow_html=True)
            elif rtab == "History":
                st.markdown("<div class='sec-title'>Case History Log</div>", unsafe_allow_html=True)
                cases = get_history_store().list_cases(limit=15)
                if not cases:
                    st.caption("No saved cases in history yet.")
                else:
                    for c in cases:
                        c_id = c.get("id")
                        c_file = c.get("filename")
                        c_mod = c.get("modality")
                        c_hist = c.get("clinical_history")
                        c_rep = c.get("report_text", "")
                        stamp = c.get("created_at", "")[:19].replace("T", " ")
                        with st.expander(f"#{c_id} - {c_file} ({c_mod}) - {stamp} UTC"):
                            if c_hist:
                                st.write(f"**Indication:** {c_hist}")
                            st.markdown(c_rep)
            else:
                st.markdown("<div class='sec-title'>Export Report</div>", unsafe_allow_html=True)
                current_draft = st.session_state.get("draft_report", "").strip()
                if not current_draft:
                    st.info("Generate a draft report first to enable Markdown and PDF download.")
                else:
                    st.download_button("Download Markdown (.md)", data=current_draft.encode("utf-8"), file_name="radiology_draft_report.md", mime="text/markdown", use_container_width=True)
                    exp_meta = metadata or {"filename": st.session_state.get("last_scan_name", "scan")}
                    exp_warnings = validate_draft_report(report_text=current_draft, ml_summary=st.session_state.get("last_ml_summary", ml_summary), clinical_history=st.session_state.get("last_history", clinical_history))
                    pdf_bytes = build_report_pdf_bytes(report_text=current_draft, metadata=exp_meta, clinical_history=st.session_state.get("last_history", clinical_history), ml_summary=st.session_state.get("last_ml_summary", ml_summary), warnings=exp_warnings)
                    st.download_button("Download PDF (.pdf)", data=pdf_bytes, file_name="radiology_draft_report.pdf", mime="application/pdf", use_container_width=True)

    st.divider()
    b_left, b_right = st.columns([3, 1], vertical_alignment="center")
    with b_left:
        if uploaded_file and active_image is not None:
            st.success(f"Ready to generate report for `{uploaded_file.name}`")
        else:
            st.info("Ready to generate report - upload a scan on the left to begin.")
    with b_right:
        if st.button("Generate Draft Report", type="primary", use_container_width=True):
            if not uploaded_file or active_image is None:
                st.warning("Please upload a scan first.")
            else:
                with st.spinner("Generating draft report with Gemini..."):
                    draft_out = generate_radiology_report(image=active_image, metadata=metadata, clinical_history=clinical_history, ml_summary=ml_summary)
                    st.session_state["draft_report"] = draft_out
                    st.session_state["last_scan_name"] = uploaded_file.name
                    st.session_state["last_ml_summary"] = ml_summary
                    st.session_state["last_history"] = clinical_history
                    st.session_state["right_tab"] = "Draft"
                    if save_to_history:
                        get_history_store().save_case(filename=uploaded_file.name, modality=metadata.get("modality", "Unknown"), clinical_history=clinical_history, ml_summary=ml_summary, report_text=draft_out)
                st.rerun()

st.markdown('<style>.stTextArea textarea, .stTextInput input { background-color: #0B132B !important; color: #F8FAFC !important; border: 1px solid rgba(148, 163, 184, 0.35) !important; }[data-testid="stFileUploaderDropzone"] { background-color: #0B132B !important; color: #E2E8F0 !important; border: 1px dashed rgba(56, 189, 248, 0.45) !important; }[data-testid="stAlert"] { background-color: rgba(15, 23, 42, 0.88) !important; color: #E2E8F0 !important; border: 1px solid rgba(56, 189, 248, 0.28) !important; }button[kind="secondary"] { background-color: #111C3A !important; color: #F8FAFC !important; border: 1px solid rgba(148, 163, 184, 0.35) !important; }</style>', unsafe_allow_html=True)

st.markdown('<style>[data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stNotification"] { background-color: #0F1D3D !important; color: #E2E8F0 !important; border: 1px solid rgba(56, 189, 248, 0.35) !important; }.stTextArea textarea::placeholder, .stTextInput input::placeholder { color: #94A3B8 !important; opacity: 1 !important; }[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span { color: #CBD5E1 !important; }[data-testid="stCaptionContainer"], .stMarkdown p { color: inherit; }</style>', unsafe_allow_html=True)
