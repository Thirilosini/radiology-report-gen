from fpdf import FPDF


def _clean_latin1(text: str) -> str:
    return (text or "").encode("latin-1", errors="replace").decode("latin-1")


def build_report_pdf_bytes(
    report_text: str,
    metadata: dict,
    clinical_history: str = "",
    ml_summary: dict | None = None,
    warnings: list[str] | None = None,
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, _clean_latin1("Radiology Draft Report (Clinician Review Required)"), ln=True)

    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0,
        5,
        _clean_latin1(
            "Disclaimer: Preliminary AI-assisted drafting aid for educational and clinician-reviewed use only. "
            "Not a standalone medical diagnosis."
        ),
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _clean_latin1("Scan Metadata & Context"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _clean_latin1(f"Metadata: {metadata}"))
    pdf.multi_cell(0, 5, _clean_latin1(f"Clinical History: {clinical_history or 'Not provided'}"))

    if ml_summary:
        pdf.multi_cell(
            0,
            5,
            _clean_latin1(
                f"Classifier: {ml_summary.get('top_label')} (confidence: {ml_summary.get('top_confidence')})"
            ),
        )

    if warnings:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _clean_latin1("Consistency / Review Notes"), ln=True)
        pdf.set_font("Helvetica", "", 9)
        for w in warnings:
            pdf.multi_cell(0, 5, _clean_latin1(f"- {w}"))

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _clean_latin1("Draft Report"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _clean_latin1(report_text))

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
