from fpdf import FPDF


def _clean_latin1(text: str) -> str:
    return (text or "").encode("latin-1", errors="replace").decode("latin-1")


def _write_block(pdf: FPDF, text: str, h: float = 5.0) -> None:
    pdf.set_x(pdf.l_margin)
    cleaned = _clean_latin1(text).replace("
", "
").replace("", "
")
    if not cleaned.strip():
        return
    pdf.multi_cell(pdf.epw, h, cleaned)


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
    pdf.set_x(pdf.l_margin)
    pdf.cell(pdf.epw, 10, _clean_latin1("Radiology Draft Report (Clinician Review Required)"), ln=True)

    pdf.set_font("Helvetica", "I", 9)
    _write_block(
        pdf,
        "Disclaimer: Preliminary AI-assisted drafting aid for educational and clinician-reviewed use only. "
        "Not a standalone medical diagnosis.",
        h=5.0,
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.cell(pdf.epw, 7, _clean_latin1("Scan Metadata & Context"), ln=True)

    pdf.set_font("Helvetica", "", 10)
    _write_block(pdf, f"Metadata: {metadata}", h=5.0)
    _write_block(pdf, f"Clinical History: {clinical_history or 'Not provided'}", h=5.0)

    if ml_summary:
        _write_block(
            pdf,
            f"Classifier: {ml_summary.get('top_label')} (confidence: {ml_summary.get('top_confidence')})",
            h=5.0,
        )

    if warnings:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 6, _clean_latin1("Consistency / Review Notes"), ln=True)
        pdf.set_font("Helvetica", "", 9)
        for w in warnings:
            _write_block(pdf, f"- {w}", h=5.0)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.cell(pdf.epw, 7, _clean_latin1("Draft Report"), ln=True)

    pdf.set_font("Helvetica", "", 10)
    _write_block(pdf, report_text, h=5.0)

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
