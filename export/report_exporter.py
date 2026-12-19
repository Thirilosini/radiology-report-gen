from datetime import datetime, timezone
import json
import textwrap
from fpdf import FPDF


def build_audit_block(
    case_id: str,
    modality: str,
    model_version: str,
    review_status: str = "Pending",
    reviewed_by: str = "",
    reviewed_at: str = "",
    warnings: list[str] | None = None,
) -> str:
    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    reviewer_line = reviewed_by or "Unassigned"
    reviewed_ts = reviewed_at or "Not yet signed off"
    warning_lines = warnings or ["None recorded"]

    lines = [
        "=== AUDIT AND REVIEW METADATA ===",
        f"Case ID: {case_id}",
        f"Modality: {modality}",
        f"Model Version: {model_version}",
        f"Review Status: {review_status}",
        f"Reviewed By: {reviewer_line}",
        f"Reviewed At: {reviewed_ts}",
        f"Exported At: {exported_at}",
        "Validation Warnings:",
    ]
    lines.extend(f"- {item}" for item in warning_lines)
    return "\n".join(lines)


def _safe_latin1(text: str) -> str:
    return (text or "").encode("latin-1", errors="replace").decode("latin-1")


def _wrap_for_pdf(text: str, width: int = 85) -> list[str]:
    wrapped: list[str] = []
    for raw_line in _safe_latin1(text).splitlines() or [""]:
        if not raw_line.strip():
            wrapped.append("")
            continue
        chunks = textwrap.wrap(
            raw_line,
            width=width,
            break_long_words=True,
            break_on_hyphens=True,
        )
        wrapped.extend(chunks or [""])
    return wrapped


def build_report_pdf_bytes(
    report_text: str = "",
    case_id: str = "DRAFT",
    modality: str = "X-Ray",
    model_version: str = "uncalibrated-baseline",
    review_status: str = "Pending",
    reviewed_by: str = "",
    reviewed_at: str = "",
    warnings: list[str] | None = None,
    **kwargs,
) -> bytes:
    metadata = kwargs.get("metadata") if isinstance(kwargs.get("metadata"), dict) else {}
    clinical_history = kwargs.get("clinical_history", "")
    ml_summary = kwargs.get("ml_summary")
    text_body = report_text or kwargs.get("draft_text") or kwargs.get("report") or ""
    resolved_warnings = (
        warnings if warnings is not None else kwargs.get("validation_warnings")
    )

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(left=15, top=15, right=15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    if pdf.epw < 20:
        pdf.set_margins(left=15, top=15, right=15)
    pdf.set_font("Helvetica", size=10)

    resolved_case_id = str(metadata.get("case_id") or kwargs.get("filename") or case_id)
    resolved_modality = str(metadata.get("modality") or modality)
    resolved_model = str(metadata.get("model_version") or model_version)

    audit_text = build_audit_block(
        case_id=resolved_case_id,
        modality=resolved_modality,
        model_version=resolved_model,
        review_status=review_status,
        reviewed_by=reviewed_by,
        reviewed_at=reviewed_at,
        warnings=resolved_warnings,
    )

    sections = [audit_text]
    if clinical_history:
        sections.append(f"Clinical History:\n{clinical_history}")
    if ml_summary is not None:
        ml_str = (
            json.dumps(ml_summary, default=str, indent=2)
            if isinstance(ml_summary, (dict, list, tuple, set))
            else str(ml_summary)
        )
        sections.append(f"ML Summary:\n{ml_str}")
    sections.append(f"Report:\n{text_body}")

    full_text = "\n\n".join(sections)
    for line in _wrap_for_pdf(full_text, width=85):
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w=0, h=5.5, text=line or " ")

    raw = pdf.output()
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if isinstance(raw, str):
        return raw.encode("latin-1")
    return bytes(raw)