from datetime import datetime, timezone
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
    text_body = report_text or kwargs.get("draft_text") or kwargs.get("report") or ""
    resolved_warnings = warnings if warnings is not None else kwargs.get("validation_warnings")
    extra_audit = kwargs.get("audit_block", "")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    audit_text = build_audit_block(
        case_id=kwargs.get("filename") or case_id,
        modality=modality,
        model_version=model_version,
        review_status=review_status,
        reviewed_by=reviewed_by,
        reviewed_at=reviewed_at,
        warnings=resolved_warnings,
    )
    parts = [audit_text]
    if extra_audit:
        parts.append(str(extra_audit))
    parts.append(str(text_body))
    full_text = "\n\n".join(parts)

    for line in full_text.splitlines():
        safe_line = line.encode("latin-1", errors="replace").decode("latin-1")
        pdf.multi_cell(0, 6, safe_line)

    out = pdf.output(dest="S")
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    return out.encode("latin-1")
