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
    report_text: str,
    case_id: str = "DRAFT",
    modality: str = "X-Ray",
    model_version: str = "uncalibrated-baseline",
    review_status: str = "Pending",
    reviewed_by: str = "",
    reviewed_at: str = "",
    warnings: list[str] | None = None,
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    audit_text = build_audit_block(
        case_id=case_id,
        modality=modality,
        model_version=model_version,
        review_status=review_status,
        reviewed_by=reviewed_by,
        reviewed_at=reviewed_at,
        warnings=warnings,
    )
    full_text = f"{audit_text}\n\n{report_text or ''}"

    for line in full_text.splitlines():
        safe_line = line.encode("latin-1", errors="replace").decode("latin-1")
        pdf.multi_cell(0, 6, safe_line)

    out = pdf.output(dest="S")
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    return out.encode("latin-1")