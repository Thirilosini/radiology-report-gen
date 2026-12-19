from datetime import datetime, timezone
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


def _clean_report_text(text: str) -> str:
    cleaned = (text or "").replace("**", "")
    return cleaned.strip()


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
    text_body = (
        report_text
        or kwargs.get("draft_text")
        or kwargs.get("report")
        or ""
    )
    report_only = _clean_report_text(str(text_body))

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(left=15, top=15, right=15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    for line in _wrap_for_pdf(report_only, width=85):
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w=0, h=6, text=line or " ")

    raw = pdf.output()
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if isinstance(raw, str):
        return raw.encode("latin-1")
    return bytes(raw)