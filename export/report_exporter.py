from datetime import datetime, timezone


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
        "=== AUDIT & REVIEW METADATA ===",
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