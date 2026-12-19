import re

# The generator currently uses these headings. Synonyms are accepted so that
# valid drafts are not flagged merely because the wording differs.
SECTION_ALIASES = {
    "Technique": ("technique", "technique / view"),
    "Findings": ("findings", "observations"),
    "Impression": ("impression", "preliminary impression"),
}


def validate_report(
    report_text: str,
    modality: str = "X-Ray",
    has_weights: bool = False,
    reviewed_by_human: bool = False,
) -> list[str]:
    warnings: list[str] = []
    text = report_text or ""
    lower = text.lower()

    for section, aliases in SECTION_ALIASES.items():
        found = any(
            re.search(rf"(?im)^\s*(?:#+\s*)?{re.escape(alias)}\s*:?\s*$", lower)
            or re.search(rf"(?im)^\s*(?:#+\s*)?{re.escape(alias)}\s*:", lower)
            for alias in aliases
        )
        if not found:
            warnings.append(f"Missing required section: {section}")

    if (modality or "").upper() in {"CT", "MRI"}:
        warnings.append(
            f"{modality.upper()} classifier/segmentation checkpoint not validated; treat as preview only."
        )

    if not has_weights:
        warnings.append(
            "Running without custom trained checkpoint weights; scores are uncalibrated."
        )

    if not reviewed_by_human:
        warnings.append("Pending human clinician review before sign-off.")
    return warnings


def validate_draft_report(
    report_text: str,
    modality: str = "X-Ray",
    has_weights: bool | None = None,
    reviewed_by_human: bool = False,
    ml_summary: object = None,
    clinical_history: str = "",
    **kwargs,
) -> list[str]:
    if has_weights is None:
        has_weights = bool(
            isinstance(ml_summary, dict) and ml_summary.get("using_custom_weights", False)
        )
    warnings = validate_report(
        report_text=report_text,
        modality=modality,
        has_weights=has_weights,
        reviewed_by_human=reviewed_by_human,
    )
    if not (clinical_history or "").strip():
        warnings.append("Missing clinical history context.")
    if isinstance(ml_summary, dict) and ml_summary.get("error"):
        warnings.append(f"ML summary warning: {ml_summary['error']}")
    return warnings
