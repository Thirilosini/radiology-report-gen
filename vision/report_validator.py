def validate_draft_report(report_text: str, ml_summary: dict | None, clinical_history: str = "") -> list[str]:
    warnings: list[str] = []
    lower_report = (report_text or "").lower()

    if "draft" not in lower_report and "clinician" not in lower_report:
        warnings.append("Report text does not explicitly reiterate preliminary/clinician-review status.")

    if ml_summary:
        top_label = str(ml_summary.get("top_label", "")).lower()
        conf = float(ml_summary.get("top_confidence", 0.0))

        if not ml_summary.get("using_custom_weights", False):
            warnings.append(
                "Classifier is running without custom trained weights (weights/cxr_resnet18.pt not found); treat ML scores as uncalibrated."
            )

        if "abnormality" in top_label or "consolidation" in top_label or "opacity" in top_label:
            if conf >= 0.60 and ("completely normal" in lower_report or "no acute abnormality" in lower_report):
                warnings.append(
                    f"Potential mismatch: Classifier flagged '{ml_summary.get('top_label')}' ({conf:.0%}), while the draft states normal/no abnormality."
                )

        if "normal" in top_label or "no finding" in top_label:
            if conf >= 0.60 and ("consolidation" in lower_report or "effusion" in lower_report or "pneumothorax" in lower_report):
                warnings.append(
                    f"Potential mismatch: Classifier favored '{ml_summary.get('top_label')}' ({conf:.0%}), while the draft mentions specific acute pathology terms."
                )

    if clinical_history and clinical_history.strip():
        indication_words = [w.strip(".,;:").lower() for w in clinical_history.split() if len(w) >= 5]
        if indication_words and not any(w in lower_report for w in indication_words[:6]):
            warnings.append("Clinical indication terms were not explicitly referenced in the draft report.")

    return warnings
