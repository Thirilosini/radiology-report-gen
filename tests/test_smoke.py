from pathlib import Path
from vision.report_validator import validate_report


def test_validator_flags_missing_sections_and_review():
    draft = "Impression: Normal study."
    issues = validate_report(draft, modality="X-Ray", has_weights=False, reviewed_by_human=False)
    assert any("Technique" in w for w in issues)
    assert any("Findings" in w for w in issues)
    assert any("checkpoint" in w.lower() for w in issues)
    assert any("review" in w.lower() for w in issues)


def test_repo_core_files_exist():
    for rel in ("app.py", "requirements.txt", "vision/report_validator.py"):
        assert Path(rel).exists()