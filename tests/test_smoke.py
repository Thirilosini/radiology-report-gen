def test_audit_block_contains_review_and_warnings():
    from export.report_exporter import build_audit_block

    block = build_audit_block(
        case_id="CASE-001",
        modality="X-Ray",
        model_version="cxr_resnet18_v1",
        review_status="Pending",
        warnings=["Pending human clinician review before sign-off."],
    )
    assert "CASE-001" in block
    assert "Pending" in block
    assert "cxr_resnet18_v1" in block