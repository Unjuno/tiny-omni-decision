import json
from pathlib import Path


def test_subsevir_receipt_does_not_claim_training_or_quality_pass():
    path = (
        Path(__file__).parents[1]
        / "manifests"
        / "pretrained_reuse"
        / "subsevir-train-data-audit-20261210.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "DATA_RECEIVED_SPLIT_FROZEN_TRAIN_SMOKE_ONLY"
    limitations = manifest["known_limitations"]
    assert limitations["model_training_started"] is False
    assert limitations["evaluation_started"] is False
    assert manifest["train_smoke"]["sealed_audit_labels_requested"] is False
    assert limitations["source_archive_contains_test_archive"] is False
    assert limitations["split_specific_caches_required_before_training"] is True
    assert manifest["split"]["physical_storm_independence_verified"] is False
