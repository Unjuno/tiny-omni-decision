import json
from pathlib import Path


def test_publisher_split_manifest_records_data_gates_and_no_quality_claim():
    path = (
        Path(__file__).parents[1]
        / "manifests"
        / "pretrained_reuse"
        / "subsevir-publisher-split-integrity-20261211.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["publisher_partitions"]["grouping"]["cross_partition_groups"] == 0
    assert manifest["publisher_train_label_integrity"]["frame_mask_label_mismatches"] == 0
    assert manifest["publisher_partitions"]["validation"]["incomplete_events"] == 87
    assert manifest["validation_values_loaded"] is False
    assert manifest["model_training_started"] is False
    assert manifest["test_partition_received"] is False
    assert manifest["abandoned_internal_split"]["chunks_without_internal_sealed_audit_ids"] == 0
