import json
from pathlib import Path


def test_input_map_is_train_calibrated_and_has_ablation_controls():
    path = (
        Path(__file__).parents[1]
        / "manifests"
        / "pretrained_reuse"
        / "subsevir-dinov2-input-map-20261211.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["sampled_events"] == 512
    assert manifest["labels_read"] is False
    assert manifest["validation_or_audit_values_read"] is False
    assert set(manifest["views"]) == {"satellite_only", "radar_only", "combined"}
    assert manifest["task_quality_evaluated"] is False
