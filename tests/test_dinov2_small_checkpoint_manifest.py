import json
from pathlib import Path


def test_dinov2_checkpoint_manifest_is_pinned_and_does_not_claim_quality():
    path = (
        Path(__file__).parents[1]
        / "manifests"
        / "pretrained_reuse"
        / "dinov2-small-checkpoint-audit-20261211.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "PASS_PINNED_CPU_CHECKPOINT_FORWARD"
    assert manifest["checkpoint"]["sha256"] == (
        "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
    )
    assert manifest["architecture"]["encoder_plus_binary_readout_parameters"] == 22057346
    assert manifest["subsevir_task_quality_evaluated"] is False
