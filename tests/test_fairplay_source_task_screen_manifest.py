from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_fairplay_stays_unadmitted_until_task_and_group_gates_pass() -> None:
    path = ROOT / "manifests/pretrained_reuse/fairplay-source-task-screen-20261209.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "REVIEW_NOT_ADMITTED"
    assert manifest["source"]["dataset_license_claim"] == "CC-BY-4.0"
    assert manifest["metadata_audit"]["split1_unique_clip_ids"] == 1871
    assert manifest["metadata_audit"]["split1_pairwise_clip_id_overlap"] == 0
    assert manifest["metadata_audit"]["performer_group_disjointness"] == "UNKNOWN"
    assert manifest["gates"]["derived_decision_label_rule"] == "not_defined"
    assert (
        manifest["gates"]["audio_video_complementarity_for_decision_adaptation"]
        == "not_measured"
    )
    assert manifest["access"]["media_payload_downloaded"] is False
    assert manifest["access"]["model_or_gpu_used"] is False
    assert manifest["access"]["sealed_audit_accessed"] is False
