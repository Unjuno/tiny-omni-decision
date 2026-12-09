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


def test_fairplay_pseudobinaural_splits_are_clip_disjoint_but_not_decision_admitted() -> None:
    path = (
        ROOT
        / "manifests/pretrained_reuse/fairplay-pseudobinaural-group-split-audit-20261209.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "SPLIT_METADATA_VERIFIED_SCENE_GROUPING_AUTHOR_REPORTED"
    assert manifest["official_fairplay_split1_id_crosscheck"]["extra_or_missing_ids"] == 0
    partitions = manifest["partitions"]
    assert partitions["per_split_counts"] == {
        "train": 1497,
        "validation": 187,
        "test": 187,
    }
    assert partitions["cross_partition_clip_id_overlap_per_split"] == 0
    assert partitions["union_per_split"] == 1871
    assert len(partitions["splits"]) == 5
    for split in partitions["splits"]:
        assert set(split) == {"split", "train", "validation", "test"}
        for partition in ("train", "validation", "test"):
            metadata = split[partition]
            assert metadata["bytes"] > 0
            assert len(metadata["sha256"]) == 64
    assert manifest["remaining_data_gates"]["performer_or_session_disjointness"] == "UNKNOWN"
    assert manifest["remaining_data_gates"]["native_typed_decision_labels"] == "absent"
    assert manifest["access"]["audio_video_media_downloaded"] is False
