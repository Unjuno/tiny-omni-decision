import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_droid_scene_counts_distinguish_workspace_groups_from_collection_ids():
    path = ROOT / "manifests/pretrained_reuse/droid-source-data-screen-20261208.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    scale = manifest["publisher_scale_claims"]
    identity = manifest["identity_gate"]

    assert scale["consolidated_workspace_scenes"] == 564
    assert scale["collection_time_scene_ids"] == 2080
    assert identity["group_disjoint_split_verified"] is False
    probe = identity["metadata_only_join_probe"]
    assert probe["status"] == "PARTIAL_PASS_3_OF_4_TRAIN_EPISODES"
    assert probe["generation_pinned_raw_metadata_matches"] == 3
    assert probe["raw_metadata_not_found"] == 1
    assert probe["unique_lab_robot_building_groups_among_matches"] == 2
    assert probe["workspace_deduplication_verified"] is False
    assert "workspace-level duplicate grouping" in identity["admission_blocker"]
    assert "robot_serial" in identity["official_preprocessing_schema_has_raw_identity_fields"]
