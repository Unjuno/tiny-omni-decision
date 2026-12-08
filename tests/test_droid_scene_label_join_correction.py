import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_droid_scene_label_join_correction_is_aggregate_and_not_admitted():
    path = ROOT / "manifests/pretrained_reuse/droid-scene-label-join-audit-20261208.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    join = manifest["raw_metadata_sample_join"]
    admission = manifest["admission"]

    assert join["sample_rows_with_invalid_scene_id_minus_one"] == 49
    assert join["valid_scene_id_rows"] == 1999
    assert join["valid_scene_label_join_rows"] == 1778
    assert join["persisted_join_keys_or_raw_labels"] is False
    assert admission["physical_workspace_deduplication_verified"] is False
    assert admission["group_disjoint_split_verified"] is False
    assert admission["fit_admitted"] is False
