import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_droid_scene_labels_do_not_close_workspace_split_gate():
    path = ROOT / "manifests/pretrained_reuse/droid-scene-label-join-audit-20261208.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    table = manifest["classification_table"]
    join = manifest["raw_metadata_sample_join"]
    admission = manifest["admission"]
    assert table["rows"] == table["unique_scene_ids"] == 2080
    assert table["invalid_sentinel_rows"] == 1
    assert join["joined_rows"] + join["unjoined_rows"] == join["sample_records"]
    assert join["persisted_join_keys_or_raw_labels"] is False
    assert admission["physical_workspace_deduplication_verified"] is False
    assert admission["group_disjoint_split_verified"] is False
    assert admission["fit_admitted"] is False
