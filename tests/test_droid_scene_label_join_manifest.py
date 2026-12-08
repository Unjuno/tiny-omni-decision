import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_droid_scene_labels_do_not_close_workspace_split_gate():
    path = ROOT / "manifests/pretrained_reuse/droid-scene-label-join-audit-20261208.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    table = manifest["classification_table"]
    join = manifest["raw_metadata_sample_join"]
    admission = manifest["admission"]
    assert table["rows"] == table["unique_integer_keys_including_sentinel"] == 2080
    assert table["valid_scene_ids"] == 2079
    assert table["invalid_sentinel_rows"] == 1
    assert (
        join["raw_key_matches_including_any_invalid_sentinel"]
        + join["raw_key_nonmatches"]
        == join["sample_records"]
    )
    assert join["sample_rows_with_invalid_scene_id_minus_one"] == 49
    assert join["valid_scene_id_rows"] == 1999
    assert join["valid_scene_label_join_rows"] == 1778
    assert join["valid_scene_label_join_rate"] == 1778 / 1999
    assert join["valid_scene_label_join_rate_of_all_sample_rows"] == 1778 / 2048
    assert join["persisted_join_keys_or_raw_labels"] is False
    assert admission["physical_workspace_deduplication_verified"] is False
    assert admission["group_disjoint_split_verified"] is False
    assert admission["fit_admitted"] is False
