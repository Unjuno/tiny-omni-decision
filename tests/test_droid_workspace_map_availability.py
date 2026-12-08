import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_droid_scene_classification_is_not_a_workspace_identity_map():
    path = ROOT / "manifests/pretrained_reuse/droid-workspace-map-availability-20261208.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    source = manifest["source"]
    supplement = manifest["cited_supplement"]
    admission = manifest["admission"]

    assert source["tree_entries"] == 293
    assert source["matching_paths"] == 0
    assert source["schema_exports_collection_scene_id_only"] is True
    assert supplement["described_content"] == "scene type metadata classification"
    assert supplement["physical_workspace_deduplication_map_verified"] is False
    assert admission["workspace_identity_resolved"] is False
    assert admission["quality_fit_admitted"] is False
