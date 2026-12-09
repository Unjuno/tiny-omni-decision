import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_av_syncbench_remains_unadmitted_until_dataset_rights_and_identity_pass():
    path = ROOT / "manifests/pretrained_reuse/av-syncbench-source-data-screen-20261209.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "REVIEW_NOT_ADMITTED"
    source = manifest["source"]
    assert source["official_repository_revision"] == "82e13536074377b71a51d81b2f5559a43cf4a122"
    assert source["reported_clip_count"] == 3269
    assert source["reported_challenge_sample_count"] == 38390
    assert source["modelscope_revision"] == "UNKNOWN"
    assert source["project_scope_claim"] == "evaluation only; no training/fine-tuning"

    gates = manifest["gates"]
    assert gates["authoritative_dataset_license"] == "unknown"
    assert gates["underlying_media_rights"] == "unresolved"
    assert gates["parent_source_identity"] == "not established"

    access = manifest["access"]
    assert access["dataset_rows_accessed"] is False
    assert access["media_accessed"] is False
    assert access["model_or_gpu_used"] is False
