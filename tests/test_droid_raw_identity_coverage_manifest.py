import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_droid_raw_identity_sample_is_not_misrepresented_as_a_split_or_fit():
    path = ROOT / "manifests/pretrained_reuse/droid-raw-identity-coverage-20261208.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    sample = manifest["sampling"]
    safety = manifest["data_safety"]
    admission = manifest["admission"]
    assert sample["sampled_metadata_records"] == 2048
    assert sample["generation_pinned_records"] == sample["sampled_metadata_records"]
    assert sample["gcs_md5_match_records"] == sample["sampled_metadata_records"]
    assert safety["sample_is_a_split"] is False
    assert safety["validation_test_or_sealed_audit_accessed"] is False
    assert admission["fit_admitted"] is False
    assert admission["workspace_deduplication_verified"] is False
    assert admission["task_semantics_reviewed"] is False
