import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_sevir_candidate_remains_unadmitted_until_data_quality_gates_pass():
    path = ROOT / "manifests/pretrained_reuse/sevir-image-sensor-source-screen-20261210.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "REVIEW_NOT_ADMITTED"
    assert manifest["source"]["revision"] == "eb061805d61daba07572da4753a165b0ad64d5c3"
    assert manifest["source"]["catalog_sha256"] == (
        "3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57"
    )
    assert manifest["source"]["license_status"] == "ALLOW_PER_DATASET_SPECIFIC_OPEN_DATA_LISTING"
    assert "https://registry.opendata.aws/sevir/" in manifest["sources"]

    assert manifest["admission"]["fit_admitted"] is False
    assert manifest["admission"]["independent_groups_verified"] is False
    assert manifest["admission"]["label_quality_verified"] is False
    assert manifest["admission"]["media_or_hdf5_opened"] is False
    assert manifest["admission"]["sealed_audit_accessed"] is False
