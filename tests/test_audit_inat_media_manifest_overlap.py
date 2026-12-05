import json

from scripts.pretrained_reuse.audit_inat_media_manifest_overlap import audit_overlap


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_overlap_audit_finds_ids_from_existing_media_manifests(tmp_path):
    candidate = tmp_path / "candidate"
    _write(
        candidate / "train.jsonl",
        [{"observation_id": "1", "photo_id": "p1", "sound_id": "s1"}],
    )
    _write(
        candidate / "validation.jsonl",
        [{"observation_id": "2", "photo_id": "p2", "sound_id": "s2"}],
    )
    inventory = tmp_path / "inventory"
    _write(
        inventory / "inat-old" / "train-media-manifest.jsonl",
        [
            {"observation_id": "1", "photo_id": "p1"},
            {"observation_id": "3", "photo_id": "p3"},
        ],
    )
    _write(
        inventory / "inat-old" / "validation-media-manifest.jsonl",
        [{"inat_observation_id": "4", "inat_photo_id": "p4"}],
    )
    _write(
        inventory / "inat-old" / "feature-rows.jsonl",
        [{"observation_id": "2", "photo_id": "p2", "feature_sha256": "ignored"}],
    )

    result = audit_overlap(candidate, [inventory])

    assert result["known_identity_counts"] == {
        "observation_id": 4,
        "photo_id": 4,
        "sound_id": 0,
    }
    assert result["overlap_counts"] == {
        "observation_id": 2,
        "photo_id": 2,
        "sound_id": 0,
    }
    assert len(result["inventory_manifests"]) == 3
    assert result["overlap_counts_by_inventory_kind"]["feature_rows"] == {
        "observation_id": 1,
        "photo_id": 1,
        "sound_id": 0,
    }


def test_overlap_audit_does_not_claim_unscanned_global_coverage(tmp_path):
    candidate = tmp_path / "candidate"
    _write(candidate / "train.jsonl", [{"observation_id": "1"}])
    _write(candidate / "validation.jsonl", [])

    result = audit_overlap(candidate, [tmp_path / "empty"])

    assert result["inventory_manifests"] == []
    assert "not a complete" in result["scope_limit"]


def test_candidate_train_and_validation_files_are_excluded_from_inventory(tmp_path):
    candidate = tmp_path / "inat-candidate"
    _write(candidate / "train.jsonl", [{"observation_id": "1", "sound_id": "s1"}])
    _write(candidate / "validation.jsonl", [{"observation_id": "2", "sound_id": "s2"}])

    result = audit_overlap(candidate, [tmp_path])

    assert result["inventory_manifests"] == []
    assert result["overlap_counts"] == {
        "observation_id": 0,
        "photo_id": 0,
        "sound_id": 0,
    }


def test_prior_metadata_screen_overlap_is_counted_separately(tmp_path):
    candidate = tmp_path / "inat-candidate"
    _write(candidate / "train.jsonl", [{"observation_id": "1", "sound_id": "s1"}])
    _write(candidate / "validation.jsonl", [{"observation_id": "2", "sound_id": "s2"}])
    prior_screen = tmp_path / "inat-prior-screen"
    _write(
        prior_screen / "train.jsonl",
        [{"observation_id": "1", "sound_id": "s1"}],
    )
    _write(
        prior_screen / "validation.jsonl",
        [{"observation_id": "3", "sound_id": "s3"}],
    )

    result = audit_overlap(candidate, [tmp_path])

    assert result["overlap_counts"]["observation_id"] == 1
    assert result["overlap_counts"]["sound_id"] == 1
    assert result["overlap_counts_by_inventory_kind"]["prior_screen_rows"][
        "observation_id"
    ] == 1
