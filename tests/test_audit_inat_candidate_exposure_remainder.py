import hashlib
import json

import pytest

from scripts.pretrained_reuse.audit_inat_candidate_exposure_remainder import (
    audit_remainder,
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _row(obs, photo, sound, split, taxon, observer):
    return {
        "observation_id": obs,
        "photo_id": photo,
        "sound_id": sound,
        "split": split,
        "taxon_id": taxon,
        "observer_group_sha256": observer,
    }


def test_excludes_prior_ids_and_counts_remaining_independent_groups(tmp_path):
    candidate = tmp_path / "candidate"
    train_rows = [
        _row("old-obs", "old-photo", "old-sound", "train", 11, "g1"),
        _row("new-obs", "new-photo", "new-sound", "train", 11, "g2"),
    ]
    validation_rows = [
        _row("val-obs", "val-photo", "val-sound", "validation", 11, "g3")
    ]
    _write_jsonl(candidate / "train.jsonl", train_rows)
    _write_jsonl(candidate / "validation.jsonl", validation_rows)
    inventory = tmp_path / "inat-prior" / "train.jsonl"
    _write_jsonl(
        inventory,
        [
            {
                "observation_id": "old-obs",
                "photo_id": "old-photo",
                "sound_id": "old-sound",
            }
        ],
    )
    audit_summary = tmp_path / "overlap-summary.json"
    audit_summary.write_text(
        json.dumps(
            {
                "inventory_manifests": [
                    {
                        "path": str(inventory),
                        "sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
                    }
                ],
                "known_identity_counts": {
                    "observation_id": 1,
                    "photo_id": 1,
                    "sound_id": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    taxa = tmp_path / "taxa.jsonl"
    _write_jsonl(
        taxa,
        [
            {"id": 11, "name": "Species A", "rank": "species", "ancestor_ids": [3]},
            {"id": 3, "name": "Aves", "rank": "class", "ancestor_ids": []},
        ],
    )

    result = audit_remainder(candidate, audit_summary, taxa)

    train = result["candidate_split_manifests"]["train"]
    assert train["excluded_any_known_identity_rows"] == 1
    assert train["remaining_rows"] == 1
    assert train["remaining_unique_observer_groups"] == 1
    assert train["remaining_by_class"]["Aves"]["observer_groups"] == 1
    assert result["candidate_split_manifests"]["validation"]["remaining_rows"] == 1


def test_fails_closed_on_candidate_observer_cross_split(tmp_path):
    candidate = tmp_path / "candidate"
    _write_jsonl(candidate / "train.jsonl", [_row("1", "p1", "s1", "train", 11, "same")])
    _write_jsonl(candidate / "validation.jsonl", [_row("2", "p2", "s2", "validation", 11, "same")])
    audit_summary = tmp_path / "empty-audit.json"
    audit_summary.write_text(json.dumps({"inventory_manifests": [], "known_identity_counts": {}}))
    taxa = tmp_path / "taxa.jsonl"
    _write_jsonl(taxa, [{"id": 11, "name": "Aves", "rank": "class", "ancestor_ids": []}])

    with pytest.raises(ValueError, match="observer groups cross splits"):
        audit_remainder(candidate, audit_summary, taxa)
