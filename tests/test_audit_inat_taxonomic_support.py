import json

import pytest

from scripts.pretrained_reuse.audit_inat_taxonomic_support import summarize_support


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _row(observation_id, split, taxon_id, observer):
    return {
        "observation_id": str(observation_id),
        "split": split,
        "taxon_id": taxon_id,
        "observer_group_sha256": observer,
    }


def test_taxonomic_support_counts_unique_observer_groups_and_preserves_all_rows(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    taxa = tmp_path / "taxa.jsonl"
    _write_jsonl(train, [_row(1, "train", 11, "a"), _row(2, "train", 12, "a")])
    _write_jsonl(
        validation,
        [_row(3, "validation", 11, "b"), _row(4, "validation", 12, "c")],
    )
    _write_jsonl(
        taxa,
        [
            {"id": 11, "name": "Species A", "rank": "species", "ancestor_ids": [3, 4, 5]},
            {"id": 12, "name": "Species B", "rank": "species", "ancestor_ids": [3, 4, 6]},
            {"id": 3, "name": "Aves", "rank": "class", "ancestor_ids": []},
            {"id": 4, "name": "Order A", "rank": "order", "ancestor_ids": []},
            {"id": 5, "name": "Family A", "rank": "family", "ancestor_ids": []},
            {"id": 6, "name": "Family B", "rank": "family", "ancestor_ids": []},
        ],
    )

    result = summarize_support(train, validation, taxa)

    assert result["train_rows"] == 2
    assert result["validation_rows"] == 2
    assert result["ranks"]["class"]["labels"][0] == {
        "label": "Aves",
        "train_rows": 2,
        "validation_rows": 2,
        "train_groups": 1,
        "validation_groups": 2,
    }
    assert result["ranks"]["class"]["labels_with_at_least_5_groups_in_each_split"] == 0


def test_taxonomic_support_fails_when_observer_group_crosses_splits(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    taxa = tmp_path / "taxa.jsonl"
    _write_jsonl(train, [_row(1, "train", 11, "same-observer")])
    _write_jsonl(validation, [_row(2, "validation", 11, "same-observer")])
    _write_jsonl(
        taxa,
        [
            {"id": 11, "name": "Species A", "rank": "species", "ancestor_ids": [3, 4, 5]},
            {"id": 3, "name": "Aves", "rank": "class", "ancestor_ids": []},
            {"id": 4, "name": "Order A", "rank": "order", "ancestor_ids": []},
            {"id": 5, "name": "Family A", "rank": "family", "ancestor_ids": []},
        ],
    )

    with pytest.raises(ValueError, match="observer groups cross splits"):
        summarize_support(train, validation, taxa)
