import hashlib
import json

from scripts.pretrained_reuse.select_inat_paired_asset_review_sample import (
    select_sample,
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _candidate_row(obs, split, taxon, observer, photo=None, sound=None):
    return {
        "observation_id": str(obs),
        "photo_id": photo or f"p{obs}",
        "sound_id": sound or f"s{obs}",
        "split": split,
        "taxon_id": taxon,
        "taxon_name": f"Species {taxon}",
        "observer_group_sha256": observer,
    }


def _inputs(tmp_path):
    candidate = tmp_path / "candidate"
    train = candidate / "train.jsonl"
    validation = candidate / "validation.jsonl"
    _write_jsonl(
        train,
        [
            _candidate_row(1, "train", 11, "observer-1"),
            _candidate_row(2, "train", 11, "observer-2"),
            _candidate_row(3, "train", 12, "observer-3"),
        ],
    )
    _write_jsonl(validation, [_candidate_row(4, "validation", 11, "heldout")])
    prior = tmp_path / "inat-prior" / "train.jsonl"
    _write_jsonl(prior, [{"observation_id": "1", "photo_id": "p1", "sound_id": "s1"}])
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "inventory_manifests": [
                    {"path": str(prior), "sha256": hashlib.sha256(prior.read_bytes()).hexdigest()}
                ]
            }
        ),
        encoding="utf-8",
    )
    taxa = tmp_path / "taxa.jsonl"
    _write_jsonl(
        taxa,
        [
            {"id": 11, "name": "Species A", "rank": "species", "ancestor_ids": [1]},
            {"id": 12, "name": "Species B", "rank": "species", "ancestor_ids": [2]},
            {"id": 1, "name": "Aves", "rank": "class", "ancestor_ids": []},
            {"id": 2, "name": "Mammalia", "rank": "class", "ancestor_ids": []},
        ],
    )
    return candidate, audit, taxa


def test_selects_clean_train_only_pairs_deterministically(tmp_path):
    candidate, audit, taxa = _inputs(tmp_path)

    first = select_sample(candidate, audit, taxa, seed=17, per_class=1)
    second = select_sample(candidate, audit, taxa, seed=17, per_class=1)

    assert first["selected_rows"] == second["selected_rows"]
    assert first["selected_counts_by_class"] == {"Aves": 1, "Mammalia": 1}
    assert all(row["observation_id"] != "1" for row in first["selected_rows"])
    assert first["validation_rows_used_for_exclusion_or_selection"] is False
    assert len({row["observer_group_sha256"] for row in first["selected_rows"]}) == 2


def test_sample_includes_rare_available_classes_without_duplication(tmp_path):
    candidate, audit, taxa = _inputs(tmp_path)

    result = select_sample(candidate, audit, taxa, seed=17, per_class=5)

    assert result["selected_counts_by_class"] == {"Aves": 1, "Mammalia": 1}
    assert len({row["photo_id"] for row in result["selected_rows"]}) == len(
        result["selected_rows"]
    )
    assert len({row["sound_id"] for row in result["selected_rows"]}) == len(
        result["selected_rows"]
    )
