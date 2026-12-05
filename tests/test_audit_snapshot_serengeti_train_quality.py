import csv
import hashlib
import json

import pytest

from scripts.pretrained_reuse import audit_snapshot_serengeti_train_quality as audit


def _write_csv(path, fields, rows):
    if {"NumVotes", "Evenness"}.issubset(fields):
        fields = [
            *fields,
            "NumImages",
            "LocationX",
            "LocationY",
            "Count",
            *audit.BEHAVIOR_COLUMNS,
        ]
        for row in rows:
            row.setdefault("NumImages", "1")
            row.setdefault("LocationX", "1000")
            row.setdefault("LocationY", "1000")
            row.setdefault("Count", "1")
            for name in audit.BEHAVIOR_COLUMNS:
                row.setdefault(name, "0")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_split_requires_hash_bound_disjoint_site_ids(tmp_path, monkeypatch):
    description = "Train/val splits for Snapshot Serengeti camera trap data (seasons 1-6)"
    payload = json.dumps(
        {"info": {"description": description}, "splits": {"train": ["A1"], "val": ["B1"]}}
    ).encode()
    split = tmp_path / "split.json"
    split.write_bytes(payload)
    monkeypatch.setattr(audit, "SPLIT_SHA256", hashlib.sha256(payload).hexdigest())

    assert audit._read_site_split(split) == ({"A1"}, {"B1"})

    payload = json.dumps(
        {"info": {"description": description}, "splits": {"train": ["A1"], "val": ["A1"]}}
    ).encode()
    split.write_bytes(payload)
    monkeypatch.setattr(audit, "SPLIT_SHA256", hashlib.sha256(payload).hexdigest())
    with pytest.raises(ValueError, match="overlapping"):
        audit._read_site_split(split)


def test_consensus_rejects_event_crossing_site_or_inconsistent_species_count(tmp_path, monkeypatch):
    path = tmp_path / "consensus.csv"
    fields = [
        "CaptureEventID",
        "SiteID",
        "NumSpecies",
        "Species",
        "NumClassifications",
        "NumVotes",
        "Evenness",
    ]
    rows = [
        {
            "CaptureEventID": "e1",
            "SiteID": "A1",
            "NumSpecies": "2",
            "Species": "zebra",
            "NumClassifications": "10",
            "NumVotes": "8",
            "Evenness": "0.2",
        },
        {
            "CaptureEventID": "e1",
            "SiteID": "A1",
            "NumSpecies": "2",
            "Species": "wildebeest",
            "NumClassifications": "10",
            "NumVotes": "7",
            "Evenness": "0.2",
        },
    ]
    _write_csv(path, fields, rows)
    monkeypatch.setattr(audit, "CONSENSUS_MD5", hashlib.md5(path.read_bytes()).hexdigest())
    events = audit._read_consensus(path, {"A1": "train", "B1": "validation"})
    assert events["e1"]["species"] == {"zebra", "wildebeest"}
    assert events["e1"]["locations"] == {(1000.0, 1000.0)}

    rows[1]["SiteID"] = "B1"
    _write_csv(path, fields, rows)
    monkeypatch.setattr(audit, "CONSENSUS_MD5", hashlib.md5(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="identity/NumSpecies conflict"):
        audit._read_consensus(path, {"A1": "train", "B1": "validation"})

    rows[1]["SiteID"] = "A1"
    rows[1]["LocationX"] = "1100"
    _write_csv(path, fields, rows)
    monkeypatch.setattr(audit, "CONSENSUS_MD5", hashlib.md5(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="inconsistent site coordinates"):
        audit._read_consensus(path, {"A1": "train", "B1": "validation"})


def test_expert_audit_preserves_multilabel_targets_and_treats_impossible_separately(
    tmp_path, monkeypatch
):
    consensus = tmp_path / "consensus.csv"
    _write_csv(
        consensus,
        [
            "CaptureEventID",
            "SiteID",
            "NumSpecies",
            "Species",
            "NumClassifications",
            "NumVotes",
            "Evenness",
        ],
        [
            {
                "CaptureEventID": "e1",
                "SiteID": "A1",
                "NumSpecies": "2",
                "Species": "zebra",
                "NumClassifications": "10",
                "NumVotes": "8",
                "Evenness": "0.2",
                "Count": "4",
                "Standing": "0.5",
            },
            {
                "CaptureEventID": "e1",
                "SiteID": "A1",
                "NumSpecies": "2",
                "Species": "wildebeest",
                "NumClassifications": "10",
                "NumVotes": "7",
                "Evenness": "0.2",
                "Count": "2",
            },
            {
                "CaptureEventID": "e2",
                "SiteID": "B1",
                "NumSpecies": "1",
                "Species": "zebra",
                "NumClassifications": "9",
                "NumVotes": "6",
                "Evenness": "0.5",
            },
        ],
    )
    monkeypatch.setattr(audit, "CONSENSUS_MD5", hashlib.md5(consensus.read_bytes()).hexdigest())
    events = audit._read_consensus(consensus, {"A1": "train", "B1": "validation"})
    gold = tmp_path / "gold.csv"
    _write_csv(
        gold,
        ["CaptureEventID", "NumSpecies", "Species", "Count"],
        [
            {"CaptureEventID": "e1", "NumSpecies": "2", "Species": "zebra", "Count": "4"},
            {"CaptureEventID": "e1", "NumSpecies": "2", "Species": "wildebeest", "Count": "3"},
            {"CaptureEventID": "e2", "NumSpecies": "1", "Species": "impossible", "Count": ""},
            {"CaptureEventID": "e3", "NumSpecies": "1", "Species": "buffalo", "Count": "1"},
        ],
    )
    monkeypatch.setattr(audit, "GOLD_MD5", hashlib.md5(gold.read_bytes()).hexdigest())
    expert = audit._read_gold(gold)
    images = tmp_path / "all_images.csv"
    _write_csv(
        images,
        ["CaptureEventID", "URL_Info"],
        [
            {"CaptureEventID": "e1", "URL_Info": "S1/A1/A1_R1/S1_A1_R1_PICT001.JPG"},
            {"CaptureEventID": "e2", "URL_Info": "S1/B1/B1_R1/S1_B1_R1_PICT001.JPG"},
            {"CaptureEventID": "e3", "URL_Info": "S1/A1/A1_R1/S1_A1_R1_PICT002.JPG"},
        ],
    )
    monkeypatch.setattr(audit, "ALL_IMAGES_MD5", hashlib.md5(images.read_bytes()).hexdigest())
    audit._map_gold_sites(images, expert, {"A1": "train", "B1": "validation"})

    train = audit._summarize_split("train", events, expert)
    validation = audit._summarize_split("validation", events, expert)
    assert train["expert_events_with_consensus_exact_match_excluding_impossible"] == 1
    assert train["events_by_number_of_species"] == {"2": 1}
    assert train["expert_gold_events_missing_consensus"] == 1
    assert validation["expert_impossible_events"] == 1
    assert validation["expert_events_compared_excluding_impossible"] == 0
    assert train["behavior_consensus_fraction_support"]["Standing"]["mean_fraction"] == 0.25
    assert train["expert_count_bin_agreement"]["exact_bin_accuracy"] == 0.5
    assert train["expert_count_bin_agreement"]["within_one_ordinal_bin_accuracy"] == 1.0
