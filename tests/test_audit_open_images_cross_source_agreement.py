import csv
import hashlib

import pytest

from scripts.pretrained_reuse.audit_open_images_cross_source_agreement import audit


def _write_labels(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["ImageID", "Source", "LabelName", "Confidence"])
        writer.writeheader()
        writer.writerows(rows)


def test_audit_matches_exact_image_class_and_keeps_conflicts_separate(tmp_path):
    path = tmp_path / "labels.csv"
    _write_labels(
        path,
        [
            {"ImageID": "a", "Source": "verification", "LabelName": "/m/cat", "Confidence": "0"},
            {
                "ImageID": "a",
                "Source": "crowdsource-verification",
                "LabelName": "/m/cat",
                "Confidence": "0",
            },
            {"ImageID": "b", "Source": "verification", "LabelName": "/m/cat", "Confidence": "1"},
            {
                "ImageID": "b",
                "Source": "crowdsource-verification",
                "LabelName": "/m/cat",
                "Confidence": "0",
            },
            {"ImageID": "c", "Source": "verification", "LabelName": "/m/dog", "Confidence": "0"},
            {
                "ImageID": "c",
                "Source": "crowdsource-verification",
                "LabelName": "/m/dog",
                "Confidence": "0",
            },
            {
                "ImageID": "c",
                "Source": "crowdsource-verification",
                "LabelName": "/m/dog",
                "Confidence": "1",
            },
            {"ImageID": "d", "Source": "verification", "LabelName": "/m/dog", "Confidence": "0"},
            {"ImageID": "d", "Source": "verification", "LabelName": "/m/dog", "Confidence": "1"},
            {
                "ImageID": "d",
                "Source": "crowdsource-verification",
                "LabelName": "/m/dog",
                "Confidence": "1",
            },
            {"ImageID": "a", "Source": "machine", "LabelName": "/m/dog", "Confidence": "0.9"},
        ],
    )

    result = audit(path)

    assert result["source_pair_counts"]["verification_pairs_overlapping_crowdsource"] == 4
    assert result["overlap_pair_outcomes"] == {
        "crowd_conflict": 1,
        "inhouse_conflict": 1,
        "unanimous_agreement": 1,
        "unanimous_disagreement": 1,
    }
    assert result["crowd_votes_against_unambiguous_inhouse"] == {
        "agree": 2,
        "disagree": 2,
        "total": 4,
    }
    assert result["source_row_counts"]["machine"] == 1


def test_audit_checks_expected_hash_and_rejects_fractional_human_labels(tmp_path):
    path = tmp_path / "labels.csv"
    _write_labels(
        path,
        [{"ImageID": "a", "Source": "verification", "LabelName": "/m/cat", "Confidence": "0"}],
    )
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit(path, expected)["input"]["sha256"] == expected
    with pytest.raises(ValueError, match="SHA-256"):
        audit(path, "0" * 64)

    _write_labels(
        path,
        [
            {
                "ImageID": "a",
                "Source": "crowdsource-verification",
                "LabelName": "/m/cat",
                "Confidence": "0.5",
            }
        ],
    )
    with pytest.raises(ValueError, match="binary confidence"):
        audit(path)
