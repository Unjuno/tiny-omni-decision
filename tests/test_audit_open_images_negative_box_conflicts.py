import csv
import hashlib

from scripts.pretrained_reuse.audit_open_images_negative_box_conflicts import audit


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_audit_counts_only_exact_train_negative_box_matches(tmp_path):
    labels = tmp_path / "labels.csv"
    boxes = tmp_path / "boxes.csv"
    _write_csv(
        labels,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [
            {"ImageID": "i1", "Source": "verification", "LabelName": "/m/cat", "Confidence": "0"},
            {"ImageID": "i2", "Source": "verification", "LabelName": "/m/cat", "Confidence": "0"},
            {"ImageID": "i1", "Source": "verification", "LabelName": "/m/dog", "Confidence": "1"},
            {
                "ImageID": "i1",
                "Source": "crowdsource-verification",
                "LabelName": "/m/cat",
                "Confidence": "1",
            },
        ],
    )
    _write_csv(
        boxes,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [
            {"ImageID": "i1", "Source": "xclick", "LabelName": "/m/cat", "Confidence": "1"},
            {"ImageID": "i1", "Source": "activemil", "LabelName": "/m/cat", "Confidence": "1"},
            {"ImageID": "i2", "Source": "machine", "LabelName": "/m/cat", "Confidence": "1"},
            {"ImageID": "i1", "Source": "xclick", "LabelName": "/m/dog", "Confidence": "1"},
        ],
    )

    result = audit(labels, boxes)

    assert result["scope"] == {
        "explicit_inhouse_negative_unique_image_class_pairs": 2,
        "negative_pairs_with_boxes_by_source": {"activemil": 1, "xclick": 1},
        "negative_pairs_with_any_human_box": 1,
        "explicit_inhouse_positive_unique_image_class_pairs": 1,
        "positive_pairs_with_boxes_by_source": {"activemil": 0, "xclick": 1},
        "positive_pairs_with_any_human_box": 1,
        "contradictory_box_rows_by_source": {"activemil": 1, "xclick": 1},
    }
    assert result["per_class"]["/m/cat"] == {
        "explicit_inhouse_negative_pairs": 2,
        "negative_pairs_with_human_box": 1,
        "negative_box_fraction": 0.5,
        "explicit_inhouse_positive_pairs": 0,
        "positive_pairs_with_human_box": 0,
        "positive_box_fraction": None,
    }
    assert result["per_class"]["/m/dog"]["positive_pairs_with_human_box"] == 1


def test_audit_fails_closed_on_input_hash_mismatch(tmp_path):
    labels = tmp_path / "labels.csv"
    boxes = tmp_path / "boxes.csv"
    _write_csv(
        labels,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [{"ImageID": "i1", "Source": "verification", "LabelName": "/m/cat", "Confidence": "0"}],
    )
    _write_csv(
        boxes,
        ["ImageID", "Source", "LabelName", "Confidence"],
        [],
    )
    box_hash = hashlib.sha256(boxes.read_bytes()).hexdigest()
    try:
        audit(labels, boxes, "0" * 64, box_hash)
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("expected pinned hash mismatch to fail")
