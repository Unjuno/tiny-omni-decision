import csv
import hashlib
import json

import pytest

from scripts.pretrained_reuse import audit_open_images_rights_cohort_label_support as audit_module


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path, monkeypatch):
    rights_path = tmp_path / "rights.json"
    rights = {
        "id": "open-images-train-rights-pilot-100-20261208",
        "media_downloaded": False,
        "fit_admitted": False,
        "results": [
            {
                "ImageID": f"image-{index}",
                "result": "page_shows_cc_by_2" if index < 82 else "unavailable_landing_page",
            }
            for index in range(100)
        ],
    }
    rights_hash = _write(rights_path, rights)
    labels_path = tmp_path / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ImageID", "Source", "LabelName", "Confidence"])
        writer.writerows(
            [
                ["image-0", "verification", "/class-a", 1],
                ["image-1", "verification", "/class-a", 0],
                ["image-2", "verification", "/class-a", 1],
                ["image-3", "verification", "/class-a", 0],
                ["image-0", "verification", "/class-b", 1],
                ["image-82", "verification", "/class-a", 1],
                ["image-4", "crowdsource-verification", "/class-c", 1],
            ]
        )
    labels_hash = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    monkeypatch.setattr(audit_module, "RIGHTS_SHA256", rights_hash)
    monkeypatch.setattr(audit_module, "LABELS_SHA256", labels_hash)
    return rights_path, labels_path


def test_counts_only_human_verified_labels_for_displayed_license_subset(tmp_path, monkeypatch):
    result = audit_module.audit(*_fixture(tmp_path, monkeypatch))
    assert result["scope"]["pages_displaying_cc_by_2"] == 82
    assert result["label_support"]["verified_image_class_rows"] == 5
    assert result["label_support"]["classes_with_positive_and_negative_support"] == 1
    assert (
        result["label_support"][
            "classes_supporting_5_pos_and_5_neg_per_split_in_two_splits"
        ]
        == 0
    )
    assert result["scope"]["pixels_or_media_accessed"] is False
    assert result["scope"]["fitting_or_model_evaluation"] is False


def test_rejects_duplicate_image_class_rows(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    with paths[1].open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["image-0", "verification", "/class-a", 1])
    monkeypatch.setattr(audit_module, "LABELS_SHA256", audit_module._sha256(paths[1]))
    with pytest.raises(ValueError, match="duplicate verified image/class"):
        audit_module.audit(*paths)


def test_rejects_changed_or_media_admitted_rights_cohort(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    rights = json.loads(paths[0].read_text(encoding="utf-8"))
    rights["media_downloaded"] = True
    changed_hash = _write(paths[0], rights)
    monkeypatch.setattr(audit_module, "RIGHTS_SHA256", changed_hash)
    with pytest.raises(ValueError, match="unexpected rights cohort"):
        audit_module.audit(*paths)
