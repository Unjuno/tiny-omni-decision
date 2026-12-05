import csv
import hashlib
import io
import zipfile

import pytest

from scripts.pretrained_reuse import audit_muvs_train_metadata as audit


def _train_fragment_csv(event: str) -> str:
    fields = [
        "sport_genre",
        "event_id",
        "camera_id",
        "period",
        "fragment_id",
        "ActiveCameras",
        *audit.SENSOR_COLUMNS,
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for camera in ("cam_a", "cam_b"):
        writer.writerow(
            {
                "sport_genre": "basketball",
                "event_id": event,
                "camera_id": camera,
                "period": "2",
                "fragment_id": f"1_cam_{camera}",
                "ActiveCameras": "2",
            }
        )
    return output.getvalue()


def _train_annotation_csv(event: str) -> str:
    return (
        "dataset_type,event,period,fragment_number,camera_selected,offsets\n"
        f'train,{event}_filtered,2,1,cam_a,"{{""cam_a"": 5.4, ""cam_b"": 1.2}}"\n'
    )


def _archive(tmp_path):
    path = tmp_path / "muvs.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data/fragments/train/e_train_FRAGMENTS.csv", _train_fragment_csv("e_train"))
        zf.writestr("data/fragments/test/e_test_FRAGMENTS.csv", "NOT A PARSEABLE TEST CSV\n")
        zf.writestr("data/annotations/e_train_ANNOTATIONS.csv", _train_annotation_csv("e_train"))
        zf.writestr(
            "data/annotations/e_test_ANNOTATIONS.csv", "SEALED TEST LABELS MUST NOT BE READ\n"
        )
    digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    return path, digest


def test_train_preflight_never_opens_test_member_contents(tmp_path, monkeypatch):
    archive, md5 = _archive(tmp_path)
    monkeypatch.setattr(audit, "EXPECTED_MD5", md5)

    result = audit.audit_archive(archive)

    assert result["split"]["train_event_count"] == 1
    assert result["split"]["test_event_ids_only"] == ["e_test"]
    assert result["train_only"]["annotation_rows"] == 1
    assert result["train_only"]["matched_annotation_fragments"] == 1
    assert result["train_only"]["candidate_set_mismatches"] == 0


def test_preflight_fails_closed_on_archive_hash_mismatch(tmp_path, monkeypatch):
    archive, _ = _archive(tmp_path)
    monkeypatch.setattr(audit, "EXPECTED_MD5", "0" * 32)

    with pytest.raises(ValueError, match="MD5"):
        audit.audit_archive(archive)


def test_preflight_rejects_missing_train_annotation(tmp_path, monkeypatch):
    archive = tmp_path / "missing-train-annotation.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data/fragments/train/e_train_FRAGMENTS.csv", _train_fragment_csv("e_train"))
        zf.writestr("data/fragments/test/e_test_FRAGMENTS.csv", "NOT A PARSEABLE TEST CSV\n")
    md5 = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    monkeypatch.setattr(audit, "EXPECTED_MD5", md5)

    with pytest.raises(ValueError, match="missing train-event annotation file"):
        audit.audit_archive(archive)
