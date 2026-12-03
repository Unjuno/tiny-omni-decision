import hashlib
import json
import zipfile

import pytest

import scripts.pretrained_reuse.screen_tocada_metadata as screen_module
from scripts.pretrained_reuse.screen_tocada_metadata import (
    EXPECTED_ARCHIVES,
    classify_audio_object_links,
    parse_audio_annotations,
    validate_record,
)


def test_parse_audio_annotations_preserves_and_flags_reversed_rows():
    text = (
        "0.0\t1.5\tMOTOR\n130.073\t39.105\tMOTOR\n"
        "invalid\t2.0\tHORN\n3.0\t2.0\tBAD\n"
        "\n4.0\t5.0\tDOOR SLAM\n"
    )
    parsed = parse_audio_annotations(text)
    assert parsed["annotation_rows"] == 5
    assert len(parsed["valid_events"]) == 2
    assert parsed["reversed_intervals"] == 2
    assert parsed["invalid_timestamp_rows"] == 1
    assert parsed["malformed_rows"] == 0
    assert parsed["labels"] == {"MOTOR": 2, "HORN": 1, "BAD": 1, "DOOR SLAM": 1}


def test_audio_object_ids_must_resolve_to_visual_track_ids():
    result = classify_audio_object_links(
        [
            {"id": [7], "category": "MOTOR"},
            {"id": 10, "category": "MOTOR"},
            {"id": [], "category": "MOTOR"},
            {"category": "HORN"},
        ],
        [{"id": 7}, {"id": 10}],
    )
    assert result == {"linked": 2, "empty_id": 2, "unresolved_id": 0}


def test_audio_object_unresolved_ids_are_counted():
    result = classify_audio_object_links(
        [{"id": [99]}, None],
        [{"id": 7}],
    )
    assert result == {"linked": 0, "empty_id": 0, "unresolved_id": 2}


def test_validate_record_fails_closed_on_wrong_version_license_or_file_hash():
    record = {
        "id": 3697806,
        "metadata": {
            "doi": "10.5281/zenodo.3697806",
            "version": "2.0.0",
            "license": {"id": "cc-by-4.0"},
        },
        "files": [
            {"key": name, "size": size, "checksum": f"md5:{md5}"}
            for name, (size, md5, _kind) in EXPECTED_ARCHIVES.items()
        ],
    }
    assert validate_record(record)["license"] == "cc-by-4.0"
    record["files"][0]["checksum"] = "md5:bad"
    with pytest.raises(ValueError, match="metadata differs"):
        validate_record(record)


def test_screen_counts_raw_and_valid_intervals_without_loading_media(tmp_path, monkeypatch):
    members = {
        "Scenario1AudioAnnotations.zip": {
            "F1C1.txt": "0.0\t1.0\tMOTOR\n2.0\t1.0\tDOOR\n"
        },
        "Scenario1VideoAnnotations.zip": {
            "bboxF1C1.json": json.dumps({"visualObj": [], "audioObj": []})
        },
        "Scenario2AudioAnnotations.zip": {},
        "Scenario2VideoAnnotations.zip": {},
    }
    expected_archives = {}
    record_files = []
    for name, archive_members in members.items():
        archive_path = tmp_path / name
        with zipfile.ZipFile(archive_path, "w") as archive:
            for member_name, contents in archive_members.items():
                archive.writestr(member_name, contents)
        data = archive_path.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        kind = "audio" if "Audio" in name else "video"
        expected_archives[name] = (len(data), md5, kind)
        record_files.append(
            {"key": name, "size": len(data), "checksum": f"md5:{md5}"}
        )

    record = {
        "id": 3697806,
        "metadata": {
            "doi": "10.5281/zenodo.3697806",
            "version": "2.0.0",
            "license": {"id": "cc-by-4.0"},
        },
        "files": record_files,
    }
    api_record = tmp_path / "record.json"
    api_record.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(screen_module, "EXPECTED_ARCHIVES", expected_archives)

    result = screen_module.screen(tmp_path, api_record)
    f1 = result["scenario_summary"]["F1"]
    assert f1["audio_annotation_rows"] == 2
    assert f1["valid_audio_events"] == 1
    assert f1["reversed_audio_intervals"] == 1
    assert result["media_downloaded_or_opened"] is False
