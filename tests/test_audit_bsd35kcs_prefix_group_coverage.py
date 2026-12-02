import hashlib
import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_bsd35kcs_prefix_group_coverage import audit_prefix


def _write_snapshot(root: Path, rows: list[dict[str, str]]) -> None:
    manifest = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    (root / "media-manifest.jsonl").write_bytes(manifest)
    metadata = {
        "media_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "completed_examples": len(rows),
        "excluded_examples": 1,
        "processed_examples": len(rows) + 1,
        "selected_examples": 100,
        "last_processed_sound_id": rows[-1]["sound_id"],
    }
    (root / "run-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_prefix_audit_counts_group_support_and_declared_duplicates(tmp_path: Path) -> None:
    rows = [
        {"sound_id": "1", "class": "a", "uploader": "x", "file_sha256": "same"},
        {"sound_id": "2", "class": "b", "uploader": "y", "file_sha256": "same"},
        {"sound_id": "3", "class": "a", "uploader": "x", "file_sha256": "unique"},
    ]
    _write_snapshot(tmp_path, rows)

    report = audit_prefix(tmp_path)

    assert report["stable_snapshot"] is True
    assert report["observed_class_count"] == 2
    assert report["unique_uploaders"] == 2
    assert report["declared_duplicate_hash_groups"] == 1
    assert report["declared_duplicate_excess_rows"] == 1
    assert report["declared_cross_class_duplicate_groups"] == 1
    assert report["declared_cross_uploader_duplicate_groups"] == 1
    assert report["fit_admission"] is False


def test_prefix_audit_fails_when_manifest_hash_is_stale(tmp_path: Path) -> None:
    _write_snapshot(
        tmp_path,
        [{"sound_id": "1", "class": "a", "uploader": "x", "file_sha256": "h"}],
    )
    (tmp_path / "media-manifest.jsonl").write_text("{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="manifest hash"):
        audit_prefix(tmp_path)


def test_prefix_audit_fails_on_missing_group_identity(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, [{"sound_id": "1", "class": "a", "uploader": "x"}])

    with pytest.raises(RuntimeError, match="identity/group field"):
        audit_prefix(tmp_path)


def test_prefix_audit_verifies_media_file_hashes(tmp_path: Path) -> None:
    payload = b"example wav payload"
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "1.wav").write_bytes(payload)
    rows = [
        {
            "sound_id": "1",
            "class": "a",
            "uploader": "x",
            "file_sha256": hashlib.sha256(payload).hexdigest(),
            "file_bytes": len(payload),
            "relative_path": "audio/1.wav",
        }
    ]
    _write_snapshot(tmp_path, rows)

    report = audit_prefix(tmp_path, verify_media_files=True)

    assert report["media_hash_verification"] == "PASS"
    assert report["media_files_verified"] == 1
    assert report["media_bytes_verified"] == len(payload)


def test_prefix_audit_rejects_media_hash_mismatch(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "1.wav").write_bytes(b"changed")
    row = {
        "sound_id": "1",
        "class": "a",
        "uploader": "x",
        "file_sha256": hashlib.sha256(b"expected").hexdigest(),
        "file_bytes": len(b"changed"),
        "relative_path": "audio/1.wav",
    }
    _write_snapshot(tmp_path, [row])

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        audit_prefix(tmp_path, verify_media_files=True)
