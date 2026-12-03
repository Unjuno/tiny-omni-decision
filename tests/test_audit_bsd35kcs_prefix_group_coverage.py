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


def test_prefix_audit_incrementally_verifies_only_new_media_after_pinned_prefix(
    tmp_path: Path,
) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    old_payload = b"already verified"
    new_payloads = [b"new one", b"new two"]
    rows = [
        {
            "sound_id": "old",
            "class": "a",
            "uploader": "x",
            "file_sha256": hashlib.sha256(old_payload).hexdigest(),
            "file_bytes": len(old_payload),
            "relative_path": "audio/old.wav",
        }
    ]
    for index, payload in enumerate(new_payloads, start=1):
        rows.append(
            {
                "sound_id": str(index),
                "class": "a",
                "uploader": f"uploader-{index}",
                "file_sha256": hashlib.sha256(payload).hexdigest(),
                "file_bytes": len(payload),
                "relative_path": f"audio/{index}.wav",
            }
        )
    (audio_dir / "1.wav").write_bytes(new_payloads[0])
    (audio_dir / "2.wav").write_bytes(new_payloads[1])
    _write_snapshot(tmp_path, rows)
    previous_manifest_hash = hashlib.sha256(
        (json.dumps(rows[0]) + "\n").encode("utf-8")
    ).hexdigest()

    report = audit_prefix(
        tmp_path,
        verify_media_files=True,
        previous_verified_rows=1,
        previous_manifest_sha256=previous_manifest_hash,
    )

    assert report["completed_media_rows"] == 3
    assert report["media_files_verified"] == 2
    assert report["new_rows_media_verified"] == 2
    assert report["media_bytes_verified"] == sum(map(len, new_payloads))


def test_prefix_audit_incremental_verification_rejects_changed_old_prefix(
    tmp_path: Path,
) -> None:
    rows = [
        {"sound_id": "1", "class": "a", "uploader": "x", "file_sha256": "old"},
        {"sound_id": "2", "class": "a", "uploader": "y", "file_sha256": "new"},
    ]
    _write_snapshot(tmp_path, rows)

    with pytest.raises(RuntimeError, match="previous verified manifest prefix hash"):
        audit_prefix(
            tmp_path,
            verify_media_files=True,
            previous_verified_rows=1,
            previous_manifest_sha256="0" * 64,
        )


def test_prefix_audit_requires_media_verification_for_incremental_mode(
    tmp_path: Path,
) -> None:
    _write_snapshot(
        tmp_path,
        [{"sound_id": "1", "class": "a", "uploader": "x", "file_sha256": "h"}],
    )

    with pytest.raises(ValueError, match="verify_media_files=True"):
        audit_prefix(
            tmp_path,
            previous_verified_rows=0,
            previous_manifest_sha256=hashlib.sha256(b"").hexdigest(),
        )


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
