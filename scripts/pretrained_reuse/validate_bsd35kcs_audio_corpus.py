"""Fail-closed integrity check for a completed licensed BSD35k-CS acquisition."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_METADATA_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_METADATA_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_METADATA_MD5,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_METADATA_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_METADATA_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        candidate_train_rows,
        uploader_presence_stratified_folds,
    )
except ModuleNotFoundError:  # Executed as a standalone script from this directory.
    from audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_METADATA_SHA256,
    )
    from audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_METADATA_MEMBER,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_METADATA_MD5,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_METADATA_SHA256,
    )
    from audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_METADATA_MEMBER,
    )
    from audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        candidate_train_rows,
        uploader_presence_stratified_folds,
    )

LICENSE_ALLOWLIST = {"CC0-1.0", "CC-BY-4.0"}
EXPECTED_ARCHIVE_ROWS = 33_829
EXPECTED_BSD10K_ROWS = 10_956
EXPECTED_CANDIDATE_ROWS = 28_590


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_metadata(
    bsd35k_metadata_zip: Path, bsd10k_metadata_zip: Path
) -> list[dict[str, str]]:
    rows35, _ = _read_pinned_csv(
        bsd35k_metadata_zip,
        BSD35K_METADATA_MEMBER,
        BSD35K_METADATA_SHA256,
        BSD35K_METADATA_MD5,
        EXPECTED_ARCHIVE_ROWS,
    )
    rows10, _ = _read_pinned_csv(
        bsd10k_metadata_zip,
        BSD10K_METADATA_MEMBER,
        BSD10K_METADATA_SHA256,
        "4c62c705fc39b83cd351098ab314274c",
        EXPECTED_BSD10K_ROWS,
    )
    return candidate_train_rows(rows35, rows10, seed=17)


def validate_corpus(
    run_dir: Path,
    expected_rows: list[dict[str, str]],
    *,
    expected_examples: int = EXPECTED_CANDIDATE_ROWS,
) -> dict[str, Any]:
    """Verify completion, ID/metadata equality, file integrity, and split safety."""
    run_path = run_dir / "run-metadata.json"
    manifest_path = run_dir / "media-manifest.jsonl"
    if not run_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("run-metadata.json and media-manifest.jsonl are required")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("status") != "COMPLETE":
        raise ValueError("acquisition is not COMPLETE; refusing to certify partial data")
    if run.get("non_allowlisted_audio_payload_accessed") is not False:
        raise ValueError("run metadata does not rule out non-allowlisted audio access")
    if run.get("dcase_evaluation_media_or_labels_accessed") is not False:
        raise ValueError("run metadata does not rule out DCASE evaluation access")
    if run.get("model_or_gpu_used") is not False:
        raise ValueError("unexpected model or GPU use in this acquisition run")

    raw_manifest = manifest_path.read_bytes()
    manifest_hash = _sha256(raw_manifest)
    if run.get("media_manifest_sha256") != manifest_hash:
        raise ValueError("media manifest SHA-256 does not match run metadata")
    records = [json.loads(line) for line in raw_manifest.splitlines() if line.strip()]
    if len(records) != expected_examples:
        raise ValueError(f"expected {expected_examples} manifest rows, got {len(records)}")
    if run.get("completed_examples") != expected_examples:
        raise ValueError("run completed_examples does not match expected count")

    expected_by_id = {row["sound_id"]: row for row in expected_rows}
    if len(expected_by_id) != expected_examples:
        raise ValueError("pinned metadata candidates do not match expected count")
    rows_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        sound_id = str(record.get("sound_id", ""))
        if not sound_id or sound_id in rows_by_id:
            raise ValueError("manifest contains a missing or duplicate sound ID")
        rows_by_id[sound_id] = record
    if rows_by_id.keys() != expected_by_id.keys():
        missing = len(expected_by_id.keys() - rows_by_id.keys())
        extra = len(rows_by_id.keys() - expected_by_id.keys())
        raise ValueError(f"manifest ID set mismatch: missing={missing}, extra={extra}")
    expected_ids_hash = _sha256("\n".join(sorted(expected_by_id)).encode())
    if run.get("selected_ids_sha256") != expected_ids_hash:
        raise ValueError("run selected_ids_sha256 differs from pinned metadata candidates")
    expected_media_paths = {
        f"audio/{sound_id}.wav" for sound_id in expected_by_id
    }
    actual_media_paths = {
        path.relative_to(run_dir).as_posix()
        for path in (run_dir / "audio").glob("*.wav")
    }
    if actual_media_paths != expected_media_paths:
        raise ValueError("audio directory path set differs from the pinned candidate IDs")

    uploader_folds = uploader_presence_stratified_folds(expected_rows, seed=17)
    hash_folds: dict[str, set[int]] = defaultdict(set)
    class_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    source_groups: set[str] = set()
    for sound_id, record in rows_by_id.items():
        expected = expected_by_id[sound_id]
        if record.get("license") not in LICENSE_ALLOWLIST:
            raise ValueError(f"non-allowlisted license in media manifest: {sound_id}")
        for field, expected_field in (
            ("class", "class"),
            ("license", "license_id"),
            ("uploader", "uploader"),
        ):
            if record.get(field) != expected.get(expected_field):
                raise ValueError(f"{field} mismatch against pinned metadata: {sound_id}")
        relative = Path(str(record.get("relative_path", "")))
        if relative != Path("audio") / f"{sound_id}.wav":
            raise ValueError(f"unexpected media path for sound ID {sound_id}")
        media_path = (run_dir / relative).resolve()
        if not media_path.is_relative_to(run_dir.resolve()) or not media_path.is_file():
            raise ValueError(f"missing or out-of-root media file for sound ID {sound_id}")
        if media_path.stat().st_size != record.get("file_bytes"):
            raise ValueError(f"file size mismatch for sound ID {sound_id}")
        file_hash = _file_sha256(media_path)
        if file_hash != record.get("file_sha256"):
            raise ValueError(f"file SHA-256 mismatch for sound ID {sound_id}")
        try:
            with wave.open(str(media_path), "rb") as audio:
                params = audio.getparams()
                if (
                    params.nchannels != 1
                    or params.sampwidth != 2
                    or params.framerate != 44_100
                    or params.nframes <= 0
                    or params.nframes / params.framerate > 30
                ):
                    raise ValueError(f"WAV constraints failed for sound ID {sound_id}")
                while audio.readframes(65_536):
                    pass
        except wave.Error as exc:
            raise ValueError(f"WAV decode failed for sound ID {sound_id}: {exc}") from exc
        expected_shape = record.get("audio_shape", {})
        expected_duration = params.nframes / params.framerate
        if (
            expected_shape.get("channels") != 1
            or expected_shape.get("sample_width_bytes") != 2
            or expected_shape.get("sample_rate_hz") != 44_100
            or abs(expected_shape.get("duration_seconds", -1) - expected_duration) > 1e-6
        ):
            raise ValueError(f"manifest WAV metadata mismatch for sound ID {sound_id}")

        expected_row = expected_by_id[sound_id]
        fold = uploader_folds[expected_row["uploader"]]
        hash_folds[file_hash].add(fold)
        class_counts[expected_row["class"]] += 1
        license_counts[expected_row["license_id"]] += 1
        source_groups.add(expected_row["uploader"])

    payload_hashes = sorted(record["file_sha256"] for record in records)
    payload_set_hash = _sha256("\n".join(payload_hashes).encode())
    if run.get("payload_sha256_set") != payload_set_hash:
        raise ValueError("payload SHA-256 set does not match run metadata")
    if run.get("decoded_bytes") != sum(record["file_bytes"] for record in records):
        raise ValueError("run decoded_bytes does not match media manifest")
    hash_counts = Counter(payload_hashes)
    duplicate_hashes = {
        digest: folds for digest, folds in hash_folds.items() if hash_counts[digest] > 1
    }
    cross_fold_duplicates = {
        digest: sorted(folds) for digest, folds in duplicate_hashes.items() if len(folds) > 1
    }
    if cross_fold_duplicates:
        raise ValueError(
            f"exact duplicate media crosses uploader folds: {len(cross_fold_duplicates)} hashes"
        )
    if len(source_groups) != len({row["uploader"] for row in expected_rows}):
        raise ValueError("source uploader group count differs from the pinned candidates")

    return {
        "status": "PASS",
        "examples": len(records),
        "unique_sound_ids": len(rows_by_id),
        "unique_exact_media_hashes": len(hash_folds),
        "within_fold_exact_duplicate_hashes": len(duplicate_hashes),
        "cross_fold_exact_duplicate_hashes": 0,
        "unique_uploader_groups": len(source_groups),
        "class_counts": dict(sorted(class_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "media_manifest_sha256": manifest_hash,
        "payload_sha256_set": payload_set_hash,
        "sealed_evaluation_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    candidates = _read_metadata(args.bsd35k_metadata_zip, args.bsd10k_metadata_zip)
    report = validate_corpus(args.run_dir, candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
