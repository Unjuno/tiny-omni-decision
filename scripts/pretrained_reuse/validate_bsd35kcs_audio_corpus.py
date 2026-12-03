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
        _read_excluded_sound_ids,
        _read_pinned_csv,
        candidate_train_rows,
        media_identity_grouped_folds,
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
        _read_excluded_sound_ids,
        _read_pinned_csv,
        candidate_train_rows,
        media_identity_grouped_folds,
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


def _read_metadata(bsd35k_metadata_zip: Path, bsd10k_metadata_zip: Path) -> list[dict[str, str]]:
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
    validation_scope: str = "full_candidate_corpus",
    expected_ids_file_sha256: str | None = None,
    reserved_review_ids: set[str] | None = None,
    reserved_review_ids_file_sha256: str | None = None,
    fit_candidate_manifest_output: Path | None = None,
) -> dict[str, Any]:
    """Verify completion, ID/metadata equality, file integrity, and split safety."""
    if validation_scope not in {"full_candidate_corpus", "explicit_id_subset"}:
        raise ValueError("unsupported validation scope")
    run_path = run_dir / "run-metadata.json"
    manifest_path = run_dir / "media-manifest.jsonl"
    exclusion_path = run_dir / "duration-exclusions.jsonl"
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
    if validation_scope == "explicit_id_subset":
        if (
            not expected_ids_file_sha256
            or run.get("selection_policy") != "explicit_ids"
            or run.get("requested_ids_file_sha256") != expected_ids_file_sha256
        ):
            raise ValueError("explicit ID file does not match the acquisition input")
    elif expected_ids_file_sha256 is not None:
        raise ValueError("an explicit ID file hash requires explicit subset validation scope")
    reserved_ids = reserved_review_ids or set()
    if reserved_ids:
        if validation_scope != "full_candidate_corpus":
            raise ValueError("reserved-review filtering requires full-corpus validation")
        if (
            not reserved_review_ids_file_sha256
            or len(reserved_review_ids_file_sha256) != 64
            or any(c not in "0123456789abcdef" for c in reserved_review_ids_file_sha256.casefold())
            or fit_candidate_manifest_output is None
        ):
            raise ValueError(
                "reserved-review filtering requires the pinned ID-file hash and a new manifest path"
            )
        if fit_candidate_manifest_output.exists():
            raise FileExistsError("fit candidate manifest output already exists")
        if fit_candidate_manifest_output.resolve().is_relative_to(run_dir.resolve()):
            raise ValueError("fit candidate manifest must be outside the read-only acquisition")
    elif reserved_review_ids_file_sha256 is not None or fit_candidate_manifest_output is not None:
        raise ValueError("reserved ID hash/output require a nonempty reserved-review ID set")

    raw_manifest = manifest_path.read_bytes()
    manifest_hash = _sha256(raw_manifest)
    if run.get("media_manifest_sha256") != manifest_hash:
        raise ValueError("media manifest SHA-256 does not match run metadata")
    records = [json.loads(line) for line in raw_manifest.splitlines() if line.strip()]
    raw_exclusions = exclusion_path.read_bytes() if exclusion_path.is_file() else b""
    if raw_exclusions and not raw_exclusions.endswith(b"\n"):
        raise ValueError("duration exclusion manifest ends with an incomplete JSONL record")
    exclusions = [json.loads(line) for line in raw_exclusions.splitlines() if line.strip()]
    exclusion_hash = _sha256(raw_exclusions)
    if exclusions and run.get("duration_exclusions_sha256") != exclusion_hash:
        raise ValueError("duration exclusion SHA-256 does not match run metadata")
    if len(records) + len(exclusions) != expected_examples:
        raise ValueError(
            f"expected {expected_examples} processed rows, got {len(records) + len(exclusions)}"
        )
    if (
        run.get("selected_examples") != expected_examples
        or run.get("completed_examples") != len(records)
        or run.get("excluded_examples", 0) != len(exclusions)
        or run.get("processed_examples", expected_examples) != expected_examples
    ):
        raise ValueError("run processed/completed/excluded example counts do not match manifests")

    expected_by_id = {row["sound_id"]: row for row in expected_rows}
    if len(expected_by_id) != expected_examples:
        raise ValueError("pinned metadata candidates do not match expected count")
    rows_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        sound_id = str(record.get("sound_id", ""))
        if not sound_id or sound_id in rows_by_id:
            raise ValueError("manifest contains a missing or duplicate sound ID")
        rows_by_id[sound_id] = record
    exclusions_by_id: dict[str, dict[str, Any]] = {}
    for record in exclusions:
        sound_id = str(record.get("sound_id", ""))
        if not sound_id or sound_id in rows_by_id or sound_id in exclusions_by_id:
            raise ValueError("duration exclusion manifest contains a missing or duplicate ID")
        exclusions_by_id[sound_id] = record
    processed_ids = rows_by_id.keys() | exclusions_by_id.keys()
    if processed_ids != expected_by_id.keys():
        missing = len(expected_by_id.keys() - processed_ids)
        extra = len(processed_ids - expected_by_id.keys())
        raise ValueError(f"manifest ID set mismatch: missing={missing}, extra={extra}")
    expected_ids_hash = _sha256("\n".join(sorted(expected_by_id)).encode())
    if run.get("selected_ids_sha256") != expected_ids_hash:
        raise ValueError("run selected_ids_sha256 differs from pinned metadata candidates")
    expected_media_paths = {f"audio/{sound_id}.wav" for sound_id in rows_by_id}
    actual_media_paths = {
        path.relative_to(run_dir).as_posix() for path in (run_dir / "audio").glob("*.wav")
    }
    if actual_media_paths != expected_media_paths:
        raise ValueError("audio directory path set differs from the included media IDs")

    split_rows = [expected_by_id[sound_id] for sound_id in rows_by_id]
    media_hashes_by_id: dict[str, str] = {}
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
            or expected_shape.get("sample_rate") != 44_100
            or abs(expected_shape.get("duration_seconds", -1) - expected_duration) > 1e-6
        ):
            raise ValueError(f"manifest WAV metadata mismatch for sound ID {sound_id}")

        expected_row = expected_by_id[sound_id]
        media_hashes_by_id[sound_id] = file_hash
        class_counts[expected_row["class"]] += 1
        license_counts[expected_row["license_id"]] += 1
        source_groups.add(expected_row["uploader"])

    exclusion_class_counts: Counter[str] = Counter()
    for sound_id, record in exclusions_by_id.items():
        expected = expected_by_id[sound_id]
        if record.get("exclusion_reason") != "duration_exceeds_30_seconds":
            raise ValueError(f"unsupported exclusion reason for sound ID {sound_id}")
        for field, expected_field in (
            ("class", "class"),
            ("license", "license_id"),
            ("uploader", "uploader"),
        ):
            if record.get(field) != expected.get(expected_field):
                raise ValueError(f"excluded {field} mismatch for sound ID {sound_id}")
        if record.get("license") not in LICENSE_ALLOWLIST:
            raise ValueError(f"non-allowlisted excluded audio recorded: {sound_id}")
        shape = record.get("audio_shape", {})
        if (
            shape.get("channels") != 1
            or shape.get("sample_width_bytes") != 2
            or shape.get("sample_rate") != 44_100
            or float(shape.get("duration_seconds", 0)) <= 30
            or int(record.get("file_bytes", 0)) <= 0
            or len(str(record.get("file_sha256", ""))) != 64
        ):
            raise ValueError(f"invalid payload audit for duration-excluded sound ID {sound_id}")
        if (run_dir / "audio" / f"{sound_id}.wav").exists():
            raise ValueError(f"duration-excluded sound was also included as media: {sound_id}")
        exclusion_class_counts[expected["class"]] += 1

    uploader_folds = media_identity_grouped_folds(
        split_rows, media_hashes_by_id, seed=17
    )
    hash_folds: dict[str, set[int]] = defaultdict(set)
    hash_classes: dict[str, set[str]] = defaultdict(set)
    uploader_by_id = {
        row["sound_id"].strip(): row["uploader"].strip().casefold() for row in split_rows
    }
    for sound_id, digest in media_hashes_by_id.items():
        hash_folds[digest].add(uploader_folds[uploader_by_id[sound_id]])
        hash_classes[digest].add(expected_by_id[sound_id]["class"])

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
    cross_class_duplicate_hashes = {
        digest
        for digest in duplicate_hashes
        if len(hash_classes[digest]) > 1
    }
    cross_fold_duplicates = {
        digest: sorted(folds) for digest, folds in duplicate_hashes.items() if len(folds) > 1
    }
    if cross_fold_duplicates:
        raise ValueError("media-identity grouped split still crosses duplicate media folds")
    expected_included_groups = {expected_by_id[sound_id]["uploader"] for sound_id in rows_by_id}
    if source_groups != expected_included_groups:
        raise ValueError("included source uploader groups differ from pinned media IDs")

    reserved_candidate_overlap = set(expected_by_id) & reserved_ids
    if reserved_ids and not reserved_candidate_overlap:
        raise ValueError(
            "reserved review IDs do not intersect the completed acquisition candidates"
        )
    reserved_review_media_hashes = {
        str(rows_by_id[sound_id]["file_sha256"])
        for sound_id in set(rows_by_id) & reserved_ids
    } | {
        str(exclusions_by_id[sound_id]["file_sha256"])
        for sound_id in set(exclusions_by_id) & reserved_ids
    }
    review_identity_duplicate_candidate_ids = {
        sound_id
        for sound_id, digest in media_hashes_by_id.items()
        if sound_id not in reserved_ids and digest in reserved_review_media_hashes
    }
    fit_candidate_rows = [
        expected_by_id[sound_id]
        for sound_id in sorted(rows_by_id)
        if sound_id not in reserved_ids
        and sound_id not in review_identity_duplicate_candidate_ids
    ]
    if reserved_ids and not fit_candidate_rows:
        raise ValueError("reserved review exclusion leaves no completed fit-candidate audio")
    fit_candidate_media_hashes = {
        sound_id: media_hashes_by_id[sound_id]
        for sound_id in sorted(rows_by_id)
        if sound_id not in reserved_ids
        and sound_id not in review_identity_duplicate_candidate_ids
    }
    fit_candidate_folds = (
        media_identity_grouped_folds(fit_candidate_rows, fit_candidate_media_hashes, seed=17)
        if reserved_ids
        else {}
    )
    fit_manifest_bytes = b""
    fit_id_sha256: str | None = None
    fit_manifest_sha256: str | None = None
    fit_fold_counts: dict[str, int] = {}
    if reserved_ids:
        manifest_records = [
            {
                "sound_id": row["sound_id"],
                "relative_path": f"audio/{row['sound_id']}.wav",
                "source_group": row["uploader"],
                "target": row["class"],
                "license": row["license_id"],
                "media_sha256": fit_candidate_media_hashes[row["sound_id"]],
                "grouped_fold": fit_candidate_folds[row["uploader"]],
            }
            for row in fit_candidate_rows
        ]
        fit_manifest_bytes = "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in manifest_records
        ).encode("utf-8")
        fit_id_sha256 = _sha256(
            "\n".join(record["sound_id"] for record in manifest_records).encode()
        )
        fit_manifest_sha256 = _sha256(fit_manifest_bytes)
        fit_fold_counts = dict(
            sorted(Counter(str(record["grouped_fold"]) for record in manifest_records).items())
        )
        fit_candidate_manifest_output.parent.mkdir(parents=True, exist_ok=True)
        with fit_candidate_manifest_output.open("xb") as output:
            output.write(fit_manifest_bytes)

    return {
        "status": "PASS",
        "fit_admission_status": "NOT_ADMITTED",
        "validation_scope": validation_scope,
        "examples": len(records),
        "duration_excluded_examples": len(exclusions_by_id),
        "duration_exclusions_sha256": exclusion_hash,
        "unique_sound_ids": len(rows_by_id),
        "unique_exact_media_hashes": len(hash_folds),
        "within_fold_exact_duplicate_hashes": len(duplicate_hashes),
        "cross_class_duplicate_exact_media_groups": len(cross_class_duplicate_hashes),
        "cross_fold_exact_duplicate_hashes": 0,
        "unique_uploader_groups": len(source_groups),
        "media_identity_nonempty_folds": len(set(uploader_folds.values())),
        "media_identity_split_assignment_sha256": _sha256(
            "\n".join(
                f"{sound_id}\t{uploader_folds[uploader_by_id[sound_id]]}"
                for sound_id in sorted(uploader_by_id)
            ).encode()
        ),
        "class_counts": dict(sorted(class_counts.items())),
        "duration_exclusion_class_counts": dict(sorted(exclusion_class_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "media_manifest_sha256": manifest_hash,
        "payload_sha256_set": payload_set_hash,
        "sealed_evaluation_accessed": False,
        "reserved_review_filter": (
            {
                "status": "APPLIED_TO_NEW_CANDIDATE_MANIFEST_NOT_ADMISSION",
                "reserved_id_count": len(reserved_ids),
                "reserved_id_file_sha256": reserved_review_ids_file_sha256,
                "reserved_id_canonical_sha256": _sha256(
                    "\n".join(sorted(reserved_ids)).encode()
                ),
                "reserved_ids_in_candidate_metadata": len(reserved_candidate_overlap),
                "reserved_ids_in_completed_audio": len(set(rows_by_id) & reserved_ids),
                "completed_audio_rows_excluded": len(set(rows_by_id) & reserved_ids),
                "reserved_review_media_hash_count": len(reserved_review_media_hashes),
                "duplicate_media_ids_excluded": len(review_identity_duplicate_candidate_ids),
                "fit_candidate_rows": len(fit_candidate_rows),
                "fit_candidate_id_sha256": fit_id_sha256,
                "fit_candidate_manifest_sha256": fit_manifest_sha256,
                "fit_candidate_manifest_path": str(fit_candidate_manifest_output),
                "grouped_fold_example_counts": fit_fold_counts,
                "fit_admission_status": "NOT_ADMITTED",
            }
            if reserved_ids
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument(
        "--ids-file",
        type=Path,
        help="newline-delimited expected IDs for validating an explicit subset acquisition",
    )
    parser.add_argument(
        "--reserved-review-ids",
        type=Path,
        help="hash-pinned IDs that must not enter fitting or model selection",
    )
    parser.add_argument("--reserved-review-ids-sha256")
    parser.add_argument(
        "--fit-candidate-manifest-output",
        type=Path,
        help="new, separate JSONL path for the review-excluded candidate rows",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    candidates = _read_metadata(args.bsd35k_metadata_zip, args.bsd10k_metadata_zip)
    expected_examples = EXPECTED_CANDIDATE_ROWS
    validation_scope = "full_candidate_corpus"
    expected_ids_file_sha256: str | None = None
    if args.ids_file is not None:
        ids_bytes = args.ids_file.read_bytes()
        expected_ids_file_sha256 = _sha256(ids_bytes)
        ids = [
            line.strip()
            for line in ids_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("expected ID file must be nonempty and contain no duplicates")
        expected_ids = set(ids)
        candidates_by_id = {row["sound_id"]: row for row in candidates}
        if expected_ids - candidates_by_id.keys():
            raise ValueError("expected ID file contains IDs outside the pinned eligible corpus")
        candidates = [candidates_by_id[sound_id] for sound_id in ids]
        expected_examples = len(ids)
        validation_scope = "explicit_id_subset"
    reserved_ids: set[str] | None = None
    reserved_ids_sha256: str | None = None
    if (
        args.reserved_review_ids is not None
        or args.reserved_review_ids_sha256 is not None
        or args.fit_candidate_manifest_output is not None
    ):
        if (
            args.reserved_review_ids is None
            or args.reserved_review_ids_sha256 is None
            or args.fit_candidate_manifest_output is None
        ):
            parser.error(
                "--reserved-review-ids, --reserved-review-ids-sha256, and "
                "--fit-candidate-manifest-output must be supplied together"
            )
        try:
            reserved_ids, reserved_ids_sha256 = _read_excluded_sound_ids(
                args.reserved_review_ids, args.reserved_review_ids_sha256
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.ids_file is not None:
            parser.error(
                "reserved-review filtering cannot be combined with --ids-file subset validation"
            )
        if args.output.exists():
            parser.error("reserved-review validation report output must be a new file")
        if args.output.resolve() == args.fit_candidate_manifest_output.resolve():
            parser.error("report and fit-candidate manifest outputs must be different files")
        if args.output.resolve().is_relative_to(args.run_dir.resolve()):
            parser.error(
                "reserved-review validation report must be outside the read-only acquisition"
            )
    report = validate_corpus(
        args.run_dir,
        candidates,
        expected_examples=expected_examples,
        validation_scope=validation_scope,
        expected_ids_file_sha256=expected_ids_file_sha256,
        reserved_review_ids=reserved_ids,
        reserved_review_ids_file_sha256=reserved_ids_sha256,
        fit_candidate_manifest_output=args.fit_candidate_manifest_output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
