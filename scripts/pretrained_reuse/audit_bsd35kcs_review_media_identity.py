from __future__ import annotations

import argparse
import hashlib
import io
import json
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

RESERVED_COUNT = 457
RESERVED_IDS_SHA256 = "5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c"
FULL_CANDIDATE_IDS_SHA256 = "49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf"
REVIEW_SELECTED_IDS_SHA256 = "8adf69b1d29859cbb5ba64b81ae53be6eddf32268bef67003fb987a324b01f06"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_jsonl(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"{path.name} ends with an incomplete JSONL row")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return raw, rows


def _read_ids(path: Path) -> tuple[bytes, list[str]]:
    raw = path.read_bytes()
    try:
        ids = [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
    except UnicodeDecodeError as exc:
        raise ValueError("reserved ID list is not UTF-8") from exc
    if len(ids) != len(set(ids)):
        raise ValueError("reserved ID list contains duplicates")
    return raw, ids


def _pcm_identity(data: bytes) -> tuple[str, dict[str, int]]:
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frame_count = audio.getnframes()
            compression = audio.getcomptype()
            if compression != "NONE" or min(channels, sample_width, sample_rate, frame_count) < 1:
                raise ValueError("WAV must contain nonempty, uncompressed PCM")
            pcm = audio.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise ValueError("WAV cannot be decoded as PCM") from exc
    if len(pcm) != channels * sample_width * frame_count:
        raise ValueError("decoded PCM byte count differs from WAV frame metadata")
    shape = {
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate_hz": sample_rate,
        "frames": frame_count,
    }
    prefix = json.dumps(shape, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\0"
    return _sha256(prefix + pcm), shape


def _media_records(
    *, run_dir: Path, records: list[dict[str, Any]], expected_relative_prefix: str
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_pcm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    root = run_dir.resolve()
    for record in records:
        sound_id = str(record.get("sound_id", ""))
        if not sound_id or sound_id in by_id:
            raise ValueError("media manifest contains missing or duplicate sound IDs")
        relative = Path(str(record.get("relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe media path for sound ID {sound_id}")
        if expected_relative_prefix and relative.parts[:1] != (expected_relative_prefix,):
            raise ValueError(f"unexpected media path for sound ID {sound_id}")
        media_path = (run_dir / relative).resolve()
        if not media_path.is_relative_to(root) or not media_path.is_file():
            raise ValueError(f"missing or out-of-root media for sound ID {sound_id}")
        data = media_path.read_bytes()
        if len(data) != record.get("file_bytes") or _sha256(data) != record.get("file_sha256"):
            raise ValueError(f"media bytes/hash mismatch for sound ID {sound_id}")
        pcm_hash, shape = _pcm_identity(data)
        enriched = {
            "sound_id": sound_id,
            "class": str(record.get("class", "")),
            "uploader": str(record.get("uploader", "")),
            "file_sha256": str(record["file_sha256"]),
            "pcm_sha256": pcm_hash,
            "audio_shape": shape,
        }
        by_id[sound_id] = enriched
        by_pcm[pcm_hash].append(enriched)
    return by_id, by_pcm


def _duplicate_pcm_groups(
    by_pcm: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    groups: list[dict[str, Any]] = []
    for pcm_hash, members in sorted(by_pcm.items()):
        if len(members) < 2:
            continue
        classes = sorted({str(row["class"]) for row in members})
        uploaders = sorted({str(row["uploader"]).casefold() for row in members})
        file_hashes = sorted({str(row["file_sha256"]) for row in members})
        groups.append(
            {
                "pcm_sha256": pcm_hash,
                "sound_ids": sorted(str(row["sound_id"]) for row in members),
                "classes": classes,
                "uploaders": uploaders,
                "file_sha256s": file_hashes,
                "cross_class": len(classes) > 1,
                "cross_uploader": len(uploaders) > 1,
                "container_variant": len(file_hashes) > 1,
            }
        )
    summary = {
        "duplicate_pcm_groups": len(groups),
        "duplicate_pcm_excess_rows": sum(len(row["sound_ids"]) - 1 for row in groups),
        "cross_class_duplicate_pcm_groups": sum(bool(row["cross_class"]) for row in groups),
        "cross_uploader_duplicate_pcm_groups": sum(bool(row["cross_uploader"]) for row in groups),
        "container_variant_duplicate_pcm_groups": sum(
            bool(row["container_variant"]) for row in groups
        ),
    }
    return groups, summary


def audit_review_media_identity(
    *,
    candidate_run_dir: Path,
    review_run_dir: Path,
    reserved_ids_file: Path,
    output_dir: Path,
    expected_candidate_manifest_sha256: str,
    expected_review_manifest_sha256: str,
    candidate_process_verified_absent: bool,
) -> dict[str, Any]:
    """Hash-check a frozen review sample against a stable, non-live fit-candidate prefix.

    This records exact-ID and decoded-waveform overlap. It never authorizes a fit.
    The caller must confirm the candidate writer is absent and pin the snapshot's
    manifest hash; all input manifests and media files are rechecked before writing.
    """
    if not candidate_process_verified_absent:
        raise ValueError("candidate prefix must be verified non-live before this audit")
    if output_dir.exists():
        raise FileExistsError("identity-audit output directory must be new")

    candidate_meta_path = candidate_run_dir / "run-metadata.json"
    candidate_manifest_path = candidate_run_dir / "media-manifest.jsonl"
    review_meta_path = review_run_dir / "run-metadata.json"
    review_manifest_path = review_run_dir / "media-manifest.jsonl"
    candidate_meta = json.loads(candidate_meta_path.read_text(encoding="utf-8"))
    review_meta = json.loads(review_meta_path.read_text(encoding="utf-8"))
    candidate_manifest_bytes, candidate_rows = _read_jsonl(candidate_manifest_path)
    review_manifest_bytes, review_rows = _read_jsonl(review_manifest_path)
    candidate_manifest_sha = _sha256(candidate_manifest_bytes)
    review_manifest_sha = _sha256(review_manifest_bytes)
    if candidate_meta.get("status") not in {"IN_PROGRESS", "COMPLETE"}:
        raise ValueError("candidate prefix is not a supported acquisition snapshot")
    if candidate_manifest_sha != expected_candidate_manifest_sha256:
        raise ValueError("candidate manifest differs from the pinned snapshot")
    if candidate_meta.get("media_manifest_sha256") != candidate_manifest_sha:
        raise ValueError("candidate manifest hash differs from run metadata")
    if candidate_meta.get("selected_ids_sha256") != FULL_CANDIDATE_IDS_SHA256:
        raise ValueError("candidate prefix is not the pinned allowlisted ID set")
    if candidate_meta.get("completed_examples") != len(candidate_rows):
        raise ValueError("candidate completed count differs from manifest")
    if candidate_meta.get("status") == "IN_PROGRESS":
        exclusions_path = candidate_run_dir / "duration-exclusions.jsonl"
        exclusions_bytes, exclusions = _read_jsonl(exclusions_path)
        if (
            candidate_meta.get("duration_exclusions_sha256") != _sha256(exclusions_bytes)
            or candidate_meta.get("excluded_examples") != len(exclusions)
            or candidate_meta.get("processed_examples") != len(candidate_rows) + len(exclusions)
        ):
            raise ValueError("candidate prefix exclusion accounting differs from its manifests")
    if review_meta.get("status") != "COMPLETE":
        raise ValueError("review audio acquisition must be COMPLETE")
    if review_manifest_sha != expected_review_manifest_sha256:
        raise ValueError("review manifest differs from the pinned acquisition")
    if review_meta.get("media_manifest_sha256") != review_manifest_sha:
        raise ValueError("review manifest hash differs from run metadata")
    if review_meta.get("selected_ids_sha256") != REVIEW_SELECTED_IDS_SHA256:
        raise ValueError("review audio does not match the frozen 457-ID selection")
    if review_meta.get("completed_examples") != len(review_rows):
        raise ValueError("review completed count differs from manifest")

    reserved_bytes, reserved_rows = _read_ids(reserved_ids_file)
    reserved_ids = set(reserved_rows)
    if len(reserved_ids) != RESERVED_COUNT or _sha256(reserved_bytes) != RESERVED_IDS_SHA256:
        raise ValueError("reserved ID file differs from the frozen review reservation")

    review_exclusions_path = review_run_dir / "duration-exclusions.jsonl"
    review_exclusions_bytes, review_exclusions = _read_jsonl(review_exclusions_path)
    if review_meta.get("duration_exclusions_sha256") != _sha256(
        review_exclusions_bytes
    ) or review_meta.get("excluded_examples") != len(review_exclusions):
        raise ValueError("review duration-exclusion accounting is invalid")
    review_audio_by_id, review_by_pcm = _media_records(
        run_dir=review_run_dir, records=review_rows, expected_relative_prefix="audio"
    )
    review_excluded_ids = {str(row.get("sound_id", "")) for row in review_exclusions}
    if (
        set(review_audio_by_id) & review_excluded_ids
        or set(review_audio_by_id) | review_excluded_ids != reserved_ids
    ):
        raise ValueError("review audio and duration exclusions do not close the frozen ID set")
    for row in review_exclusions:
        if row.get("exclusion_reason") != "duration_exceeds_30_seconds":
            raise ValueError("review has an unsupported excluded sample")

    candidate_by_id, candidate_by_pcm = _media_records(
        run_dir=candidate_run_dir, records=candidate_rows, expected_relative_prefix="audio"
    )
    candidate_duplicate_groups, candidate_duplicate_summary = _duplicate_pcm_groups(
        candidate_by_pcm
    )
    exact_id_overlap = reserved_ids & candidate_by_id.keys()
    review_pcm_hashes = set(review_by_pcm)
    matching_groups: list[dict[str, Any]] = []
    aliases: set[str] = set()
    for pcm_hash in sorted(review_pcm_hashes & candidate_by_pcm.keys()):
        review_members = review_by_pcm[pcm_hash]
        candidate_members = candidate_by_pcm[pcm_hash]
        group_aliases = sorted(
            str(row["sound_id"]) for row in candidate_members if row["sound_id"] not in reserved_ids
        )
        aliases.update(group_aliases)
        all_classes = {str(row["class"]) for row in [*review_members, *candidate_members]}
        all_uploaders = {
            str(row["uploader"]).casefold() for row in [*review_members, *candidate_members]
        }
        matching_groups.append(
            {
                "pcm_sha256": pcm_hash,
                "review_ids": sorted(str(row["sound_id"]) for row in review_members),
                "candidate_ids": sorted(str(row["sound_id"]) for row in candidate_members),
                "additional_candidate_ids_to_exclude": group_aliases,
                "source_classes": sorted(all_classes),
                "source_uploaders": sorted(all_uploaders),
                "cross_class": len(all_classes) > 1,
                "cross_uploader": len(all_uploaders) > 1,
                "container_variant": len(
                    {str(row["file_sha256"]) for row in [*review_members, *candidate_members]}
                )
                > 1,
            }
        )

    expanded_exclusion_ids = sorted(reserved_ids | aliases)
    residual = [
        row
        for sound_id, row in candidate_by_id.items()
        if sound_id not in set(expanded_exclusion_ids)
    ]
    residual_counts: dict[str, dict[str, Any]] = {}
    all_classes = sorted({str(row.get("class", "")) for row in candidate_rows if row.get("class")})
    for class_name in all_classes:
        rows = [row for row in residual if row["class"] == class_name]
        residual_counts[class_name] = {
            "examples": len(rows),
            "unique_uploaders": len({str(row["uploader"]).casefold() for row in rows}),
        }

    # Recheck the snapshot boundaries after the potentially long media pass.
    if _sha256(candidate_manifest_path.read_bytes()) != candidate_manifest_sha:
        raise ValueError("candidate manifest changed during identity audit")
    if _sha256(review_manifest_path.read_bytes()) != review_manifest_sha:
        raise ValueError("review manifest changed during identity audit")
    if set(path.stem for path in (candidate_run_dir / "audio").glob("*.wav")) != set(
        candidate_by_id
    ):
        raise ValueError("candidate audio file set changed during identity audit")
    if set(path.stem for path in (review_run_dir / "audio").glob("*.wav")) != set(
        review_audio_by_id
    ):
        raise ValueError("review audio file set changed during identity audit")

    summary = {
        "schema_version": 1,
        "status": "PASS_READ_ONLY_PCM_IDENTITY_CLOSURE",
        "candidate_manifest_sha256": candidate_manifest_sha,
        "review_manifest_sha256": review_manifest_sha,
        "reserved_ids_file_sha256": _sha256(reserved_bytes),
        "candidate_processed_examples": candidate_meta.get("processed_examples"),
        "candidate_completed_examples": len(candidate_rows),
        "review_frozen_id_count": len(reserved_ids),
        "review_audio_count": len(review_audio_by_id),
        "review_duration_exclusion_count": len(review_exclusions),
        "candidate_exact_reserved_id_overlap": len(exact_id_overlap),
        "review_unique_pcm_identities": len(review_by_pcm),
        "review_pcm_duplicate_groups": sum(len(rows) > 1 for rows in review_by_pcm.values()),
        "candidate_pcm_groups_matching_review": len(matching_groups),
        "additional_candidate_ids_matching_review_pcm": len(aliases),
        "cross_class_match_groups": sum(bool(row["cross_class"]) for row in matching_groups),
        "cross_uploader_match_groups": sum(bool(row["cross_uploader"]) for row in matching_groups),
        "container_variant_match_groups": sum(
            bool(row["container_variant"]) for row in matching_groups
        ),
        "expanded_fit_exclusion_count": len(expanded_exclusion_ids),
        "candidate_residual_examples_after_identity_exclusion": len(residual),
        "candidate_residual_class_support": residual_counts,
        "candidate_unique_pcm_identities": len(candidate_by_pcm),
        "candidate_duplicate_pcm_summary": candidate_duplicate_summary,
        "candidate_duplicate_groups_artifact": "candidate-duplicate-pcm-groups.json",
        "matching_groups_artifact": "restricted-matching-groups.json",
        "expanded_exclusion_ids_artifact": "expanded-fit-exclusion-ids.txt",
        "fit_admission": False,
        "sealed_evaluation_accessed": False,
        "model_or_gpu_used": False,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "restricted-matching-groups.json").write_text(
        json.dumps(matching_groups, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "candidate-duplicate-pcm-groups.json").write_text(
        json.dumps(candidate_duplicate_groups, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "expanded-fit-exclusion-ids.txt").write_text(
        "".join(f"{sound_id}\n" for sound_id in expanded_exclusion_ids), encoding="utf-8"
    )
    summary["restricted_matching_groups_sha256"] = _sha256(
        (output_dir / "restricted-matching-groups.json").read_bytes()
    )
    summary["candidate_duplicate_pcm_groups_sha256"] = _sha256(
        (output_dir / "candidate-duplicate-pcm-groups.json").read_bytes()
    )
    summary["expanded_exclusion_ids_sha256"] = _sha256(
        (output_dir / "expanded-fit-exclusion-ids.txt").read_bytes()
    )
    (output_dir / "audit.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_run_dir", type=Path)
    parser.add_argument("review_run_dir", type=Path)
    parser.add_argument("reserved_ids_file", type=Path)
    parser.add_argument("--expected-candidate-manifest-sha256", required=True)
    parser.add_argument("--expected-review-manifest-sha256", required=True)
    parser.add_argument("--candidate-process-verified-absent", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = audit_review_media_identity(
        candidate_run_dir=args.candidate_run_dir,
        review_run_dir=args.review_run_dir,
        reserved_ids_file=args.reserved_ids_file,
        output_dir=args.output_dir,
        expected_candidate_manifest_sha256=args.expected_candidate_manifest_sha256,
        expected_review_manifest_sha256=args.expected_review_manifest_sha256,
        candidate_process_verified_absent=args.candidate_process_verified_absent,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
