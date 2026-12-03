"""Build a source-label-hidden BSD35k-CS review pack from a certified corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

TAXONOMY_MEMBER = "metadata/BST_description.csv"
TAXONOMY_SHA256 = "a37276ed45c79deffe21b21b2bed8b48079f5c03541e2619c9c9651c50e3c664"
SAMPLE_COUNT = 457
SAMPLE_ID_ORDER_SHA256 = "068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e"
SELECTION_ARTIFACT_SHA256 = "40beab12d6478d3925837104ee34a4e9e82a3027f849c46825c1db8a6a393029"
TARGET_PARENT_CLASSES = {"m", "is", "sp", "ss", "fx"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_wav_without_metadata(source: Path, destination: Path) -> str:
    """Copy only RIFF fmt/data chunks, dropping descriptive metadata chunks."""
    data = source.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("review audio is not a RIFF/WAVE file")
    riff_end = int.from_bytes(data[4:8], "little") + 8
    if riff_end != len(data):
        raise ValueError("review audio has an invalid RIFF size")

    chunks: dict[bytes, bytes] = {}
    cursor = 12
    while cursor < riff_end:
        if cursor + 8 > riff_end:
            raise ValueError("review audio contains a truncated RIFF chunk header")
        chunk_id = data[cursor : cursor + 4]
        size = int.from_bytes(data[cursor + 4 : cursor + 8], "little")
        start = cursor + 8
        end = start + size
        padded_end = end + (size % 2)
        if padded_end > riff_end:
            raise ValueError("review audio contains a truncated RIFF chunk")
        if chunk_id in {b"fmt ", b"data"}:
            if chunk_id in chunks:
                raise ValueError("review audio has duplicate format or data chunks")
            chunks[chunk_id] = data[start:end]
        cursor = padded_end
    if cursor != riff_end or set(chunks) != {b"fmt ", b"data"}:
        raise ValueError("review audio must contain exactly one fmt and data chunk")
    if len(chunks[b"fmt "]) < 16:
        raise ValueError("review audio format chunk is incomplete")

    clean_chunks = b"".join(
        chunk_id
        + len(payload).to_bytes(4, "little")
        + payload
        + (b"\0" if len(payload) % 2 else b"")
        for chunk_id, payload in ((b"fmt ", chunks[b"fmt "]), (b"data", chunks[b"data"]))
    )
    clean = b"RIFF" + len(clean_chunks + b"WAVE").to_bytes(4, "little") + b"WAVE" + clean_chunks
    destination.write_bytes(clean)
    if _sha256_file(destination) != _sha256_bytes(clean):
        raise ValueError("sanitized review audio hash verification failed")
    return _sha256_bytes(clean)


def _read_taxonomy(metadata_zip: Path) -> list[dict[str, str]]:
    import csv

    with zipfile.ZipFile(metadata_zip) as archive:
        raw = archive.read(TAXONOMY_MEMBER)
    if _sha256_bytes(raw) != TAXONOMY_SHA256:
        raise ValueError("BST taxonomy does not match the pinned SHA-256")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    targets = [row for row in rows if row["class_key"] not in TARGET_PARENT_CLASSES]
    targets = [row for row in targets if not row["class_key"].endswith("-other")]
    if len(targets) != 23 or any(not row["description"] for row in targets):
        raise ValueError("pinned taxonomy must contain 23 described target classes")
    return targets


def _opaque_id(secret: bytes, sound_id: str) -> str:
    digest = hmac.new(secret, sound_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"clip-{digest[:16]}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_review_package(
    *,
    run_dir: Path,
    validation_report_path: Path,
    selection_path: Path,
    metadata_zip: Path,
    reviewer_package_path: Path,
    restricted_key_path: Path,
    expected_selection_sha256: str = SELECTION_ARTIFACT_SHA256,
) -> dict[str, Any]:
    """Create anonymized audio/review sheets and a separate restricted mapping key.

    The input may be a COMPLETE full corpus or an explicit-ID subset covering
    the frozen review items. Validated duration exclusions remain in the
    restricted key and are never replaced; reviewer sheets contain available
    clips only. A matching PASS validation receipt is mandatory.
    Outputs are created only when both destinations are new; source files are read
    and copied, never rewritten. Review items remain reserved from model fitting.
    """
    if reviewer_package_path.exists() or restricted_key_path.exists():
        raise FileExistsError("review package and restricted key destinations must be new")
    if reviewer_package_path.resolve() == restricted_key_path.resolve():
        raise ValueError("review package and restricted key must be separate paths")

    run_meta_path = run_dir / "run-metadata.json"
    media_manifest_path = run_dir / "media-manifest.jsonl"
    if not run_meta_path.is_file() or not media_manifest_path.is_file():
        raise FileNotFoundError("completed corpus metadata and media manifest are required")
    run_metadata = json.loads(run_meta_path.read_text(encoding="utf-8"))
    if run_metadata.get("status") != "COMPLETE":
        raise ValueError("acquisition is not COMPLETE; refusing partial review package")
    manifest_bytes = media_manifest_path.read_bytes()
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    if run_metadata.get("media_manifest_sha256") != manifest_sha256:
        raise ValueError("media manifest hash differs from completed run metadata")

    validation = json.loads(validation_report_path.read_text(encoding="utf-8"))
    if validation.get("status") != "PASS":
        raise ValueError("a PASS corpus validation report is required")
    validation_scope = validation.get("validation_scope", "full_candidate_corpus")
    if validation_scope not in {"full_candidate_corpus", "explicit_id_subset"}:
        raise ValueError("validation report has an unsupported scope")
    if validation.get("media_manifest_sha256") != manifest_sha256:
        raise ValueError("validation report is for a different media manifest")
    if validation.get("unique_sound_ids") != run_metadata.get("completed_examples"):
        raise ValueError("validation report count differs from the completed corpus")

    selection_bytes = selection_path.read_bytes()
    if _sha256_bytes(selection_bytes) != expected_selection_sha256:
        raise ValueError("frozen review selection SHA-256 mismatch")
    selection = json.loads(selection_bytes)
    if selection.get("selected_count") != SAMPLE_COUNT:
        raise ValueError("frozen selection count differs from the registered sample")
    selected = selection.get("selected")
    if not isinstance(selected, list) or len(selected) != SAMPLE_COUNT:
        raise ValueError("frozen selection rows are missing or malformed")
    sample_ids = [str(row.get("sound_id", "")) for row in selected]
    sample_order_hash = _sha256_bytes(("\n".join(sample_ids) + "\n").encode("utf-8"))
    if sample_order_hash != SAMPLE_ID_ORDER_SHA256 or len(set(sample_ids)) != SAMPLE_COUNT:
        raise ValueError("frozen sample ID order/hash mismatch")
    if validation_scope == "explicit_id_subset":
        expected_subset_hash = _sha256_bytes("\n".join(sorted(sample_ids)).encode("utf-8"))
        if (
            run_metadata.get("selection_policy") != "explicit_ids"
            or run_metadata.get("selected_ids_sha256") != expected_subset_hash
        ):
            raise ValueError("subset acquisition does not match the complete frozen review sample")

    taxonomy = _read_taxonomy(metadata_zip)
    taxonomy_by_label = {row["class_key"]: row for row in taxonomy}
    if any(row.get("class") not in taxonomy_by_label for row in selected):
        raise ValueError("frozen sample includes a label outside the pinned 23-class taxonomy")

    records = _read_jsonl(media_manifest_path)
    by_id = {str(row.get("sound_id", "")): row for row in records}
    if len(by_id) != len(records):
        raise ValueError("completed corpus contains duplicate sound IDs")
    exclusion_path = run_dir / "duration-exclusions.jsonl"
    exclusion_bytes = exclusion_path.read_bytes() if exclusion_path.is_file() else b""
    if exclusion_bytes and not exclusion_bytes.endswith(b"\n"):
        raise ValueError("duration exclusion manifest ends with an incomplete JSONL record")
    exclusions = _read_jsonl(exclusion_path) if exclusion_bytes else []
    exclusion_hash = _sha256_bytes(exclusion_bytes)
    if exclusions and run_metadata.get("duration_exclusions_sha256") != exclusion_hash:
        raise ValueError("duration exclusion hash differs from completed run metadata")
    exclusions_by_id = {str(row.get("sound_id", "")): row for row in exclusions}
    if len(exclusions_by_id) != len(exclusions) or "" in exclusions_by_id:
        raise ValueError("duration exclusion manifest contains duplicate or missing IDs")
    if by_id.keys() & exclusions_by_id.keys():
        raise ValueError("a sound ID appears in both the media and exclusion manifests")
    if (
        run_metadata.get("completed_examples") != len(records)
        or run_metadata.get("excluded_examples", 0) != len(exclusions)
        or validation.get("duration_excluded_examples", 0) != len(exclusions)
    ):
        raise ValueError("duration exclusions differ between acquisition and validation")
    missing_ids = set(sample_ids) - by_id.keys()
    if missing_ids - exclusions_by_id.keys():
        raise ValueError("review sample is missing records without a validated duration exclusion")

    secret = secrets.token_bytes(32)
    key_rows: list[dict[str, str]] = []
    item_rows: list[dict[str, str]] = []
    for selected_row in selected:
        sound_id = str(selected_row["sound_id"])
        if sound_id in missing_ids:
            exclusion = exclusions_by_id[sound_id]
            if (
                exclusion.get("exclusion_reason") != "duration_exceeds_30_seconds"
                or exclusion.get("class") != selected_row.get("class")
                or str(exclusion.get("uploader", "")).casefold()
                != str(selected_row.get("uploader", "")).casefold()
            ):
                raise ValueError(f"duration exclusion does not match frozen sample row {sound_id}")
            key_rows.append(
                {
                    "sound_id": sound_id,
                    "source_class": str(selected_row["class"]),
                    "uploader": str(selected_row["uploader"]),
                    "review_status": "excluded_duration",
                    "exclusion_reason": "duration_exceeds_30_seconds",
                }
            )
            continue
        source_record = by_id[sound_id]
        if (
            source_record.get("class") != selected_row.get("class")
            or str(source_record.get("uploader", "")).casefold()
            != str(selected_row.get("uploader", "")).casefold()
        ):
            raise ValueError(f"selected label/uploader disagrees with corpus for {sound_id}")
        relative_path = Path(str(source_record.get("relative_path", "")))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"unsafe media path in corpus manifest for {sound_id}")
        source_path = (run_dir / relative_path).resolve()
        if not source_path.is_relative_to(run_dir.resolve()) or not source_path.is_file():
            raise ValueError(f"selected media is missing or outside corpus for {sound_id}")
        source_hash = _sha256_file(source_path)
        if source_hash != source_record.get("file_sha256"):
            raise ValueError(f"selected media hash mismatch for {sound_id}")
        blind_id = _opaque_id(secret, sound_id)
        key_rows.append(
            {
                "blind_id": blind_id,
                "sound_id": sound_id,
                "source_class": str(selected_row["class"]),
                "uploader": str(selected_row["uploader"]),
                "relative_path": relative_path.as_posix(),
                "source_file_sha256": source_hash,
                "file_sha256": "",
                "review_status": "reviewable",
            }
        )
        item_rows.append({"blind_id": blind_id, "source_path": str(source_path)})

    reviewable_count = len(item_rows)
    excluded_count = SAMPLE_COUNT - reviewable_count
    if len({row["blind_id"] for row in item_rows}) != reviewable_count:
        raise ValueError("opaque review IDs collided")

    reviewer_package_path.parent.mkdir(parents=True, exist_ok=True)
    restricted_key_path.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(
        tempfile.mkdtemp(
            prefix="bsd35kcs-blind-review-", dir=reviewer_package_path.parent
        )
    )
    temp_package = temp_root / "reviewer-package"
    temp_key = temp_root / "restricted-key.json"
    try:
        audio_dir = temp_package / "audio"
        audio_dir.mkdir(parents=True)
        key_by_blind_id = {row.get("blind_id"): row for row in key_rows if row.get("blind_id")}
        for row in item_rows:
            clean_hash = _copy_wav_without_metadata(
                Path(row["source_path"]), audio_dir / f"{row['blind_id']}.wav"
            )
            row["file_sha256"] = clean_hash
            key_by_blind_id[row["blind_id"]]["file_sha256"] = clean_hash

        code_labels = [row["class_key"] for row in taxonomy]
        reviewer_order_hashes: dict[str, str] = {}
        for reviewer_number in (1, 2):
            # Independent, opaque order per reviewer; keep source class and IDs out.
            order = sorted(
                (row["blind_id"] for row in item_rows),
                key=lambda blind_id: _opaque_id(
                    hmac.new(
                        secret,
                        f"reviewer-{reviewer_number}".encode(),
                        hashlib.sha256,
                    ).digest(),
                    blind_id,
                ),
            )
            output = io.StringIO(newline="")
            writer = csv.DictWriter(
                output,
                fieldnames=[
                    "blind_id",
                    "audio_file",
                    "judgment",
                    "confidence_1_to_5",
                    "ambiguous_reason",
                    "notes",
                ],
            )
            writer.writeheader()
            for blind_id in order:
                writer.writerow(
                    {
                        "blind_id": blind_id,
                        "audio_file": f"audio/{blind_id}.wav",
                        "judgment": "",
                        "confidence_1_to_5": "",
                        "ambiguous_reason": "",
                        "notes": "",
                    }
                )
            reviewer_bytes = output.getvalue().encode("utf-8")
            (temp_package / f"reviewer-{reviewer_number}.csv").write_bytes(reviewer_bytes)
            reviewer_order_hashes[str(reviewer_number)] = _sha256_bytes(
                "\n".join(order).encode("utf-8")
            )

        taxonomy_lines = ["Choose the best matching taxonomy class for each sound.\n", "\n"]
        for row in taxonomy:
            hierarchy = " / ".join(part for part in (row["top_level"], row["second_level"]) if part)
            examples = row.get("examples", "").strip()
            taxonomy_lines.append(f"{row['class_key']} — {hierarchy}: {row['description']}")
            if examples:
                taxonomy_lines.append(f"Examples: {examples}")
            taxonomy_lines.append("")
        instructions = (
            "BSD35k-CS blinded audio label review\n"
            "\n"
            "Listen to each clip without looking up its origin. Select one taxonomy code, "
            "or enter AMBIGUOUS_OR_OTHER when the clip is unclear or outside the listed "
            "classes. Do not consult another reviewer before submitting your own sheet. "
            "Use confidence 1 (low) to 5 (high); describe uncertainty without guessing "
            "from file names. Keep this package separate from any model fitting.\n\n"
            + "\n".join(taxonomy_lines)
            + "\nValid judgments: "
            + ", ".join(code_labels)
            + ", AMBIGUOUS_OR_OTHER\n"
        )
        (temp_package / "instructions.txt").write_text(instructions, encoding="utf-8")
        package_manifest = {
            "schema_version": 2,
            "study_id": "bsd35kcs-blind-label-review-v1-metadata-stripped-v2",
            "status": "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED",
            "sample_count": SAMPLE_COUNT,
            "reviewable_count": reviewable_count,
            "duration_excluded_count": excluded_count,
            "sample_id_order_sha256": sample_order_hash,
            "source_media_manifest_sha256": manifest_sha256,
            "validation_scope": validation_scope,
            "corpus_validation": "PASS_WITH_EXPLICIT_DURATION_EXCLUSIONS"
            if excluded_count
            else "PASS",
            "reviewer_order_sha256": reviewer_order_hashes,
            "audio_sha256_set": _sha256_bytes(
                "\n".join(sorted(row["file_sha256"] for row in item_rows)).encode("utf-8")
            ),
            "audio_metadata_policy": (
                "RIFF fmt and data chunks only; all other chunks removed"
            ),
            "source_labels_or_ids_included": False,
            "reviewed_examples_reserved_from_fitting": True,
            "sealed_evaluation_accessed": False,
        }
        (temp_package / "package-manifest.json").write_text(
            json.dumps(package_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        key_payload = {
            "schema_version": 2,
            "study_id": "bsd35kcs-blind-label-review-v1-metadata-stripped-v2",
            "status": "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS",
            "opaque_id_key_hex": secret.hex(),
            "sample_id_order_sha256": sample_order_hash,
            "source_media_manifest_sha256": manifest_sha256,
            "selection_artifact_sha256": expected_selection_sha256,
            "rows": key_rows,
        }
        temp_key.write_text(
            json.dumps(key_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temp_package, reviewer_package_path)
        os.replace(temp_key, restricted_key_path)
        return {
            "status": "PASS",
            "sample_count": SAMPLE_COUNT,
            "reviewable_count": reviewable_count,
            "duration_excluded_count": excluded_count,
            "reviewer_package": str(reviewer_package_path),
            "restricted_key": str(restricted_key_path),
            "media_manifest_sha256": manifest_sha256,
            "sample_id_order_sha256": sample_order_hash,
        }
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("validation_report", type=Path)
    parser.add_argument("selection_json", type=Path)
    parser.add_argument("metadata_zip", type=Path)
    parser.add_argument("--reviewer-package", required=True, type=Path)
    parser.add_argument("--restricted-key", required=True, type=Path)
    parser.add_argument("--expected-selection-sha256", default=SELECTION_ARTIFACT_SHA256)
    args = parser.parse_args()
    result = build_review_package(
        run_dir=args.run_dir,
        validation_report_path=args.validation_report,
        selection_path=args.selection_json,
        metadata_zip=args.metadata_zip,
        reviewer_package_path=args.reviewer_package,
        restricted_key_path=args.restricted_key,
        expected_selection_sha256=args.expected_selection_sha256,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
