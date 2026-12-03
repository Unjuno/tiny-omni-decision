"""Audit BSD35k-CS metadata only and gate train candidates against BSD10k dev."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        ALLOWED_AUDIO_LICENSES,
        _group_stratified_folds,
        _stable_group_key,
        normalize_license,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_ARCHIVE_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_MEMBER,
    )
except ModuleNotFoundError:  # Executed as a standalone script from this directory.
    from audit_bsd10k_metadata import (  # type: ignore[no-redef]
        ALLOWED_AUDIO_LICENSES,
        _group_stratified_folds,
        _stable_group_key,
        normalize_license,
    )
    from audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_ARCHIVE_SHA256,
    )
    from audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_MEMBER,
    )

RECORD_ID = "19187100"
DOI = "10.5281/zenodo.19187100"
VERSION = "1"
METADATA_MEMBER = "metadata/BSD35k-CS_metadata.csv"
EXPECTED_ARCHIVE_SHA256 = "b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51"
EXPECTED_ARCHIVE_MD5 = "9876254ce2ed845691a9a76efe13fe5a"
EXPECTED_ROWS = 33_829
BST_CLASSES = {
    "fx-a",
    "fx-el",
    "fx-ex",
    "fx-h",
    "fx-m",
    "fx-n",
    "fx-o",
    "fx-v",
    "is-e",
    "is-k",
    "is-p",
    "is-s",
    "is-w",
    "m-m",
    "m-si",
    "m-sp",
    "sp-c",
    "sp-p",
    "sp-s",
    "ss-i",
    "ss-n",
    "ss-s",
    "ss-u",
}
REQUIRED_COLUMNS = {"sound_id", "class", "class_top", "uploader", "license"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_excluded_sound_ids(path: Path, expected_sha256: str) -> tuple[set[str], str]:
    raw_ids = path.read_bytes()
    file_sha256 = _sha256(raw_ids)
    if file_sha256 != expected_sha256.casefold():
        raise ValueError("reserved sound ID file SHA-256 mismatch")
    try:
        lines = raw_ids.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("reserved sound ID file must be UTF-8") from exc
    if any(not line.strip() or line != line.strip() for line in lines):
        raise ValueError("reserved sound ID file contains a blank or non-canonical line")
    ids = set(lines)
    if len(ids) != len(lines):
        raise ValueError("reserved sound ID file contains duplicate IDs")
    if not ids:
        raise ValueError("reserved sound ID file is empty")
    return ids, file_sha256


def _read_pinned_csv(
    path: Path, member_name: str, sha256: str, md5: str, expected_rows: int
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    raw_archive = path.read_bytes()
    got_sha = _sha256(raw_archive)
    got_md5 = hashlib.md5(raw_archive).hexdigest()  # noqa: S324 - publisher MD5 pin
    if got_sha != sha256 or got_md5 != md5:
        raise ValueError(f"archive hash mismatch for {path.name}")
    with zipfile.ZipFile(io.BytesIO(raw_archive)) as archive:
        info = archive.getinfo(member_name)
        if info.file_size > 32_000_000:
            raise ValueError("metadata CSV exceeds the 32 MB audit limit")
        raw_csv = archive.read(member_name)
    rows = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"), newline="")))
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} metadata rows, got {len(rows)}")
    return rows, {
        "filename": path.name,
        "bytes": len(raw_archive),
        "sha256": got_sha,
        "md5": got_md5,
        "csv_member": member_name,
        "csv_member_bytes": len(raw_csv),
        "csv_member_sha256": _sha256(raw_csv),
    }


def _clean_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], Counter[str]]:
    if not rows:
        raise ValueError("metadata contains no rows")
    missing = REQUIRED_COLUMNS - set(rows[0])
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    seen: set[str] = set()
    licenses: Counter[str] = Counter()
    normalized: list[dict[str, str]] = []
    for source in rows:
        row = dict(source)
        sound_id = row["sound_id"].strip()
        uploader = row["uploader"].strip().casefold()
        label = row["class"].strip()
        if not sound_id or sound_id in seen:
            raise ValueError("missing or duplicate sound_id")
        if not uploader or not label:
            raise ValueError(f"missing uploader or class for sound_id {sound_id}")
        seen.add(sound_id)
        row["sound_id"] = sound_id
        row["uploader"] = uploader
        row["class"] = label
        row["class_top"] = row["class_top"].strip()
        row["license_id"] = normalize_license(row["license"])
        licenses[row["license_id"]] += 1
        normalized.append(row)
    return normalized, licenses


def candidate_train_rows(
    bsd35k_rows: list[dict[str, str]],
    bsd10k_rows: list[dict[str, str]],
    *,
    seed: int = 17,
    exclude_sound_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    """Return eligible training rows, excluding any explicitly reserved IDs."""
    rows, _ = _clean_rows(bsd35k_rows)
    legacy_rows, _ = _clean_rows(bsd10k_rows)
    excluded = exclude_sound_ids or set()
    if any(not isinstance(sound_id, str) or not sound_id.strip() for sound_id in excluded):
        raise ValueError("excluded sound IDs must be non-empty strings")
    legacy_eligible = [row for row in legacy_rows if row["license_id"] in ALLOWED_AUDIO_LICENSES]
    legacy_assignment = _group_stratified_folds(legacy_eligible, seed=seed)
    legacy_dev_uploaders = {
        row["uploader"] for row in legacy_eligible if legacy_assignment[row["uploader"]] == 4
    }
    legacy_ids = {row["sound_id"] for row in legacy_rows}
    return [
        row
        for row in rows
        if row["class"] in BST_CLASSES
        and row["license_id"] in ALLOWED_AUDIO_LICENSES
        and row["sound_id"] not in legacy_ids
        and row["uploader"] not in legacy_dev_uploaders
        and row["sound_id"] not in excluded
    ]


def uploader_presence_stratified_folds(
    rows: list[dict[str, str]], *, seed: int = 17, fold_count: int = 5
) -> dict[str, int]:
    """Stratify independent uploader groups by class presence, not clip volume."""
    group_labels: dict[str, set[str]] = {}
    for row in rows:
        group = row["uploader"].strip().casefold()
        label = row["class"].strip()
        group_labels.setdefault(group, set()).add(label)
    if len(group_labels) < fold_count:
        raise ValueError("fewer uploader groups than requested folds")

    total_groups = Counter(label for labels in group_labels.values() for label in labels)
    targets = {label: count / fold_count for label, count in total_groups.items()}
    group_targets = len(group_labels) / fold_count
    order = sorted(
        group_labels,
        key=lambda group: (
            -sum(1 / total_groups[label] for label in sorted(group_labels[group])),
            _stable_group_key(seed, group),
        ),
    )
    fold_labels = [Counter() for _ in range(fold_count)]
    fold_group_counts = [0] * fold_count
    assignment: dict[str, int] = {}
    for group in order:
        scores: list[tuple[float, bytes, int]] = []
        for fold in range(fold_count):
            class_delta = sum(
                (
                    (fold_labels[fold][label] + 1 - targets[label]) ** 2
                    - (fold_labels[fold][label] - targets[label]) ** 2
                )
                / (targets[label] + 1)
                for label in sorted(group_labels[group])
            )
            old_size_error = fold_group_counts[fold] - group_targets
            new_size_error = old_size_error + 1
            group_delta = 0.15 * (new_size_error**2 - old_size_error**2) / (group_targets + 1)
            scores.append(
                (
                    class_delta + group_delta,
                    _stable_group_key(seed, f"{group}|fold={fold}"),
                    fold,
                )
            )
        selected_fold = min(scores)[2]
        assignment[group] = selected_fold
        fold_labels[selected_fold].update(group_labels[group])
        fold_group_counts[selected_fold] += 1
    return assignment


def media_identity_grouped_folds(
    rows: list[dict[str, str]],
    media_sha256_by_id: dict[str, str],
    *,
    seed: int = 17,
    fold_count: int = 5,
) -> dict[str, int]:
    """Assign uploader groups to folds, joining groups linked by identical media."""
    uploader_by_id = {
        row["sound_id"].strip(): row["uploader"].strip().casefold() for row in rows
    }
    if len(uploader_by_id) != len(rows):
        raise ValueError("split rows contain duplicate sound IDs")
    if set(uploader_by_id) != set(media_sha256_by_id):
        raise ValueError("media hash IDs must exactly match split rows")

    parent = {uploader: uploader for uploader in set(uploader_by_id.values())}

    def find(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            root, child = sorted((left_root, right_root))
            parent[child] = root

    uploader_by_hash: dict[str, str] = {}
    for sound_id in sorted(uploader_by_id):
        digest = media_sha256_by_id[sound_id].strip().casefold()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"invalid media SHA-256 for sound ID {sound_id}")
        uploader = uploader_by_id[sound_id]
        previous = uploader_by_hash.setdefault(digest, uploader)
        union(previous, uploader)

    group_labels: dict[str, set[str]] = {}
    for row in rows:
        root = find(row["uploader"].strip().casefold())
        group_labels.setdefault(root, set()).add(row["class"].strip())
    if len(group_labels) < fold_count:
        raise ValueError("fewer media-identity source groups than requested folds")

    total_groups = Counter(label for labels in group_labels.values() for label in labels)
    targets = {label: count / fold_count for label, count in total_groups.items()}
    group_targets = len(group_labels) / fold_count
    order = sorted(
        group_labels,
        key=lambda group: (
            -sum(1 / total_groups[label] for label in sorted(group_labels[group])),
            _stable_group_key(seed, group),
        ),
    )
    fold_labels = [Counter() for _ in range(fold_count)]
    fold_group_counts = [0] * fold_count
    component_assignment: dict[str, int] = {}
    for group in order:
        scores: list[tuple[float, bytes, int]] = []
        for fold in range(fold_count):
            class_delta = sum(
                (
                    (fold_labels[fold][label] + 1 - targets[label]) ** 2
                    - (fold_labels[fold][label] - targets[label]) ** 2
                )
                / (targets[label] + 1)
                for label in sorted(group_labels[group])
            )
            old_size_error = fold_group_counts[fold] - group_targets
            new_size_error = old_size_error + 1
            group_delta = 0.15 * (new_size_error**2 - old_size_error**2) / (group_targets + 1)
            scores.append(
                (
                    class_delta + group_delta,
                    _stable_group_key(seed, f"{group}|fold={fold}"),
                    fold,
                )
            )
        selected_fold = min(scores)[2]
        component_assignment[group] = selected_fold
        fold_labels[selected_fold].update(group_labels[group])
        fold_group_counts[selected_fold] += 1
    return {
        uploader: component_assignment[find(uploader)] for uploader in sorted(parent)
    }


def audit_metadata(
    bsd35k_rows: list[dict[str, str]],
    bsd10k_rows: list[dict[str, str]],
    *,
    seed: int = 17,
    exclude_sound_ids: set[str] | None = None,
    exclude_sound_ids_sha256: str | None = None,
) -> dict[str, Any]:
    rows, license_counts = _clean_rows(bsd35k_rows)
    legacy_rows, _ = _clean_rows(bsd10k_rows)
    legacy_eligible = [
        row for row in legacy_rows if normalize_license(row["license"]) in ALLOWED_AUDIO_LICENSES
    ]
    legacy_assignment = _group_stratified_folds(legacy_eligible, seed=seed)
    legacy_dev_uploaders = {
        row["uploader"].strip().casefold()
        for row in legacy_eligible
        if legacy_assignment[row["uploader"].strip()] == 4
    }
    legacy_ids = {row["sound_id"].strip() for row in legacy_rows}

    bsd10k_group_overlap = {row["uploader"] for row in rows} & {
        row["uploader"].strip().casefold() for row in legacy_rows
    }
    bsd10k_dev_group_overlap = {row["uploader"] for row in rows} & legacy_dev_uploaders
    bsd10k_id_overlap = {row["sound_id"] for row in rows} & legacy_ids

    valid_label_license = [
        row
        for row in rows
        if row["class"] in BST_CLASSES and row["license_id"] in ALLOWED_AUDIO_LICENSES
    ]
    excluded_ids = exclude_sound_ids or set()
    candidate_before_exclusion = candidate_train_rows(bsd35k_rows, bsd10k_rows, seed=seed)
    candidate_before_ids = {row["sound_id"] for row in candidate_before_exclusion}
    exclusion_overlap = candidate_before_ids & excluded_ids
    if excluded_ids and not exclusion_overlap:
        raise ValueError("reserved sound IDs do not intersect eligible training candidates")
    candidate = candidate_train_rows(
        bsd35k_rows, bsd10k_rows, seed=seed, exclude_sound_ids=excluded_ids
    )
    candidate_uploaders = {row["uploader"] for row in candidate}
    class_uploader_counts: dict[str, Counter[str]] = {}
    for row in candidate:
        class_uploader_counts.setdefault(row["class"], Counter())[row["uploader"]] += 1
    candidate_fold_class_counts: dict[str, dict[str, int]] = {}
    if len(candidate_uploaders) >= 5:
        candidate_fold_assignment = _group_stratified_folds(candidate, seed=seed)
        candidate_fold_class_counts = {
            str(fold): dict(
                sorted(
                    Counter(
                        row["class"]
                        for row in candidate
                        if candidate_fold_assignment[row["uploader"]] == fold
                    ).items()
                )
            )
            for fold in range(5)
        }
    uploader_fold_assignment = (
        uploader_presence_stratified_folds(candidate, seed=seed)
        if len(candidate_uploaders) >= 5
        else {}
    )
    uploader_class_labels: dict[str, set[str]] = {}
    for label, groups in class_uploader_counts.items():
        for uploader in groups:
            uploader_class_labels.setdefault(uploader, set()).add(label)
    uploader_fold_group_counts = {
        str(fold): sum(value == fold for value in uploader_fold_assignment.values())
        for fold in range(5)
    }
    uploader_fold_class_groups = {
        str(fold): dict(
            sorted(
                Counter(
                    label
                    for uploader, fold_value in uploader_fold_assignment.items()
                    if fold_value == fold
                    for label in uploader_class_labels[uploader]
                ).items()
            )
        )
        for fold in range(5)
    }
    uploader_fold_example_counts = (
        {
            str(fold): sum(
                uploader_fold_assignment[row["uploader"]] == fold for row in candidate
            )
            for fold in range(5)
        }
        if uploader_fold_assignment
        else {}
    )
    uploader_fold_id_hashes = {
        str(fold): _sha256(
            "\n".join(
                sorted(
                    row["sound_id"]
                    for row in candidate
                    if uploader_fold_assignment[row["uploader"]] == fold
                )
            ).encode()
        )
        for fold in range(5)
    } if uploader_fold_assignment else {}
    uploader_fold_group_hashes = {
        str(fold): _sha256(
            "\n".join(
                sorted(
                    uploader
                    for uploader, fold_value in uploader_fold_assignment.items()
                    if fold_value == fold
                )
            ).encode()
        )
        for fold in range(5)
    } if uploader_fold_assignment else {}
    uploader_assignment_hash = (
        _sha256(
            "\n".join(
                f"{uploader}\t{fold}"
                for uploader, fold in sorted(uploader_fold_assignment.items())
            ).encode()
        )
        if uploader_fold_assignment
        else None
    )
    return {
        "source": {
            "record_id": RECORD_ID,
            "doi": DOI,
            "version": VERSION,
            "metadata_rows": len(rows),
            "unique_sound_ids": len({row["sound_id"] for row in rows}),
            "unique_uploaders": len({row["uploader"] for row in rows}),
            "upload_window_claim": (
                "2025-04-01 through 2026-01-27 inclusive; publisher metadata, "
                "not row-level verified"
            ),
        },
        "per_file_license_counts": dict(sorted(license_counts.items())),
        "license_allowlist": sorted(ALLOWED_AUDIO_LICENSES),
        "bst_23_class_allowlist": sorted(BST_CLASSES),
        "all_rows_allowlisted_class_and_license": len(valid_label_license),
        "excluded_non_allowlisted_label_or_license": len(rows) - len(valid_label_license),
        "eligible_class_counts": dict(
            sorted(Counter(row["class"] for row in valid_label_license).items())
        ),
        "eligible_unique_uploaders": len({row["uploader"] for row in valid_label_license}),
        "bsd10k_overlap": {
            "all_metadata_sound_id_overlap": len(bsd10k_id_overlap),
            "uploader_overlap_with_all_bsd10k": len(bsd10k_group_overlap),
            "uploader_overlap_with_bsd10k_seed17_validation": len(bsd10k_dev_group_overlap),
        },
        "train_only_candidate_after_dev_identity_exclusion": {
            "examples_before_reserved_id_exclusion": len(candidate_before_exclusion),
            "reserved_id_exclusions": len(exclusion_overlap),
            "reserved_id_list_count": len(excluded_ids),
            "reserved_id_list_canonical_sha256": (
                _sha256("\n".join(sorted(excluded_ids)).encode()) if excluded_ids else None
            ),
            "reserved_id_list_file_sha256": exclude_sound_ids_sha256,
            "examples": len(candidate),
            "unique_sound_ids": len({row["sound_id"] for row in candidate}),
            "unique_uploaders": len(candidate_uploaders),
            "sound_id_overlap_with_bsd10k": len(
                {row["sound_id"] for row in candidate} & legacy_ids
            ),
            "uploader_overlap_with_bsd10k_validation": len(
                candidate_uploaders & legacy_dev_uploaders
            ),
            "class_counts": dict(sorted(Counter(row["class"] for row in candidate).items())),
            "sample_id_sha256": _sha256(
                "\n".join(sorted(row["sound_id"] for row in candidate)).encode()
            ),
        },
        "candidate_uploader_concentration": {
            label: {
                "examples": sum(groups.values()),
                "unique_uploaders": len(groups),
                "largest_uploader_examples": max(groups.values()),
                "largest_uploader_share": max(groups.values()) / sum(groups.values()),
            }
            for label, groups in sorted(class_uploader_counts.items())
        },
        "candidate_grouped_5fold_split_diagnostic": {
            "seed": seed,
            "group_key": "casefolded uploader",
            "status": "AUDITED" if candidate_fold_class_counts else "INSUFFICIENT_GROUPS",
            "fold_sizes": {
                fold: sum(candidate_fold_class_counts[fold].values())
                for fold in candidate_fold_class_counts
            },
            "fold_class_counts": candidate_fold_class_counts,
            "class_folds_missing_support": {
                label: sum(label not in counts for counts in candidate_fold_class_counts.values())
                for label in sorted(class_uploader_counts)
            } if candidate_fold_class_counts else {},
            "purpose": "split quality diagnostic only; not an approved final split",
        },
        "candidate_uploader_presence_5fold_split": {
            "seed": seed,
            "group_key": "casefolded uploader",
            "status": "AUDITED" if uploader_fold_assignment else "INSUFFICIENT_GROUPS",
            "objective": "balance unique uploader presence per class; do not balance clip counts",
            "fold_unique_uploaders": uploader_fold_group_counts,
            "fold_uploader_sha256": uploader_fold_group_hashes,
            "fold_sound_id_sha256": uploader_fold_id_hashes,
            "uploader_fold_assignment_sha256": uploader_assignment_hash,
            "fold_class_uploader_groups": uploader_fold_class_groups,
            "fold_example_counts_for_context": uploader_fold_example_counts,
            "class_folds_missing_group_support": {
                label: sum(label not in counts for counts in uploader_fold_class_groups.values())
                for label in sorted(class_uploader_counts)
            } if uploader_fold_assignment else {},
            "purpose": (
                "pre-registered grouped evaluation candidate; report uploader-"
                "weighted and clip-weighted metrics"
            ),
        },
        "metadata_shortcut_fields_present": ["title", "tags", "description"],
        "confidence_available": any(row.get("confidence", "").strip() for row in rows),
        "validation_status": (
            "BSD10k public-development split only; BSD35k-CS is proposed "
            "training augmentation, not validation or blind audit"
        ),
    }


def audit_archives(
    bsd35k_zip: Path,
    bsd10k_zip: Path,
    *,
    seed: int = 17,
    exclude_sound_ids: set[str] | None = None,
    exclude_sound_ids_sha256: str | None = None,
) -> dict[str, Any]:
    bsd35k_rows, bsd35k_pin = _read_pinned_csv(
        bsd35k_zip, METADATA_MEMBER, EXPECTED_ARCHIVE_SHA256, EXPECTED_ARCHIVE_MD5, EXPECTED_ROWS
    )
    bsd10k_rows, bsd10k_pin = _read_pinned_csv(
        bsd10k_zip,
        BSD10K_MEMBER,
        BSD10K_ARCHIVE_SHA256,
        "4c62c705fc39b83cd351098ab314274c",
        10_956,
    )
    result = audit_metadata(
        bsd35k_rows,
        bsd10k_rows,
        seed=seed,
        exclude_sound_ids=exclude_sound_ids,
        exclude_sound_ids_sha256=exclude_sound_ids_sha256,
    )
    result["archives"] = {"bsd35kcs_metadata": bsd35k_pin, "bsd10k_reference_metadata": bsd10k_pin}
    result["split_seed_for_reference_validation"] = seed
    result["audio_media_accessed"] = False
    result["precomputed_features_accessed"] = False
    result["model_or_gpu_used"] = False
    result["dcase_evaluation_media_or_labels_accessed"] = False
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--exclude-sound-ids",
        type=Path,
        help="one reserved sound_id per line; requires its expected file SHA-256",
    )
    parser.add_argument("--exclude-sound-ids-sha256")
    args = parser.parse_args()
    if (args.exclude_sound_ids is None) != (args.exclude_sound_ids_sha256 is None):
        parser.error("--exclude-sound-ids and --exclude-sound-ids-sha256 must be supplied together")
    exclude_ids: set[str] | None = None
    exclude_file_sha256: str | None = None
    if args.exclude_sound_ids is not None:
        try:
            exclude_ids, exclude_file_sha256 = _read_excluded_sound_ids(
                args.exclude_sound_ids, args.exclude_sound_ids_sha256
            )
        except ValueError as exc:
            parser.error(str(exc))
    result = audit_archives(
        args.bsd35k_metadata_zip,
        args.bsd10k_metadata_zip,
        seed=args.seed,
        exclude_sound_ids=exclude_ids,
        exclude_sound_ids_sha256=exclude_file_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
