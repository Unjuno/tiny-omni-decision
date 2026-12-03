"""Validate and summarize blinded reviews of exact-duplicate BSD35k-CS media."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

AMBIGUOUS = "AMBIGUOUS_OR_OTHER"
EXPECTED_PACKAGE_MANIFEST_SHA256 = (
    "6fdbd39ced21c575bc4034278f04e702b869f51848f244592d72e50a5bf6b573"
)
EXPECTED_RENDERED_TAXONOMY_SHA256 = (
    "ffeb4ae7dd379903d9dda86212cc73583638e57f5843c4794d024d9dc1b5a80b"
)
REQUIRED_FIELDS = {
    "blind_id",
    "audio_file",
    "judgment",
    "confidence_1_to_5",
    "ambiguous_reason",
    "notes",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_responses(
    path: Path, *, expected_ids: set[str], expected_order_hash: str, labels: set[str]
) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not REQUIRED_FIELDS.issubset(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required response columns")
        result: dict[str, dict[str, str]] = {}
        order: list[str] = []
        for raw in reader:
            blind_id = str(raw.get("blind_id", "")).strip()
            if not blind_id or blind_id in result or blind_id not in expected_ids:
                raise ValueError(f"{path.name} has a missing, repeated or unknown blind ID")
            if str(raw.get("audio_file", "")).strip() != f"audio/{blind_id}.wav":
                raise ValueError(f"{path.name} audio path does not match its blind ID")
            order.append(blind_id)
            judgment = str(raw.get("judgment", "")).strip()
            if judgment != AMBIGUOUS:
                judgment = judgment.casefold()
                if judgment not in labels:
                    raise ValueError(f"{path.name} has an invalid or missing taxonomy judgment")
            try:
                confidence = int(str(raw.get("confidence_1_to_5", "")).strip())
            except ValueError as exc:
                raise ValueError(f"{path.name} has a missing or invalid confidence") from exc
            if not 1 <= confidence <= 5:
                raise ValueError(f"{path.name} confidence must be between 1 and 5")
            reason = str(raw.get("ambiguous_reason", "")).strip()
            if judgment == AMBIGUOUS and not reason:
                raise ValueError(f"{path.name} must explain an ambiguous-or-other judgment")
            result[blind_id] = {
                "judgment": judgment,
                "confidence_1_to_5": str(confidence),
                "ambiguous_reason": reason,
            }
    if _sha256("\n".join(order).encode()) != expected_order_hash:
        raise ValueError(f"{path.name} order hash differs from the package manifest")
    if set(result) != set(expected_ids):
        raise ValueError(f"{path.name} is incomplete")
    return result


def score_duplicate_reviews(
    *,
    package_dir: Path,
    restricted_key_path: Path,
    reviewer_one_path: Path,
    reviewer_two_path: Path,
) -> dict[str, Any]:
    """Score only the exact pinned duplicate-review package; never admit it for fitting."""
    package_manifest_path = package_dir / "package-manifest.json"
    package_manifest_bytes = package_manifest_path.read_bytes()
    if _sha256(package_manifest_bytes) != EXPECTED_PACKAGE_MANIFEST_SHA256:
        raise ValueError("review package manifest differs from the pinned duplicate package")
    package_manifest = json.loads(package_manifest_bytes)
    if package_manifest.get("audio_metadata_policy") != (
        "RIFF fmt and data chunks only; all other chunks removed"
    ):
        raise ValueError("review audio is not verified as metadata-stripped")
    key_bytes = restricted_key_path.read_bytes()
    key = json.loads(key_bytes)
    if key.get("status") != "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS":
        raise ValueError("restricted key has an unexpected status")
    if package_manifest.get("status") != "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED":
        raise ValueError("review package manifest has an unexpected status")
    if package_manifest.get("reserved_from_fitting") is not True:
        raise ValueError("review package is not marked reserved from fitting")
    if package_manifest.get("sealed_evaluation_accessed") is not False:
        raise ValueError("review package reports sealed-evaluation access")
    if package_manifest.get("source_labels_or_ids_included") is not False:
        raise ValueError("review-facing package is not blinded")
    if package_manifest.get("source_manifest_sha256") != key.get("source_manifest_sha256"):
        raise ValueError("restricted key and package bind different source manifests")
    taxonomy_bytes = (package_dir / "taxonomy.txt").read_bytes()
    if _sha256(taxonomy_bytes) != EXPECTED_RENDERED_TAXONOMY_SHA256:
        raise ValueError("review package rendered taxonomy differs from the pinned artifact")
    labels = {
        line.split(" — ", 1)[0].strip().casefold()
        for line in taxonomy_bytes.decode("utf-8").splitlines()
        if " — " in line
    }
    if not labels:
        raise ValueError("review package contains no taxonomy class codes")

    rows = key.get("rows")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("restricted key must contain the duplicate review rows")
    by_id = {str(row.get("blind_id", "")): row for row in rows}
    if "" in by_id or len(by_id) != len(rows):
        raise ValueError("restricted key has missing or duplicate blind IDs")
    source_ids = [str(row.get("sound_id", "")) for row in rows]
    if any(not sound_id for sound_id in source_ids) or len(set(source_ids)) != len(source_ids):
        raise ValueError("restricted key has missing or duplicate source IDs")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_labels: set[str] = set()
    for row in rows:
        group_id = str(row.get("duplicate_group_id", ""))
        if not group_id:
            raise ValueError("restricted key has a row without a duplicate group")
        source_labels.add(str(row.get("source_class", "")).casefold())
        groups[group_id].append(row)
    if (
        any(not label for label in source_labels)
        or not source_labels.issubset(labels)
        or any(len(group) < 2 for group in groups.values())
    ):
        raise ValueError("restricted key has an invalid duplicate-group layout")

    declared_groups = {
        str(group.get("group_id", "")): group for group in key.get("duplicate_groups", [])
    }
    if set(declared_groups) != set(groups):
        raise ValueError("restricted key duplicate-group index differs from its rows")
    group_by_hash: dict[str, set[str]] = defaultdict(set)
    for group_id, group_rows in groups.items():
        declared = declared_groups[group_id]
        if declared.get("group_size") != len(group_rows):
            raise ValueError("restricted key duplicate-group count mismatch")
        if len({str(row.get("file_sha256", "")) for row in group_rows}) != 1:
            raise ValueError("restricted key duplicate-group members do not share one media hash")
        group_by_hash[str(group_rows[0]["file_sha256"])].add(group_id)
        if bool(declared.get("cross_class")) != (
            len({str(row["source_class"]).casefold() for row in group_rows}) > 1
        ):
            raise ValueError("restricted key duplicate-group class summary mismatch")
        if declared.get("folds") != sorted({row.get("uploader_fold") for row in group_rows}):
            raise ValueError("restricted key duplicate-group fold summary mismatch")
    if any(len(group_ids) > 1 for group_ids in group_by_hash.values()):
        raise ValueError("restricted key splits identical media across duplicate groups")

    expected_audio_paths: set[str] = set()
    audio_hashes: list[str] = []
    for blind_id, row in by_id.items():
        relative = Path("audio") / f"{blind_id}.wav"
        media_path = (package_dir / relative).resolve()
        if not media_path.is_relative_to(package_dir.resolve()) or not media_path.is_file():
            raise ValueError("review package has a missing or out-of-root audio file")
        digest = _file_sha256(media_path)
        if digest != row.get("file_sha256"):
            raise ValueError("review package audio differs from the restricted key")
        expected_audio_paths.add(relative.as_posix())
        audio_hashes.append(digest)
    audio_root = package_dir / "audio"
    if any(not path.is_file() for path in audio_root.iterdir()):
        raise ValueError("review package audio directory contains a non-file entry")
    actual_audio_paths = {path.relative_to(package_dir).as_posix() for path in audio_root.iterdir()}
    if actual_audio_paths != expected_audio_paths:
        raise ValueError("review package audio file set differs from the restricted key")
    audio_set_hash = _sha256("\n".join(sorted(audio_hashes)).encode())
    if package_manifest.get("audio_sha256_set") != audio_set_hash:
        raise ValueError("review package audio set differs from its package manifest")

    responses = []
    for reviewer_number, path in ((1, reviewer_one_path), (2, reviewer_two_path)):
        reviewer_orders = package_manifest.get("reviewer_order_sha256", {})
        order_hash = str(reviewer_orders.get(str(reviewer_number), ""))
        responses.append(
            _read_responses(
                path,
                expected_ids=set(by_id),
                expected_order_hash=order_hash,
                labels=labels,
            )
        )

    first, second = responses
    item_agreements = sum(
        first[blind_id]["judgment"] == second[blind_id]["judgment"] for blind_id in by_id
    )
    group_summaries = []
    groups_requiring_adjudication = []
    for group_id in sorted(groups):
        group_rows = groups[group_id]
        blind_ids = [str(row["blind_id"]) for row in group_rows]
        source_classes = sorted({str(row["source_class"]).casefold() for row in group_rows})
        first_judgments = sorted({first[blind_id]["judgment"] for blind_id in blind_ids})
        second_judgments = sorted({second[blind_id]["judgment"] for blind_id in blind_ids})
        both_reviewers_consistent = len(first_judgments) == 1 and len(second_judgments) == 1
        reviewers_agree_on_group = both_reviewers_consistent and first_judgments == second_judgments
        reviewer_one_conflicts_with_source = any(
            first[blind_id]["judgment"] not in source_classes for blind_id in blind_ids
        )
        reviewer_two_conflicts_with_source = any(
            second[blind_id]["judgment"] not in source_classes for blind_id in blind_ids
        )
        needs_adjudication = (
            len(source_classes) > 1
            or not both_reviewers_consistent
            or not reviewers_agree_on_group
            or AMBIGUOUS in first_judgments
            or AMBIGUOUS in second_judgments
            or reviewer_one_conflicts_with_source
            or reviewer_two_conflicts_with_source
        )
        if needs_adjudication:
            groups_requiring_adjudication.append(group_id)
        group_summaries.append(
            {
                "duplicate_group_id": group_id,
                "member_count": len(group_rows),
                "source_class_count": len(source_classes),
                "reviewer_one_consistent_within_duplicate_media": len(first_judgments) == 1,
                "reviewer_two_consistent_within_duplicate_media": len(second_judgments) == 1,
                "reviewers_agree_on_duplicate_media": reviewers_agree_on_group,
                "reviewer_one_conflicts_with_source_label": reviewer_one_conflicts_with_source,
                "reviewer_two_conflicts_with_source_label": reviewer_two_conflicts_with_source,
                "requires_adjudication": needs_adjudication,
            }
        )

    publisher_label_agreement = {
        "reviewer_one": sum(
            first[blind_id]["judgment"] == str(row["source_class"]).casefold()
            for blind_id, row in by_id.items()
        ),
        "reviewer_two": sum(
            second[blind_id]["judgment"] == str(row["source_class"]).casefold()
            for blind_id, row in by_id.items()
        ),
    }

    return {
        "status": "REVIEWS_SCORED_CORPUS_NOT_ADMITTED",
        "review_rows": len(rows),
        "duplicate_groups": len(groups),
        "interrater_exact_agreement_count": item_agreements,
        "interrater_exact_agreement_rate": item_agreements / len(rows),
        "ambiguous_judgments": {
            "reviewer_one": sum(row["judgment"] == AMBIGUOUS for row in first.values()),
            "reviewer_two": sum(row["judgment"] == AMBIGUOUS for row in second.values()),
        },
        "publisher_label_agreement_counts_not_ground_truth": publisher_label_agreement,
        "group_summaries": group_summaries,
        "groups_requiring_adjudication": groups_requiring_adjudication,
        "package_manifest_sha256": _sha256(package_manifest_bytes),
        "restricted_key_sha256": _sha256(key_bytes),
        "reviewer_one_sha256": _file_sha256(reviewer_one_path),
        "reviewer_two_sha256": _file_sha256(reviewer_two_path),
        "audio_sha256_set": audio_set_hash,
        "corpus_admitted_for_fitting": False,
        "sealed_evaluation_accessed": False,
        "model_or_gpu_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("restricted_key", type=Path)
    parser.add_argument("reviewer_one_csv", type=Path)
    parser.add_argument("reviewer_two_csv", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("review scoring output must be new")
    report = score_duplicate_reviews(
        package_dir=args.package_dir,
        restricted_key_path=args.restricted_key,
        reviewer_one_path=args.reviewer_one_csv,
        reviewer_two_path=args.reviewer_two_csv,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
