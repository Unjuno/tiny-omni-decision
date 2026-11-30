from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_MIT_YOUTUBE_FILENAME = re.compile(r"^yt-([A-Za-z0-9_-]{11})_\d+$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _video_identity(filename: str) -> tuple[str, bool]:
    normalized = filename.replace("\\", "/").rsplit("/", 1)[-1].strip().casefold()
    if not normalized:
        raise ValueError("empty video filename")
    stem = normalized.rsplit(".", 1)[0]
    match = _MIT_YOUTUBE_FILENAME.fullmatch(stem)
    if match:
        return f"youtube:{match.group(1)}", True
    return f"clip:{stem}", False


def _test_filenames(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            raise ValueError("test manifest must contain a filename column")
        filenames: set[str] = set()
        for row in reader:
            filename = row["filename"].strip()
            if not filename or filename in filenames:
                raise ValueError("test manifest has an empty or duplicate filename")
            filenames.add(filename)
    if not filenames:
        raise ValueError("test manifest is empty")
    return filenames


def _parse_votes(row: dict[str, str], filename: str) -> tuple[int, int, int]:
    try:
        votes = (int(row["r1"]), int(row["r2"]), int(row["r3"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid vote counts for {filename}") from exc
    if min(votes) < 0 or sum(votes) != 3:
        raise ValueError(f"vote counts must be non-negative and sum to 3 for {filename}")
    return votes


def _split(group: str, seed: int, validation_basis_points: int) -> str:
    material = f"{seed}\0{group}".encode()
    rank = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % 10_000
    return "validation_candidate" if rank < validation_basis_points else "train_candidate"


def audit_annotations(
    ratings_path: Path,
    test_manifest_path: Path,
    *,
    seed: int = 17,
    validation_fraction: float = 0.2,
) -> dict[str, Any]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between zero and one")
    test_filenames = _test_filenames(test_manifest_path)
    split_basis_points = round(validation_fraction * 10_000)
    if not 0 < split_basis_points < 10_000:
        raise ValueError("validation_fraction rounds to an invalid split")

    test_rows = 0
    test_seen: set[str] = set()
    source_validation_rows = 0
    seen_train_filenames: set[str] = set()
    basename_paths: dict[str, set[str]] = defaultdict(set)
    category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    category_identities: dict[str, set[str]] = defaultdict(set)
    task_votes: Counter[str] = Counter()
    identity_rows: Counter[str] = Counter()
    filename_stem_groups: set[str] = set()
    youtube_id_rows = 0
    youtube_ids: set[str] = set()
    split_rows: Counter[str] = Counter()
    split_groups: dict[str, set[str]] = defaultdict(set)

    with ratings_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"filename", "r1", "r2", "r3", "AVMIT_label", "MIT_label", "video_location"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"ratings table missing required columns: {sorted(required)}")

        for row in reader:
            filename = row["filename"].strip()
            if not filename:
                raise ValueError("ratings table contains an empty filename")
            if filename in test_filenames:
                test_rows += 1
                test_seen.add(filename)
                continue

            location = row["video_location"].strip().casefold()
            if location != "training":
                if location != "validation":
                    raise ValueError(f"unexpected video_location for {filename}: {location!r}")
                source_validation_rows += 1
                continue

            if filename in seen_train_filenames:
                raise ValueError(f"duplicate non-test training filename: {filename}")
            seen_train_filenames.add(filename)
            av_label = row["AVMIT_label"].strip()
            mit_label = row["MIT_label"].strip()
            if not av_label or not mit_label:
                raise ValueError(f"missing class label for {filename}")
            votes = _parse_votes(row, filename)
            identity, has_youtube_id = _video_identity(filename)
            filename_stem_groups.add(
                filename.replace("\\", "/").rsplit("/", 1)[-1].casefold().rsplit(".", 1)[0]
            )
            if has_youtube_id:
                youtube_id_rows += 1
                youtube_ids.add(identity)
            split_name = _split(identity, seed, split_basis_points)

            task_votes.update(
                {
                    "unanimous": int(max(votes) == 3),
                    "two_or_more_agree": int(max(votes) >= 2),
                    "all_three_categories_used": int(max(votes) == 1),
                    "rating_1_votes": votes[0],
                    "rating_2_votes": votes[1],
                    "rating_3_votes": votes[2],
                }
            )
            category_counts[av_label][split_name] += 1
            category_identities[av_label].add(identity)
            identity_rows[identity] += 1
            split_rows[split_name] += 1
            split_groups[split_name].add(identity)
            basename_paths[identity].add(filename.replace("\\", "/").rsplit("/", 1)[0])

    if test_seen != test_filenames:
        missing = len(test_filenames - test_seen)
        raise ValueError(f"test manifest IDs missing from ratings table: {missing}")
    if not seen_train_filenames:
        raise ValueError("no eligible source-training annotations remain")

    collisions = [identity for identity, parents in basename_paths.items() if len(parents) > 1]
    validation_groups = split_groups["validation_candidate"]
    train_groups = split_groups["train_candidate"]
    if train_groups & validation_groups:
        raise AssertionError("derived video identities overlap the candidate split")

    return {
        "schema_version": 1,
        "dataset": "Audiovisual Moments in Time (AVMIT)",
        "source_rows": {
            "public_test_manifest_video_ids": len(test_filenames),
            "test_rows_excluded_before_vote_or_label_access": test_rows,
            "test_manifest_ids_matched": len(test_seen),
            "source_validation_rows_skipped_before_labels": source_validation_rows,
            "source_training_rows_audited": len(seen_train_filenames),
        },
        "isolation": {
            "test_ratings_loaded_or_aggregated": False,
            "test_labels_emitted": False,
            "test_set_used_for_model_selection": False,
            "raw_video_or_feature_payload_loaded": False,
        },
        "video_identity": {
            "filename_stem_groups": len(filename_stem_groups),
            "source_group_proxy_groups": len(identity_rows),
            "source_group_proxy": (
                "parsed MIT yt-<11-character-id>_<offset>; filename stem otherwise"
            ),
            "youtube_source_ids_detected": len(youtube_ids),
            "rows_with_parsed_youtube_source_id": youtube_id_rows,
            "rows_without_parsed_youtube_source_id": len(seen_train_filenames) - youtube_id_rows,
            "groups_with_multiple_rows": sum(count > 1 for count in identity_rows.values()),
            "cross_directory_basename_collision_groups": len(collisions),
            "underlying_source_video_id_available_for_all_rows": youtube_id_rows
            == len(seen_train_filenames),
            "independent_source_group_count_verified": False,
            "perceptual_duplicate_check_performed": False,
        },
        "annotation_quality": {
            "rating_count": 3,
            "votes_per_video_must_sum_to": 3,
            "vote_total": sum(task_votes[f"rating_{index}_votes"] for index in (1, 2, 3)),
            "unanimous_video_count": task_votes["unanimous"],
            "two_or_more_agree_video_count": task_votes["two_or_more_agree"],
            "all_three_categories_used_video_count": task_votes["all_three_categories_used"],
            "rating_vote_counts": {
                str(index): task_votes[f"rating_{index}_votes"] for index in (1, 2, 3)
            },
        },
        "candidate_split_preview": {
            "seed": seed,
            "method": "SHA-256 rank over parsed YouTube ID, filename stem fallback; no labels used",
            "requested_validation_fraction": validation_fraction,
            "train_rows": split_rows["train_candidate"],
            "validation_rows": split_rows["validation_candidate"],
            "train_video_identity_groups": len(train_groups),
            "validation_video_identity_groups": len(validation_groups),
            "identity_group_overlap": 0,
            "not_frozen_for_model_selection": True,
        },
        "per_avmit_label_support": {
            label: {
                "rows": sum(counts.values()),
                "train_rows": counts["train_candidate"],
                "validation_rows": counts["validation_candidate"],
                "video_identity_groups": len(category_identities[label]),
            }
            for label, counts in sorted(category_counts.items())
        },
        "input_hashes": {
            "video_ratings_csv_sha256": _sha256(ratings_path),
            "test_set_csv_sha256": _sha256(test_manifest_path),
        },
        "limitations": [
            "The filename stem is only a clip identity proxy; upstream creator/session identity "
            "is unavailable.",
            "A video-level split does not verify source-video, uploader, or perceptual-content "
            "independence.",
            "The candidate split is a metadata preview and must be reconciled against project "
            "exposure before fitting.",
            "No raw video was accessed; source-media rights remain separate from the CC-BY AVMIT "
            "annotation/embedding record.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit AVMIT annotation support without reading test labels"
    )
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    report = audit_annotations(
        args.ratings,
        args.test_manifest,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "source_rows": report["source_rows"]}, indent=2))


if __name__ == "__main__":
    main()
