"""Integrity audit for the metadata and human labels in 365 Sound Actions.

The audit intentionally does not open or extract any audio, video, or still
image payload. It reads the official overview, statistics, checksum manifest,
and labels ZIP only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

RATER_FILES = tuple(f"Labels/SoundActions_labeling_{name}.csv" for name in "ABC")
MASTER_FILE = "Labels/SoundActions_labels_master.csv"
COMBINED_FILE = "Labels/SoundActions_labeling_combined.csv"
CORRECTIONS_FILE = "label-corrections.csv"
REQUIRED_ARCHIVE_FILES = set((*RATER_FILES, MASTER_FILE, COMBINED_FILE, CORRECTIONS_FILE))
SHA_LINE = re.compile(r"^([0-9a-fA-F]{64})[ \t]+(.+?)\s*$")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_csv(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def _normalize_type(value: str) -> str:
    value = value.strip().lower()
    return {"impulse": "impulsive", "sustain": "sustained"}.get(value, value)


def _parse_sha_manifest(data: bytes) -> dict[str, str]:
    result: dict[str, str] = {}
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        match = SHA_LINE.match(line)
        if not match:
            raise ValueError(f"invalid SHA256SUMS.txt line {line_number}")
        digest, name = match.groups()
        name = name.replace("\\", "/")
        if name in result:
            raise ValueError(f"duplicate checksum entry: {name}")
        result[name] = digest.lower()
    return result


def audit_soundactions_source(
    *,
    overview_path: Path,
    statistics_path: Path,
    sha256sums_path: Path,
    labels_zip_path: Path,
    expected_count: int = 365,
) -> dict[str, Any]:
    overview_bytes = overview_path.read_bytes()
    statistics_bytes = statistics_path.read_bytes()
    checksum_bytes = sha256sums_path.read_bytes()
    labels_zip_bytes = labels_zip_path.read_bytes()
    official_hashes = _parse_sha_manifest(checksum_bytes)

    overview_hash_name = overview_path.name
    statistics_hash_name = statistics_path.name
    for name, data in (
        (overview_hash_name, overview_bytes),
        (statistics_hash_name, statistics_bytes),
    ):
        expected = official_hashes.get(name)
        if expected is not None and _sha256(data) != expected:
            raise ValueError(f"publisher SHA-256 mismatch: {name}")

    overview = _read_csv(overview_bytes)
    if len(overview) != expected_count:
        raise ValueError(f"expected {expected_count} overview rows; got {len(overview)}")

    ids: list[int] = []
    overview_by_id: dict[int, dict[str, str]] = {}
    media_bases: dict[str, set[str]] = {"wav": set(), "mp4": set(), "jpg": set()}
    durations: list[float] = []
    source_urls: set[str] = set()
    for row in overview:
        item_id = int(row["number"])
        ids.append(item_id)
        if item_id in overview_by_id:
            raise ValueError(f"duplicate overview ID: {item_id}")
        overview_by_id[item_id] = row
        duration = float(row["duration_s"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"invalid duration for item {item_id}")
        durations.append(duration)
        for suffix in media_bases:
            filename = row[suffix].strip()
            if not filename:
                raise ValueError(f"missing {suffix} filename for item {item_id}")
            media_bases[suffix].add(filename)
        if row.get("youtube_url", "").strip():
            source_urls.add(row["youtube_url"].strip())
    if sorted(ids) != list(range(1, expected_count + 1)) or len(set(ids)) != expected_count:
        raise ValueError("overview IDs must cover each expected ID exactly once")
    if any(len(names) != expected_count for names in media_bases.values()):
        raise ValueError("overview media filenames must be unique within each modality")

    with zipfile.ZipFile(io.BytesIO(labels_zip_bytes)) as archive:
        members = [item.filename for item in archive.infolist() if not item.is_dir()]
        for member in members:
            path = PurePosixPath(member)
            if path.is_absolute() or ".." in path.parts or re.match(r"^[A-Za-z]:", member):
                raise ValueError(f"unsafe archive member path: {member}")
        missing = REQUIRED_ARCHIVE_FILES - set(members)
        if missing:
            raise ValueError(f"labels ZIP is missing required files: {sorted(missing)}")
        if len(members) != len(set(members)):
            raise ValueError("labels ZIP contains duplicate member paths")
        payloads = {name: archive.read(name) for name in REQUIRED_ARCHIVE_FILES}

    verified_members = {}
    for name, data in payloads.items():
        expected = official_hashes.get(name)
        if expected is None:
            raise ValueError(f"publisher SHA-256 missing for labels member: {name}")
        actual = _sha256(data)
        if actual != expected:
            raise ValueError(f"publisher SHA-256 mismatch: {name}")
        verified_members[name] = actual

    rater_rows = [_read_csv(payloads[name]) for name in RATER_FILES]
    for name, rows in zip(RATER_FILES, rater_rows, strict=True):
        rater_ids = [int(row["SoundAction #"]) for row in rows]
        if rater_ids != list(range(1, expected_count + 1)):
            raise ValueError(f"{name} IDs must cover each expected ID in order")

    master_rows = _read_csv(payloads[MASTER_FILE])
    if len(master_rows) != expected_count:
        raise ValueError("master labels row count does not match overview")
    master_by_id = {int(row["number"]): row for row in master_rows}
    if set(master_by_id) != set(range(1, expected_count + 1)):
        raise ValueError("master labels must cover every expected ID exactly once")

    vote_counts: Counter[str] = Counter()
    majority_counts: Counter[str] = Counter()
    maximum_agreement: Counter[int] = Counter()
    pairwise = Counter()
    pairwise_compared = Counter()
    disagreements = 0
    majority_mismatches = 0
    agree_count_mismatches = 0
    overview_label_mismatches = 0
    overview_agree_count_mismatches = 0
    abstentions = 0
    votes_per_item: Counter[int] = Counter()

    for item_id in range(1, expected_count + 1):
        votes = [_normalize_type(rows[item_id - 1]["Schaffer mass type"]) for rows in rater_rows]
        abstentions += sum(vote in {"unknown", "can't tell", "cant tell"} for vote in votes)
        normalized_votes = [
            "unknown" if vote in {"can't tell", "cant tell"} else vote for vote in votes
        ]
        vote_counts.update(normalized_votes)
        counts = Counter(normalized_votes)
        max_count = max(counts.values())
        maximum_agreement[max_count] += 1
        votes_per_item[sum(vote != "unknown" for vote in normalized_votes)] += 1
        if max_count == 1:
            disagreements += 1
            majority = "unknown"
        else:
            majority = next(label for label, count in counts.items() if count == max_count)
        majority_counts[majority] += 1
        master = master_by_id[item_id]
        if _normalize_type(master["perception_type"]) != majority:
            majority_mismatches += 1
        if int(master["ptype_n_agree"]) != max_count:
            agree_count_mismatches += 1
        overview_row = overview_by_id[item_id]
        if _normalize_type(overview_row["perception_type"]) != majority:
            overview_label_mismatches += 1
        if int(overview_row["raters_agreeing"]) != max_count:
            overview_agree_count_mismatches += 1
        for left, right in ((0, 1), (0, 2), (1, 2)):
            if normalized_votes[left] != "unknown" and normalized_votes[right] != "unknown":
                pair = f"{left + 1}-{right + 1}"
                pairwise_compared[pair] += 1
                pairwise[pair] += normalized_votes[left] == normalized_votes[right]

    if majority_mismatches or agree_count_mismatches:
        raise ValueError(
            "corrected master labels disagree with independent raters: "
            f"labels={majority_mismatches}, agreement={agree_count_mismatches}"
        )
    if overview_label_mismatches or overview_agree_count_mismatches:
        raise ValueError(
            "overview targets disagree with independent raters: "
            f"labels={overview_label_mismatches}, "
            f"agreement={overview_agree_count_mismatches}"
        )

    corrections = _read_csv(payloads[CORRECTIONS_FILE])
    statistics = json.loads(statistics_bytes)
    reported_labels = {
        _normalize_type(label): int(count)
        for label, count in statistics["perception_type"].items()
        if int(count) > 0
    }
    if dict(majority_counts) != reported_labels:
        raise ValueError("recomputed majority labels disagree with publisher statistics")

    return {
        "schema_version": 1,
        "audit_scope": "metadata_and_human_labels_only_no_media",
        "items": expected_count,
        "input_sha256": {
            "overview.csv": _sha256(overview_bytes),
            "statistics.json": _sha256(statistics_bytes),
            "SHA256SUMS.txt": _sha256(checksum_bytes),
            "sound-actions-labels.zip": _sha256(labels_zip_bytes),
        },
        "overview_id_order_sha256": _sha256(
            ("\n".join(str(item_id) for item_id in ids) + "\n").encode()
        ),
        "media_filenames_unique": {key: len(value) for key, value in media_bases.items()},
        "unique_source_urls": len(source_urls),
        "duration_seconds": {
            "min": min(durations),
            "median": sorted(durations)[len(durations) // 2],
            "max": max(durations),
        },
        "raw_rater_vote_counts": dict(sorted(vote_counts.items())),
        "majority_target_counts": dict(sorted(majority_counts.items())),
        "max_rater_agreement_counts": {
            str(key): maximum_agreement[key] for key in sorted(maximum_agreement)
        },
        "items_with_three_distinct_votes": disagreements,
        "non_abstaining_votes_per_item": {
            str(key): votes_per_item[key] for key in sorted(votes_per_item)
        },
        "rater_abstentions": abstentions,
        "pairwise_agreement": {
            pair: {
                "same": int(pairwise[pair]),
                "compared": int(pairwise_compared[pair]),
                "fraction": pairwise[pair] / pairwise_compared[pair],
            }
            for pair, count in sorted(pairwise.items())
        },
        "corrected_master_mismatches": {
            "perception_type": majority_mismatches,
            "ptype_n_agree": agree_count_mismatches,
        },
        "overview_mismatches": {
            "perception_type": overview_label_mismatches,
            "raters_agreeing": overview_agree_count_mismatches,
        },
        "publisher_correction_log": {
            "changed_cells": len(corrections),
            "changed_items": len({row["number"] for row in corrections}),
        },
        "publisher_statistics_match": True,
        "labels_member_sha256": verified_members,
        "downloaded_media": False,
        "sealed_audit_accessed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overview", required=True, type=Path)
    parser.add_argument("--statistics", required=True, type=Path)
    parser.add_argument("--sha256sums", required=True, type=Path)
    parser.add_argument("--labels-zip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite existing output: {args.output}")
    result = audit_soundactions_source(
        overview_path=args.overview,
        statistics_path=args.statistics,
        sha256sums_path=args.sha256sums,
        labels_zip_path=args.labels_zip,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
