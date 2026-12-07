"""Audit 365 Sound Actions version-2 labels without reading media."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

RECORD_ID = 23971067
DOI = "10.5281/zenodo.23971067"
VERSION = "2"
LICENSE = "cc-by-4.0"
EXPECTED_FILES = {
    "README.md": "9aa763e114d398f87bf16e5c3df0738f3fdcb6c53f863b710ee22be1496b1c94",
    "LICENSE.txt": "c517ddfa462d4ee86c5f5ddc13ebfd3476c8e881f83558e7b1d4bf19ea99ae63",
    "SHA256SUMS.txt": "9648b000cfff5e9295ec59ae39346486e68362733d9fe89cfbd68e1d94bffec0",
    "statistics.json": "1e01d6285f449b8306735379d3ec7eeb51262b6cbbddc110eca87542139b06d0",
    "overview.csv": "6e1307f24b696ef8079374db1f4102dbf1b1028a1024d0b714316dbc919a2de5",
    "sound-actions-labels.zip": "c08d18a856c3ef10879e7a7c4b6b95d5ddc05f1f878670ee309013440e4ad601",
    "zenodo-record-23971067.json": (
        "975d48f906e653897b591e1081e8a72009132e41bfa082e75873b9b06984a273"
    ),
}
MEMBERS = {
    "Labels/SoundActions_labeling_A.csv",
    "Labels/SoundActions_labeling_B.csv",
    "Labels/SoundActions_labeling_C.csv",
    "Labels/SoundActions_labeling_combined.csv",
    "Labels/SoundActions_labels_master.csv",
    "correct-labels.py",
    "label-corrections.csv",
}
TYPE_LABELS = ("impulsive", "sustained", "iterative")
RAW_TYPE_MAP = {
    "impulse": "impulsive",
    "impulsive": "impulsive",
    "sustain": "sustained",
    "sustained": "sustained",
    "iterative": "iterative",
    "unknown": "unknown",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_csv_bytes(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def derive_consensus(votes: list[str]) -> tuple[str, int]:
    """Apply the publisher's rule: unknown abstains; majority needs two votes."""
    normalized = [RAW_TYPE_MAP.get(vote.strip().lower(), "") for vote in votes]
    substantive = [vote for vote in normalized if vote in TYPE_LABELS]
    counts = Counter(substantive)
    if not counts:
        return "unknown", 1
    top_count = max(counts.values())
    if top_count < 2:
        return "unknown", top_count
    return next(label for label in TYPE_LABELS if counts[label] == top_count), top_count


def _nominal_agreement(ratings: list[list[str]]) -> dict[str, Any]:
    category_counts: Counter[str] = Counter()
    observed_disagreements = 0
    within_item_pairs = 0
    pair_agreement_fraction_sum = 0.0
    for item_ratings in ratings:
        category_counts.update(item_ratings)
        counts = Counter(item_ratings)
        n = len(item_ratings)
        pair_count = n * (n - 1)
        if pair_count:
            agree_pairs = sum(value * (value - 1) for value in counts.values())
            within_item_pairs += pair_count
            observed_disagreements += pair_count - agree_pairs
            pair_agreement_fraction_sum += agree_pairs / pair_count

    total = sum(category_counts.values())
    expected_disagreement = (
        1.0
        - sum(value * (value - 1) for value in category_counts.values())
        / (total * (total - 1))
        if total > 1
        else 0.0
    )
    observed_disagreement = (
        observed_disagreements / within_item_pairs if within_item_pairs else 0.0
    )
    alpha = (
        1.0 - observed_disagreement / expected_disagreement
        if expected_disagreement > 0 and within_item_pairs
        else None
    )
    return {
        "ratings": total,
        "observed_disagreement": observed_disagreement,
        "expected_disagreement": expected_disagreement,
        "nominal_krippendorff_alpha": alpha,
        "category_counts": dict(sorted(category_counts.items())),
    }


def _free_marginal_kappa_including_unknown(ratings: list[list[str]]) -> float | None:
    if not ratings:
        return None
    pair_agreement = []
    for item_ratings in ratings:
        counts = Counter(item_ratings)
        n = len(item_ratings)
        denominator = n * (n - 1)
        if denominator:
            pair_agreement.append(
                sum(value * (value - 1) for value in counts.values()) / denominator
            )
    if not pair_agreement:
        return None
    observed = sum(pair_agreement) / len(pair_agreement)
    expected = 1.0 / 4.0
    return (observed - expected) / (1.0 - expected)


def _tag_overlap_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Screen for repeat object/action tags that complicate item-level splits."""
    parent = {int(row["number"]): int(row["number"]) for row in rows}

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    owners: dict[str, int] = {}
    tag_counts = {"objects": Counter(), "action": Counter()}
    for row in rows:
        item = int(row["number"])
        tags = set()
        for field in tag_counts:
            values = {value.strip().casefold() for value in row[field].split(",") if value.strip()}
            tag_counts[field].update(values)
            tags.update(values)
        for tag in tags:
            if tag in owners:
                union(item, owners[tag])
            else:
                owners[tag] = item

    component_sizes = Counter(find(item) for item in parent)
    return {
        "normalization": "casefold and trim exact comma-separated object/action tags",
        "unique_object_tags": len(tag_counts["objects"]),
        "object_tags_used_by_multiple_items": sum(
            count > 1 for count in tag_counts["objects"].values()
        ),
        "unique_action_tags": len(tag_counts["action"]),
        "action_tags_used_by_multiple_items": sum(
            count > 1 for count in tag_counts["action"].values()
        ),
        "items_connected_by_any_shared_object_or_action_tag": len(component_sizes),
        "largest_component_items": max(component_sizes.values()),
        "is_identity_or_independence_proof": False,
    }


def audit(source_dir: Path) -> dict[str, Any]:
    payloads: dict[str, bytes] = {}
    for name, expected in EXPECTED_FILES.items():
        payload = (source_dir / name).read_bytes()
        actual = _sha256(payload)
        if actual != expected:
            raise ValueError(f"pinned SHA-256 mismatch for {name}")
        payloads[name] = payload

    record = json.loads(payloads["zenodo-record-23971067.json"])
    if (
        record.get("id") != RECORD_ID
        or record.get("metadata", {}).get("doi") != DOI
        or record.get("metadata", {}).get("version") != VERSION
        or record.get("metadata", {}).get("license", {}).get("id") != LICENSE
    ):
        raise ValueError("Zenodo record id, DOI, version, or license does not match the pin")

    checksums: dict[str, str] = {}
    for line in payloads["SHA256SUMS.txt"].decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match:
            checksums[match.group(2)] = match.group(1)

    with zipfile.ZipFile(io.BytesIO(payloads["sound-actions-labels.zip"])) as archive:
        member_names = set(archive.namelist())
        if member_names != MEMBERS:
            raise ValueError("label archive member set differs from the pinned schema")
        member_bytes = {name: archive.read(name) for name in MEMBERS}
        member_hashes = {name: _sha256(data) for name, data in member_bytes.items()}
        for name in member_bytes:
            if checksums.get(name) != member_hashes[name]:
                raise ValueError(f"publisher SHA256SUMS mismatch for {name}")

    raw_raters = [
        _read_csv_bytes(member_bytes[f"Labels/SoundActions_labeling_{letter}.csv"])
        for letter in "ABC"
    ]
    combined = _read_csv_bytes(member_bytes["Labels/SoundActions_labeling_combined.csv"])
    master = _read_csv_bytes(member_bytes["Labels/SoundActions_labels_master.csv"])
    corrections = _read_csv_bytes(member_bytes["label-corrections.csv"])
    overview = _read_csv_bytes(payloads["overview.csv"])
    expected_ids = list(range(1, 366))

    def ids(rows: list[dict[str, str]], key: str) -> list[int]:
        return [int(row[key]) for row in rows]

    if any(ids(table, "SoundAction #") != expected_ids for table in raw_raters):
        raise ValueError("rater CSV item ids are missing, duplicated, or out of order")
    if ids(master, "number") != expected_ids:
        raise ValueError("master item ids are missing, duplicated, or out of order")
    if ids(combined, "Index") != expected_ids or ids(overview, "number") != expected_ids:
        raise ValueError("combined/overview item ids are missing, duplicated, or out of order")

    rater_match_counts: dict[str, int] = {}
    normalized_ratings: list[list[str]] = []
    master_type_mismatches = 0
    master_agreement_count_mismatches = 0
    combined_mismatches = 0
    overview_mismatches = 0
    consensus_counts: Counter[str] = Counter()
    agreement_size_counts: Counter[str] = Counter()
    valid_ratings_per_item: Counter[int] = Counter()
    canonical_rater_counts = {letter: Counter() for letter in "ABC"}
    vocabulary = {
        "impulsive": "Impulse",
        "sustained": "Sustain",
        "iterative": "Iterative",
        "unknown": "Unknown",
    }

    for index, row in enumerate(master):
        item_votes = []
        for rater_index, letter in enumerate("ABC"):
            raw_value = raw_raters[rater_index][index]["Schaffer mass type"].strip().lower()
            if raw_value not in RAW_TYPE_MAP:
                raise ValueError("unrecognized raw rater label")
            normalized = RAW_TYPE_MAP[raw_value]
            if normalized != row[f"ptype_rater_{letter}"].strip().lower():
                raise ValueError("raw rater CSV and master rater column disagree")
            rater_match_counts[letter] = rater_match_counts.get(letter, 0) + 1
            item_votes.append(normalized)
            canonical_rater_counts[letter][normalized] += 1

        normalized_ratings.append(item_votes)
        valid_count = sum(vote in TYPE_LABELS for vote in item_votes)
        valid_ratings_per_item[valid_count] += 1
        expected_type, expected_agreement = derive_consensus(item_votes)
        master_type = row["perception_type"].strip().lower()
        master_agreement = row["ptype_n_agree"].strip()
        master_type_mismatches += expected_type != master_type
        master_agreement_count_mismatches += str(expected_agreement) != master_agreement
        consensus_counts[expected_type] += 1
        agreement_size_counts[str(expected_agreement)] += 1
        combined_mismatches += (
            combined[index]["PerceptionType"].strip() != vocabulary[expected_type]
        )
        overview_mismatches += (
            overview[index]["perception_type"].strip().lower() != expected_type
        )

    if any((master_type_mismatches, master_agreement_count_mismatches,
            combined_mismatches, overview_mismatches)):
        raise ValueError("derived labels differ from the publisher's correction rule")

    substantive_ratings = [
        [value for value in item if value in TYPE_LABELS] for item in normalized_ratings
    ]
    return {
        "schema_version": 1,
        "status": "PINNED_TRAINING_LABELS_AUDITED_EXPLORATORY_ONLY",
        "source": {
            "record_id": RECORD_ID,
            "doi": DOI,
            "version": VERSION,
            "license": LICENSE,
            "file_sha256": {name: EXPECTED_FILES[name] for name in sorted(EXPECTED_FILES)},
            "label_archive_members": {
                name: {
                    "sha256": member_hashes[name],
                    "publisher_sha256sum_verified": True,
                }
                for name in sorted(member_hashes)
            },
        },
        "data_quality": {
            "items": len(master),
            "rater_count": 3,
            "rater_csv_rows_each": {
                letter: len(table) for letter, table in zip("ABC", raw_raters, strict=True)
            },
            "rater_csv_master_value_matches_after_vocabulary_normalization": (
                rater_match_counts
            ),
            "rater_categories_by_rater": {
                letter: dict(sorted(counter.items()))
                for letter, counter in canonical_rater_counts.items()
            },
            "valid_substantive_ratings_per_item": {
                str(count): items for count, items in sorted(valid_ratings_per_item.items())
            },
            "consensus_counts": dict(sorted(consensus_counts.items())),
            "largest_substantive_vote_group_counts": dict(sorted(agreement_size_counts.items())),
            "master_consensus_mismatches_after_publisher_rule": master_type_mismatches,
            "master_agreement_count_mismatches_after_publisher_rule": (
                master_agreement_count_mismatches
            ),
            "combined_consensus_mismatches_after_publisher_rule": combined_mismatches,
            "overview_consensus_mismatches_after_publisher_rule": overview_mismatches,
            "correction_log_rows_from_prior_source_correction": len(corrections),
            "nominal_agreement_excluding_abstentions": _nominal_agreement(
                substantive_ratings
            ),
            "nominal_agreement_including_unknown_category": _nominal_agreement(
                normalized_ratings
            ),
            "free_marginal_kappa_including_unknown_category": (
                _free_marginal_kappa_including_unknown(normalized_ratings)
            ),
            "shared_free_text_tag_split_screen": _tag_overlap_summary(overview),
        },
        "scope_and_limits": {
            "official_train_validation_test_split": False,
            "source_declared_recordists": 1,
            "underlying_recording_date_groups": 365,
            "recordist_held_out_evaluation_possible": False,
            "media_downloaded_or_opened": False,
            "model_loaded_or_gpu_used": False,
            "training_or_model_evaluation_performed": False,
            "raw_row_labels_or_item_titles_emitted": False,
            "fit_admitted_for_product_quality": False,
            "required_interpretation": [
                "Single-recordist and 365-item scale allow only a low-power "
                "within-recordist diagnostic.",
                "Retain the 31 no-majority items as soft/uncertain targets or "
                "report them separately.",
                "An item-level split cannot establish generalization to new "
                "recordists or broad AV quality.",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
