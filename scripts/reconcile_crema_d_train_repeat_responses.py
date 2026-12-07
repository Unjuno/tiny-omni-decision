"""Reconcile duplicate TRAIN responses against CREMA-D's repeat-inclusive file."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_crema_d_train_vote_schema import (
    PINNED_RESPONSE_BLOB_SHA1,
    PINNED_REVISION,
    _request_bytes,
    build_preflight,
)

REPEAT_PATH = "finishedResponsesWithRepeatWithPractice.csv"
REQUIRED_COLUMNS = {"localid", "clipName", "queryType", "sessionNums", "pos", "respEmo"}


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _train_rows(
    data: bytes,
    train_actor_ids: set[str],
) -> tuple[dict[tuple[str, str, str], list[tuple[str, str, str, str]]], int, int, int]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="strict")))
    if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
        raise ValueError("pinned response file lacks required columns")
    keyed: dict[tuple[str, str, str], list[tuple[str, str, str, str]]] = defaultdict(list)
    train_count = 0
    skipped = 0
    ungrouped = 0
    for row in reader:
        clip = str(row.get("clipName", "")).strip()
        actor_id = clip[:4] if len(clip) >= 4 and clip[:4].isdigit() else None
        if actor_id is None:
            # Practice/administrative rows without an asset identity cannot be
            # assigned to an actor split; do not inspect their response fields.
            ungrouped += 1
            continue
        if actor_id not in train_actor_ids:
            skipped += 1
            continue
        # The actor gate is applied before reading participant and response fields.
        participant = str(row.get("localid", "")).strip()
        mode = str(row.get("queryType", "")).strip()
        session = str(row.get("sessionNums", "")).strip()
        position = str(row.get("pos", "")).strip()
        code = str(row.get("respEmo", "")).strip()
        if not participant or mode not in {"1", "2", "3"} or not session or not code:
            raise ValueError("invalid TRAIN participant, mode, session, or response code")
        key = (participant, clip, mode)
        keyed[key].append((session, position, str(row.get("questNum", "")).strip(), code))
        train_count += 1
    return keyed, train_count, skipped, ungrouped


def reconcile(
    clean_rows: dict[tuple[str, str, str], list[tuple[str, str, str, str]]],
    repeat_rows: dict[tuple[str, str, str], list[tuple[str, str, str, str]]],
) -> dict[str, Any]:
    duplicate_keys = {key: values for key, values in clean_rows.items() if len(values) > 1}
    stats = Counter()
    if not duplicate_keys:
        return {"status": "NO_CLEAN_TRAIN_DUPLICATES", "duplicate_keys": 0}

    for key, clean_values in duplicate_keys.items():
        candidates = repeat_rows.get(key, [])
        stats["keys_present_in_repeat_inclusive_file"] += bool(candidates)
        stats["keys_with_at_least_two_repeat_inclusive_rows"] += len(candidates) >= 2
        stats["clean_rows_all_match_repeat_inclusive_positions_and_codes"] += Counter(
            clean_values
        ) <= Counter(candidates)
        stats["clean_rows_share_session"] += len({row[0] for row in clean_values}) == 1
        positions = []
        for row in clean_values:
            try:
                positions.append(int(row[1]))
            except ValueError as exc:
                raise ValueError("TRAIN position field is not an integer") from exc
        stats["clean_keys_have_distinct_positions"] += len(set(positions)) == len(positions)
        if candidates:
            raw_positions = []
            for row in candidates:
                try:
                    raw_positions.append(int(row[1]))
                except ValueError as exc:
                    raise ValueError("repeat-inclusive TRAIN position is not an integer") from exc
            first_position = min(raw_positions)
            raw_first_codes = {row[3] for row in candidates if int(row[1]) == first_position}
            clean_first_codes = {row[3] for row in clean_values if int(row[1]) == first_position}
            stats["first_position_present_in_clean_file"] += bool(clean_first_codes)
            stats["first_position_code_matches_repeat_inclusive_file"] += (
                bool(clean_first_codes) and clean_first_codes <= raw_first_codes
            )
            stats["clean_keys_where_later_repeat_has_a_different_code"] += any(
                row[3]
                != next(first[3] for first in clean_values if int(first[1]) == min(positions))
                for row in clean_values
                if int(row[1]) > min(positions)
            )

    return {
        "status": "REPEAT_FILE_RECONCILED_AGGREGATE_ONLY",
        "duplicate_keys": len(duplicate_keys),
        "clean_duplicate_rows": sum(len(values) for values in duplicate_keys.values()),
        "repeat_inclusive_rows_for_duplicate_keys": sum(
            len(repeat_rows.get(key, [])) for key in duplicate_keys
        ),
        "aggregate_counts": dict(sorted(stats.items())),
        "raw_row_identifiers_or_codes_emitted": False,
        "rows_selected_or_removed": False,
    }


def audit() -> dict[str, Any]:
    preflight, train_actor_ids, tree = build_preflight()
    entries = {item.get("path"): item for item in tree}
    clean_entry = entries.get("finishedResponses.csv")
    repeat_entry = entries.get(REPEAT_PATH)
    if clean_entry is None or repeat_entry is None:
        raise ValueError("pinned tree lacks the clean or repeat-inclusive response table")
    if clean_entry.get("sha") != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("pinned clean response blob SHA mismatch")

    clean_bytes = _request_bytes(
        f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{PINNED_REVISION}/finishedResponses.csv"
    )
    repeat_bytes = _request_bytes(
        f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{PINNED_REVISION}/{REPEAT_PATH}"
    )
    if _git_blob_sha1(clean_bytes) != clean_entry["sha"]:
        raise ValueError("clean response bytes do not match pinned Git blob")
    if _git_blob_sha1(repeat_bytes) != repeat_entry["sha"]:
        raise ValueError("repeat-inclusive response bytes do not match pinned Git blob")

    clean_train, clean_count, clean_skipped, clean_ungrouped = _train_rows(
        clean_bytes, train_actor_ids
    )
    repeat_train, repeat_count, repeat_skipped, repeat_ungrouped = _train_rows(
        repeat_bytes, train_actor_ids
    )
    return {
        "source_revision": PINNED_REVISION,
        "source_tree_sha": preflight["git_tree_sha"],
        "train_split_actor_sha256": preflight["actor_split"]["splits"]["train"]["actor_id_sha256"],
        "clean_file": {
            "path": "finishedResponses.csv",
            "size_bytes": len(clean_bytes),
            "git_blob_sha1": _git_blob_sha1(clean_bytes),
            "sha256": hashlib.sha256(clean_bytes).hexdigest(),
            "train_rows": clean_count,
            "nontrain_rows_skipped_before_label_access": clean_skipped,
            "unidentifiable_asset_rows_skipped_before_label_access": clean_ungrouped,
        },
        "repeat_inclusive_file": {
            "path": REPEAT_PATH,
            "size_bytes": len(repeat_bytes),
            "git_blob_sha1": _git_blob_sha1(repeat_bytes),
            "sha256": hashlib.sha256(repeat_bytes).hexdigest(),
            "train_rows": repeat_count,
            "nontrain_rows_skipped_before_label_access": repeat_skipped,
            "unidentifiable_asset_rows_skipped_before_label_access": repeat_ungrouped,
        },
        "reconciliation": reconcile(clean_train, repeat_train),
        "interpretation_limits": [
            (
                "This checks source-table correspondence only; it does not adjudicate "
                "which response is correct."
            ),
            (
                "The original paper's repeat-handling description does not authorize "
                "silently changing the published cleaned file."
            ),
            "No model fitting, validation label aggregation, or media access occurred.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
