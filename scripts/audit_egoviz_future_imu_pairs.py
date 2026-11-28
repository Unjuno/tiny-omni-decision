"""Audit train-only, non-overlapping future IMU targets for EgoViz windows."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

WINDOW_NS = 2_000_000_000


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_train_rows(
    rows: list[dict[str, Any]], window_count: int
) -> dict[tuple[str, int], dict[str, Any]]:
    if not rows:
        raise ValueError("training rows must be nonempty")
    sample_ids = [str(row.get("sample_id", "")) for row in rows]
    if any(not sample_id for sample_id in sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("training sample IDs must be present and unique")

    by_window: dict[tuple[str, int], dict[str, Any]] = {}
    group_by_chunk: dict[str, str] = {}
    used_targets: set[int] = set()
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("only source-train rows may be used for the auxiliary target audit")
        chunk_id = str(row.get("chunk_id", ""))
        group_id = str(row.get("group_id", ""))
        if not chunk_id or not group_id:
            raise ValueError("each row needs a chunk and session-group identity")
        prior_group = group_by_chunk.setdefault(chunk_id, group_id)
        if prior_group != group_id:
            raise ValueError(f"chunk {chunk_id} maps to multiple session groups")

        interval = row.get("query_interval_ns")
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or not all(isinstance(value, int) for value in interval)
            or interval[1] - interval[0] != WINDOW_NS
        ):
            raise ValueError(f"row {row['sample_id']} does not describe a 2-second query interval")
        options = row.get("candidate_window_indices")
        target_position = row.get("target_option_index")
        if (
            not isinstance(options, list)
            or len(options) != 4
            or len(set(options)) != 4
            or not isinstance(target_position, int)
            or not 0 <= target_position < 4
        ):
            raise ValueError(
                f"row {row['sample_id']} must have four unique options and a valid target"
            )
        if any(not isinstance(index, int) or not 0 <= index < window_count for index in options):
            raise ValueError(f"row {row['sample_id']} references an out-of-range IMU window")

        start_ns = interval[0]
        key = (chunk_id, start_ns)
        if key in by_window:
            raise ValueError(f"duplicate train query window at {key}")
        actual_window = options[target_position]
        if actual_window in used_targets:
            raise ValueError(f"raw IMU window {actual_window} is the target of multiple train rows")
        used_targets.add(actual_window)
        by_window[key] = row
    return by_window


def build_future_imu_pairs(
    rows: list[dict[str, Any]],
    imu_windows: np.ndarray,
    *,
    gap_ns: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pair each query with the next non-overlapping measured IMU window in its session."""
    values = np.asarray(imu_windows)
    if values.ndim != 3 or values.shape[0] == 0:
        raise ValueError("IMU windows must have shape [window, channel, time]")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError("IMU windows must be numeric")
    if gap_ns < 0:
        raise ValueError("gap_ns must be nonnegative")

    by_window = _validate_train_rows(rows, values.shape[0])
    pairs: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    future_indices: set[int] = set()
    for row in rows:
        chunk_id = str(row["chunk_id"])
        interval_start, interval_end = row["query_interval_ns"]
        current_index = row["candidate_window_indices"][row["target_option_index"]]
        if not np.isfinite(values[current_index]).all():
            raise ValueError(f"current train IMU window for {row['sample_id']} must be finite")
        future_start = interval_end + gap_ns
        future_row = by_window.get((chunk_id, future_start))
        if future_row is None:
            excluded["no_following_train_window"] += 1
            continue
        if future_row["group_id"] != row["group_id"] or future_row["split"] != "train":
            raise ValueError("future target crosses a session group or split")
        future_end = future_start + WINDOW_NS
        if future_start < interval_end:
            raise ValueError("future target overlaps the current input interval")

        future_index = future_row["candidate_window_indices"][future_row["target_option_index"]]
        if future_index in row["candidate_window_indices"]:
            raise ValueError("future IMU target is present among the decision candidates")
        if current_index == future_index:
            raise ValueError("future target reuses the current input IMU window")
        if not np.isfinite(values[future_index]).all():
            raise ValueError(f"future train IMU window for {row['sample_id']} must be finite")
        future_indices.add(future_index)
        pairs.append(
            {
                "sample_id": row["sample_id"],
                "future_sample_id": future_row["sample_id"],
                "chunk_id": chunk_id,
                "group_id": row["group_id"],
                "category": row["category"],
                "current_window_index": current_index,
                "future_window_index": future_index,
                "current_interval_ns": [interval_start, interval_end],
                "future_interval_ns": [future_start, future_end],
            }
        )

    pairs.sort(key=lambda pair: pair["sample_id"])
    if len(future_indices) != len(pairs):
        raise ValueError("future raw IMU windows are reused across paired targets")
    summary = {
        "train_rows": len(rows),
        "train_groups": len({row["group_id"] for row in rows}),
        "unique_current_windows": len(
            {row["candidate_window_indices"][row["target_option_index"]] for row in rows}
        ),
        "future_pairs": len(pairs),
        "unique_future_windows": len(future_indices),
        "excluded_rows": dict(sorted(excluded.items())),
        "future_group_count": len({pair["group_id"] for pair in pairs}),
        "future_category_counts": dict(sorted(Counter(pair["category"] for pair in pairs).items())),
        "gap_ns_after_input_interval": gap_ns,
        "current_window_ns": WINDOW_NS,
        "future_window_ns": WINDOW_NS,
    }
    return pairs, summary


def audit_files(train_path: Path, imu_path: Path, output_path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    imu_windows = np.load(imu_path, mmap_mode="r", allow_pickle=False)
    pairs, summary = build_future_imu_pairs(rows, imu_windows)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite future-IMU audit: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pair_digest = hashlib.sha256(_canonical_json(pairs).encode("utf-8")).hexdigest()
    result = {
        "format": "egoviz_future_imu_pairs_v1",
        "status": "TRAIN_ONLY_DATA_AUDIT_COMPLETE_NO_TRAINING",
        "source_task": (
            "video-to-IMU timestamp correspondence; generated alignment target, "
            "not human action truth"
        ),
        "source_split_used": "train only",
        "development_or_evaluation_rows_loaded": False,
        "nontrain_raw_window_values_scanned": False,
        "finite_value_checks": "current/future windows referenced by source-train pairs only",
        "model_loaded_or_trained": False,
        "sealed_audit_accessed": False,
        "input_sha256": {
            train_path.name: sha256_file(train_path),
            imu_path.name: sha256_file(imu_path),
        },
        "summary": summary,
        "pairs_sha256": pair_digest,
        "pairs": pairs,
    }
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--imu-windows", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit_files(args.train, args.imu_windows, args.output)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
